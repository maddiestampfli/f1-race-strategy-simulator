"""Vectorized Monte Carlo race strategy simulation with Common Random Numbers (CRN).

Uses CRN so every competing strategy experiences the exact same randomized Safety Car,
Virtual Safety Car, and ambient lap-noise draws within each trial, reducing variance
in win-probability comparisons and pairwise time deltas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping

import numpy as np
import pandas as pd

from src.race_simulator import (
    SimulationConfig,
    StrategyPlan,
    compute_tire_degradation,
    simulate_race,
    weather_mismatch_penalty,
)


@dataclass(frozen=True)
class MonteCarloConfig:
    """Uncertainty parameters for Monte Carlo strategy evaluation (estimated/hypothetical defaults)."""

    n_simulations: int = 1000
    seed: int = 42
    deg_std_pct: float = 0.18  # +/- 18% relative std dev on tire degradation rate
    lap_noise_std_s: float = 0.25  # Per-lap random pace fluctuation (s)
    pit_loss_std_s: float = 0.85  # Normal pit execution variance (s)
    slow_pit_prob: float = 0.06  # Probability of slow stop / wheel-gun issue
    slow_pit_extra_s: float = 2.8  # Extra delay on a slow pit stop (s)
    traffic_prob: float = 0.35  # Probability of encountering dirty-air traffic post-pit
    traffic_extra_s: float = 1.8  # Extra cumulative delay when stuck in traffic (s)
    sc_prob: float = 0.45  # Probability of a random full Safety Car during the race
    sc_duration_laps: int = 3
    vsc_prob: float = 0.30  # Probability of a random VSC during the race
    vsc_duration_laps: int = 2


@dataclass
class MonteCarloResult:
    """Summary statistics and raw trial matrix across competing strategies."""

    config: MonteCarloConfig
    strategy_names: List[str]
    race_times_matrix: np.ndarray  # shape: (n_simulations, n_strategies)
    summary_df: pd.DataFrame
    sc_occurred_rate: float
    vsc_occurred_rate: float
    notes: List[str] = field(default_factory=list)


def _sample_neutralizations(
    rng: np.random.Generator,
    n_sims: int,
    n_laps: int,
    mc_cfg: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate boolean masks (n_sims, n_laps) for SC and VSC events using CRN."""
    sc_mask = np.zeros((n_sims, n_laps), dtype=bool)
    vsc_mask = np.zeros((n_sims, n_laps), dtype=bool)

    if n_laps < 8:
        return sc_mask, vsc_mask

    low = 2
    high_sc = max(low + 1, n_laps - mc_cfg.sc_duration_laps - 1)
    high_vsc = max(low + 1, n_laps - mc_cfg.vsc_duration_laps - 1)

    sc_draws = rng.random(n_sims) < mc_cfg.sc_prob
    sc_starts = rng.integers(low, high_sc, size=n_sims)
    for sim_idx in np.where(sc_draws)[0]:
        s = int(sc_starts[sim_idx])
        sc_mask[sim_idx, s : min(n_laps, s + mc_cfg.sc_duration_laps)] = True

    vsc_draws = (rng.random(n_sims) < mc_cfg.vsc_prob) & (~sc_draws)
    vsc_starts = rng.integers(low, high_vsc, size=n_sims)
    for sim_idx in np.where(vsc_draws)[0]:
        s = int(vsc_starts[sim_idx])
        vsc_mask[sim_idx, s : min(n_laps, s + mc_cfg.vsc_duration_laps)] = True

    return sc_mask, vsc_mask


def run_monte_carlo(
    strategies: Mapping[str, StrategyPlan],
    sim_cfg: SimulationConfig,
    mc_cfg: MonteCarloConfig | None = None,
) -> MonteCarloResult:
    """Run vectorized Monte Carlo evaluation of competing race strategies."""
    if not strategies:
        raise ValueError("At least one strategy is required for Monte Carlo simulation.")

    cfg = mc_cfg or MonteCarloConfig()
    n_sims = max(10, int(cfg.n_simulations))
    n_laps = sim_cfg.total_laps
    names = list(strategies.keys())
    n_strats = len(names)

    rng = np.random.default_rng(cfg.seed)

    # Common Random Numbers shared across every strategy in trial m
    sc_mask, vsc_mask = _sample_neutralizations(rng, n_sims, n_laps, cfg)
    # Always honor deterministic SC/VSC windows specified on sim_cfg
    for ev in sim_cfg.safety_car_events:
        s_idx_ev = max(0, ev.start_lap - 1)
        e_idx_ev = min(n_laps, ev.end_lap)
        if ev.kind == "SC":
            sc_mask[:, s_idx_ev:e_idx_ev] = True
            vsc_mask[:, s_idx_ev:e_idx_ev] = False
        else:
            vsc_mask[:, s_idx_ev:e_idx_ev] = ~sc_mask[:, s_idx_ev:e_idx_ev]

    ambient_lap_noise = (
        rng.normal(0.0, cfg.lap_noise_std_s, size=(n_sims, n_laps))
        if cfg.lap_noise_std_s > 0.0
        else np.zeros((n_sims, n_laps), dtype=float)
    )
    deg_multiplier = (
        np.clip(rng.normal(1.0, cfg.deg_std_pct, size=n_sims), 0.45, 1.85)
        if cfg.deg_std_pct > 0.0
        else np.ones(n_sims, dtype=float)
    )

    # Precompute common deterministic per-lap base costs
    fuel_vec = np.array([sim_cfg.fuel_effect_s_per_lap * (n_laps - l) for l in range(1, n_laps + 1)], dtype=float)
    evo_vec = np.array([sim_cfg.track_evolution_s_per_lap * (l - 1) for l in range(1, n_laps + 1)], dtype=float)
    base_vec = np.full(n_laps, sim_cfg.base_lap_time_s, dtype=float) + fuel_vec + evo_vec
    if sim_cfg.lap1_launch_penalty_s:
        base_vec[0] += sim_cfg.lap1_launch_penalty_s

    # Track weather condition per lap
    weather_conds = ["DRY"] * n_laps
    for ev in sim_cfg.weather_events:
        for l in range(max(1, ev.start_lap), min(n_laps, ev.end_lap) + 1):
            weather_conds[l - 1] = ev.condition.upper()

    # Track neutralization pace penalty matrix (shared by all strategies)
    sc_pace_matrix = (
        sc_mask.astype(float) * sim_cfg.sc_pace_penalty_s
        + vsc_mask.astype(float) * sim_cfg.vsc_pace_penalty_s
    )
    wear_factor_matrix = np.where(sc_mask, sim_cfg.sc_wear_factor, np.where(vsc_mask, sim_cfg.vsc_wear_factor, 1.0))

    race_times = np.zeros((n_sims, n_strats), dtype=float)

    for s_idx, name in enumerate(names):
        plan = strategies[name]
        # Start with shared base + SC/VSC pace + ambient lap noise
        total_time = (base_vec[None, :] + sc_pace_matrix + ambient_lap_noise).sum(axis=1)

        # Add stint-specific compound offset, stochastic degradation, weather mismatch
        for stint in plan.stints:
            comp = stint.compound.upper()
            params = sim_cfg.compound_params[comp]
            total_time += params.pace_offset_s * stint.length

            # Track vectorized tire age across trials for this stint
            age = np.full(n_sims, float(stint.starting_tire_age), dtype=float)
            stint_deg = np.zeros(n_sims, dtype=float)
            temp_factor = float(
                np.clip(1.0 + sim_cfg.temp_deg_sensitivity * (sim_cfg.track_temp_c - sim_cfg.reference_track_temp_c), 0.70, 1.40)
            )
            for lap in range(stint.start_lap, stint.end_lap + 1):
                da = np.maximum(0.0, age - 1.0)
                wear = params.linear_deg_s_per_lap * da + params.quad_deg_s_per_lap2 * (da ** 2)
                cliff_excess = np.maximum(0.0, age - params.cliff_lap)
                wear += params.cliff_penalty_s * (cliff_excess ** 1.5)
                stint_deg += wear * sim_cfg.deg_scale * temp_factor
                total_time += weather_mismatch_penalty(comp, weather_conds[lap - 1])
                age += wear_factor_matrix[:, lap - 1]

            total_time += stint_deg * deg_multiplier

        # Add deterministic post-pit traffic + stochastic execution loss / slow-stop tail / extra traffic
        for pit_lap in plan.pit_laps:
            col = pit_lap - 1
            pit_base = np.where(
                sc_mask[:, col],
                sim_cfg.pit_loss_sc_s,
                np.where(vsc_mask[:, col], sim_cfg.pit_loss_vsc_s, sim_cfg.pit_loss_green_s),
            )
            exec_noise = rng.normal(0.0, cfg.pit_loss_std_s, size=n_sims) if cfg.pit_loss_std_s > 0.0 else 0.0
            pit_loss = np.maximum(6.0, pit_base + exec_noise)

            if cfg.slow_pit_prob > 0.0:
                slow_pit = rng.random(n_sims) < cfg.slow_pit_prob
                pit_loss += slow_pit.astype(float) * cfg.slow_pit_extra_s

            # Baseline deterministic post-pit traffic window (only on green laps, matching simulate_race)
            if sim_cfg.traffic_window_laps > 0 and sim_cfg.traffic_loss_per_lap_s > 0.0:
                w_end = min(n_laps, pit_lap + sim_cfg.traffic_window_laps)
                green_win = (~sc_mask[:, pit_lap:w_end]) & (~vsc_mask[:, pit_lap:w_end])
                pit_loss += green_win.sum(axis=1) * sim_cfg.traffic_loss_per_lap_s

            # Additional stochastic dirty-air traffic delay
            if cfg.traffic_prob > 0.0:
                traffic_hit = (rng.random(n_sims) < cfg.traffic_prob) & (~sc_mask[:, col]) & (~vsc_mask[:, col])
                pit_loss += traffic_hit.astype(float) * cfg.traffic_extra_s

            total_time += pit_loss

        race_times[:, s_idx] = total_time

    # Compute frequency each strategy finishes fastest among the compared candidates
    winners = np.argmin(race_times, axis=1)
    best_per_trial = np.min(race_times, axis=1)

    summary_rows: List[Dict[str, object]] = []
    for s_idx, name in enumerate(names):
        col = race_times[:, s_idx]
        fastest_prob = 100.0 * float(np.mean(winners == s_idx))
        mean_regret = float(np.mean(col - best_per_trial))
        summary_rows.append(
            {
                "Strategy": name,
                "Mean (s)": round(float(np.mean(col)), 3),
                "Median (s)": round(float(np.median(col)), 3),
                "Std Dev (s)": round(float(np.std(col, ddof=1)) if n_sims > 1 else 0.0, 3),
                "P5 (s)": round(float(np.percentile(col, 5)), 3),
                "P25 (s)": round(float(np.percentile(col, 25)), 3),
                "P75 (s)": round(float(np.percentile(col, 75)), 3),
                "P95 (s)": round(float(np.percentile(col, 95)), 3),
                "Fastest Prob (%)": round(fastest_prob, 1),
                "Mean Regret (s)": round(mean_regret, 3),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("Fastest Prob (%)", ascending=False).reset_index(drop=True)
    sc_rate = 100.0 * float(np.mean(sc_mask.any(axis=1)))
    vsc_rate = 100.0 * float(np.mean(vsc_mask.any(axis=1)))

    notes = [
        f"Evaluated {n_sims:,} trials with seed={cfg.seed} using Common Random Numbers (CRN).",
        f"SC occurred in {sc_rate:.1f}% of trials; VSC-only occurred in {vsc_rate:.1f}% of trials.",
        "'Fastest Prob (%)' measures how often a strategy produces the lowest modeled race time among the compared candidates — NOT an actual Formula 1 Grand Prix win probability.",
        "Variance parameters (slow-stop risk, traffic probability, deg uncertainty) are estimated/hypothetical assumptions.",
    ]

    return MonteCarloResult(
        config=cfg,
        strategy_names=names,
        race_times_matrix=race_times,
        summary_df=summary_df,
        sc_occurred_rate=sc_rate,
        vsc_occurred_rate=vsc_rate,
        notes=notes,
    )


def check_monte_carlo_convergence(
    strategies: Mapping[str, StrategyPlan],
    sim_cfg: SimulationConfig,
    mc_cfg: MonteCarloConfig | None = None,
    sample_sizes: tuple[int, ...] = (200, 500, 1000, 2500),
) -> pd.DataFrame:
    """Measure how simulated strategy mean and Fastest Prob (%) stabilize across trial counts."""
    base_cfg = mc_cfg or MonteCarloConfig()
    rows: List[Dict[str, object]] = []
    for n in sample_sizes:
        sub_cfg = MonteCarloConfig(**{**base_cfg.__dict__, "n_simulations": int(n)})
        res = run_monte_carlo(strategies, sim_cfg, sub_cfg)
        for _, r in res.summary_df.iterrows():
            rows.append(
                {
                    "Trials": int(n),
                    "Strategy": str(r["Strategy"]),
                    "Mean (s)": float(r["Mean (s)"]),
                    "Std Dev (s)": float(r["Std Dev (s)"]),
                    "Fastest Prob (%)": float(r["Fastest Prob (%)"]),
                }
            )
    return pd.DataFrame(rows)


def run_sensitivity_analysis(
    strategies: Mapping[str, StrategyPlan],
    sim_cfg: SimulationConfig,
) -> pd.DataFrame:
    """One-at-a-time sensitivity sweep over key strategic assumptions."""
    sweeps = [
        ("Pit Loss (Green)", "pit_loss_green_s", -3.0, +3.0, "±3.0s"),
        ("Degradation Scale", "deg_scale", -0.30, +0.30, "±30%"),
        ("Fuel Effect", "fuel_effect_s_per_lap", -0.015, +0.015, "±0.015s/L"),
        ("Post-Pit Traffic", "traffic_loss_per_lap_s", -0.45, +0.75, "-0.45/+0.75s"),
        ("Track Temperature", "track_temp_c", -8.0, +8.0, "±8°C"),
    ]

    rows: List[Dict[str, object]] = []
    for name, plan in strategies.items():
        base_time = simulate_race(plan, sim_cfg, enforce_two_compound_rule=False).total_race_time_s
        for param_label, attr, low_delta, high_delta, desc in sweeps:
            base_val = float(getattr(sim_cfg, attr))
            if attr == "deg_scale":
                low_val = max(0.2, base_val * (1.0 + low_delta))
                high_val = base_val * (1.0 + high_delta)
            else:
                low_val = max(0.0, base_val + low_delta)
                high_val = max(0.0, base_val + high_delta)

            low_cfg = SimulationConfig(**{**sim_cfg.__dict__, attr: low_val})
            high_cfg = SimulationConfig(**{**sim_cfg.__dict__, attr: high_val})

            low_time = simulate_race(plan, low_cfg, enforce_two_compound_rule=False).total_race_time_s
            high_time = simulate_race(plan, high_cfg, enforce_two_compound_rule=False).total_race_time_s

            rows.append(
                {
                    "Strategy": name,
                    "Parameter": param_label,
                    "Range": desc,
                    "LowDelta_s": round(low_time - base_time, 3),
                    "HighDelta_s": round(high_time - base_time, 3),
                    "TotalSwing_s": round(abs(high_time - low_time), 3),
                }
            )

    return pd.DataFrame(rows)
