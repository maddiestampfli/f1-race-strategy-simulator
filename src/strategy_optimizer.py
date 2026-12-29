"""Exact Dynamic Programming strategy optimizer and tactical undercut/overcut analyzer.

Algorithm:
  Given a fixed feasible compound sequence (c_1, ..., c_m) of m stints (m - 1 pit stops),
  the total race time decomposes additively across stints and pit transitions:
      dp[k][j] = min_i ( dp[k-1][i] + pit_transition(i) + stint_cost(c_k, i+1, j) )

  Because each stint's tire age resets to 1 on pit exit, the problem exhibits optimal
  substructure (Bellman's principle of optimality). Solving via DP takes:
      O(|C| * N^2)  precomputation of stint cost matrix
    + O(|S| * M * N^2) DP relaxation over valid compound sequences |S|
  which is orders of magnitude faster than brute-force enumeration of O(N^M) pit-lap tuples
  for 2-stop and 3-stop races, while remaining mathematically EXACT!
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_MAX_SETS_PER_COMPOUND, DRY_COMPOUNDS
from src.race_simulator import (
    SimulationConfig,
    SimulationResult,
    StrategyPlan,
    compute_tire_degradation,
    get_track_status_map,
    get_weather_map,
    simulate_race,
    weather_mismatch_penalty,
)


@dataclass(frozen=True)
class OptimizationConfig:
    """Constraints and search settings for the strategy optimizer."""

    min_stint_laps: int = 5
    max_stops: int = 3
    allowed_compounds: Tuple[str, ...] = DRY_COMPOUNDS
    enforce_two_compound_rule: bool = True
    max_sets_per_compound: Optional[Mapping[str, int]] = field(
        default_factory=lambda: dict(DEFAULT_MAX_SETS_PER_COMPOUND)
    )
    top_k: int = 5


@dataclass
class StrategyCandidate:
    """Evaluated strategy ranked by total predicted race time."""

    rank: int
    strategy: StrategyPlan
    total_race_time_s: float
    delta_to_best_s: float
    num_stops: int
    pit_laps: Tuple[int, ...]
    compounds: Tuple[str, ...]
    simulation_result: SimulationResult
    rationale: str


@dataclass
class OptimizationResult:
    """Full result returned by the DP strategy optimizer."""

    top_strategies: List[StrategyCandidate]
    best_by_stops: Dict[int, StrategyCandidate]
    evaluated_sequences: int
    equivalent_combinations: int
    runtime_ms: float
    notes: List[str] = field(default_factory=list)


def _generate_valid_compound_sequences(opt_cfg: OptimizationConfig, sim_cfg: SimulationConfig) -> List[Tuple[str, ...]]:
    """Enumerate all feasible compound sequences respecting stop count, rules, and tire allocation."""
    sequences: List[Tuple[str, ...]] = []
    has_wet_event = any(ev.condition.upper() in ("DAMP", "WET") for ev in sim_cfg.weather_events)
    max_possible_stops = min(opt_cfg.max_stops, (sim_cfg.total_laps // max(1, opt_cfg.min_stint_laps)) - 1)
    if max_possible_stops < 1:
        return []

    for stops in range(1, max_possible_stops + 1):
        num_stints = stops + 1
        for seq in itertools.product(opt_cfg.allowed_compounds, repeat=num_stints):
            seq_upper = tuple(c.upper() for c in seq)

            # Enforce 2-compound rule on dry races
            if opt_cfg.enforce_two_compound_rule and not sim_cfg.is_wet_declared and not has_wet_event:
                if any(c in DRY_COMPOUNDS for c in seq_upper) and not any(c not in DRY_COMPOUNDS for c in seq_upper):
                    if len(set(seq_upper)) < 2:
                        continue

            # Enforce tire allocation limits
            if opt_cfg.max_sets_per_compound is not None:
                counts: Dict[str, int] = {}
                valid = True
                for c in seq_upper:
                    counts[c] = counts.get(c, 0) + 1
                    limit = opt_cfg.max_sets_per_compound.get(c)
                    if limit is not None and counts[c] > limit:
                        valid = False
                        break
                if not valid:
                    continue

            sequences.append(seq_upper)
    return sequences


def _precompute_cost_tables(
    compounds: Tuple[str, ...],
    sim_cfg: SimulationConfig,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Precompute exact stint cost matrix and post-pit transition cost vector.

    Indices are 1-based for lap numbers:
      stint_cost[c][i, j] = exact sum of lap times for stint [i..j] on fresh compound c
                            (excluding pit-lane loss on lap j and excluding post-pit traffic).
      pit_transition[p]   = pit-lane loss on lap p + post-pit traffic penalty on laps [p+1..p+w].
    """
    n = sim_cfg.total_laps
    status_map = get_track_status_map(n, sim_cfg.safety_car_events)
    weather_map = get_weather_map(n, sim_cfg.weather_events)

    wear_step = np.array(
        [
            sim_cfg.sc_wear_factor if status_map[l] == "SC" else (sim_cfg.vsc_wear_factor if status_map[l] == "VSC" else 1.0)
            for l in range(1, n + 1)
        ],
        dtype=float,
    )
    is_green = np.array([status_map[l] == "GREEN" for l in range(1, n + 1)], dtype=bool)
    common_lap_cost = np.array(
        [
            sim_cfg.base_lap_time_s
            + sim_cfg.fuel_effect_s_per_lap * (n - l)
            + sim_cfg.track_evolution_s_per_lap * (l - 1)
            + (sim_cfg.sc_pace_penalty_s if status_map[l] == "SC" else (sim_cfg.vsc_pace_penalty_s if status_map[l] == "VSC" else 0.0))
            + (sim_cfg.lap1_launch_penalty_s if l == 1 else 0.0)
            for l in range(1, n + 1)
        ],
        dtype=float,
    )

    pit_transition = np.zeros(n + 1, dtype=float)
    for p in range(1, n):
        st = status_map[p]
        pit_loss = (
            sim_cfg.pit_loss_sc_s if st == "SC" else (sim_cfg.pit_loss_vsc_s if st == "VSC" else sim_cfg.pit_loss_green_s)
        )
        # Traffic affects laps p+1 .. min(n, p + traffic_window_laps) when green
        traffic = 0.0
        for lap in range(p + 1, min(n, p + sim_cfg.traffic_window_laps) + 1):
            if is_green[lap - 1]:
                traffic += sim_cfg.traffic_loss_per_lap_s
        pit_transition[p] = pit_loss + traffic

    stint_costs: Dict[str, np.ndarray] = {}
    for comp in compounds:
        comp_u = comp.upper()
        params = sim_cfg.compound_params[comp_u]
        weather_pen = np.array([weather_mismatch_penalty(comp_u, weather_map[l]) for l in range(1, n + 1)], dtype=float)
        cost_mat = np.full((n + 1, n + 1), np.inf, dtype=float)

        for i in range(1, n + 1):
            tire_age = 1.0
            acc = 0.0
            for j in range(i, n + 1):
                deg = compute_tire_degradation(
                    params=params,
                    tire_age=tire_age,
                    track_temp_c=sim_cfg.track_temp_c,
                    reference_track_temp_c=sim_cfg.reference_track_temp_c,
                    temp_sensitivity=sim_cfg.temp_deg_sensitivity,
                    deg_scale=sim_cfg.deg_scale,
                )
                acc += common_lap_cost[j - 1] + params.pace_offset_s + deg + weather_pen[j - 1]
                cost_mat[i, j] = acc
                tire_age += wear_step[j - 1]

        stint_costs[comp_u] = cost_mat

    return stint_costs, pit_transition


def _build_rationale(
    best_res: SimulationResult,
    alt_best_by_stops: Dict[int, SimulationResult],
    sim_cfg: SimulationConfig,
) -> str:
    """Generate a clear, data-grounded engineering explanation for the top strategy."""
    stops = best_res.strategy.num_stops
    parts: List[str] = []
    parts.append(
        f"Optimal {stops}-stop ({best_res.strategy.short_label}) minimizes the sum of pit-lane loss "
        f"({best_res.total_pit_loss_s:.1f}s) and cumulative tire degradation ({best_res.total_deg_loss_s:.1f}s)."
    )

    sc_pits = []
    if not best_res.pit_stop_summary.empty:
        sc_pits = best_res.pit_stop_summary.loc[
            best_res.pit_stop_summary["TrackStatus"].isin(["SC", "VSC"]), "PitLap"
        ].tolist()
    if sc_pits:
        parts.append(f"Exploits reduced pit-lane time loss during neutralized window on lap(s) {', '.join(str(x) for x in sc_pits)}.")

    other_stops = [k for k in sorted(alt_best_by_stops.keys()) if k != stops]
    if other_stops:
        clean_msgs = []
        for k in other_stops:
            alt = alt_best_by_stops[k]
            gap = alt.total_race_time_s - best_res.total_race_time_s
            deg_diff = best_res.total_deg_loss_s - alt.total_deg_loss_s
            pit_diff = best_res.total_pit_loss_s - alt.total_pit_loss_s
            clean_msgs.append(
                f"vs. best {k}-stop ({gap:+.2f}s): pit-loss delta {pit_diff:+.1f}s, deg delta {deg_diff:+.1f}s"
            )
        parts.append("Key tradeoffs — " + "; ".join(clean_msgs) + ".")

    if sim_cfg.deg_scale >= 1.15:
        parts.append(f"High circuit degradation scaling ({sim_cfg.deg_scale:.2f}x) favors fresher rubber.")
    return " ".join(parts)


def optimize_strategies(
    sim_cfg: SimulationConfig,
    opt_cfg: OptimizationConfig | None = None,
) -> OptimizationResult:
    """Find the globally optimal pit-stop strategies via exact Dynamic Programming."""
    import math

    t0 = time.perf_counter()
    cfg = opt_cfg or OptimizationConfig()
    n = sim_cfg.total_laps
    min_stint = max(1, int(cfg.min_stint_laps))

    sequences = _generate_valid_compound_sequences(cfg, sim_cfg)
    if not sequences:
        raise ValueError(
            "No feasible strategies satisfy the current constraints (check race distance, min stint length, and compound rules)."
        )

    stint_costs, pit_transition = _precompute_cost_tables(cfg.allowed_compounds, sim_cfg)

    raw_solutions: List[Tuple[float, Tuple[str, ...], Tuple[int, ...]]] = []
    equivalent_combinations = 0

    for seq in sequences:
        m = len(seq)
        # Exact count of feasible pit-lap tuples covered by DP for this compound sequence
        slack = n - m * min_stint
        if slack < 0:
            continue
        equivalent_combinations += math.comb(slack + m - 1, m - 1)

        # dp[k, j] = minimum time to complete first (k+1) stints ending exactly at lap j
        dp = np.full((m, n + 1), np.inf, dtype=float)
        prev_pit = np.full((m, n + 1), -1, dtype=int)

        # First stint: starts at lap 1, ends at j in [min_stint, n - (m-1)*min_stint]
        c0 = stint_costs[seq[0]]
        j_max_0 = n - (m - 1) * min_stint
        for j in range(min_stint, j_max_0 + 1):
            dp[0, j] = c0[1, j]

        # Subsequent stints (vectorized NumPy slice minimization over split lap i)
        for k in range(1, m):
            ck = stint_costs[seq[k]]
            rem_stints = m - 1 - k
            j_min = (k + 1) * min_stint
            j_max = n - rem_stints * min_stint
            i_min = k * min_stint
            prev_row = dp[k - 1]
            for j in range(j_min, j_max + 1):
                i_max = j - min_stint
                candidates = prev_row[i_min : i_max + 1] + pit_transition[i_min : i_max + 1] + ck[i_min + 1 : i_max + 2, j]
                rel_idx = int(np.argmin(candidates))
                best_val = float(candidates[rel_idx])
                if np.isfinite(best_val):
                    dp[k, j] = best_val
                    prev_pit[k, j] = i_min + rel_idx

        total_time = float(dp[m - 1, n])
        if not np.isfinite(total_time):
            continue

        # Backtrack optimal pit laps
        pits: List[int] = []
        cur = n
        for k in range(m - 1, 0, -1):
            p = int(prev_pit[k, cur])
            pits.append(p)
            cur = p
        pits.reverse()
        raw_solutions.append((total_time, seq, tuple(pits)))

    if not raw_solutions:
        raise ValueError("Optimizer found no finite feasible strategies.")

    raw_solutions.sort(key=lambda x: x[0])

    # Verify top candidates and best-by-stops with the full lap-by-lap simulator
    best_by_stops_raw: Dict[int, Tuple[float, Tuple[str, ...], Tuple[int, ...]]] = {}
    for sol in raw_solutions:
        stops = len(sol[1]) - 1
        if stops not in best_by_stops_raw:
            best_by_stops_raw[stops] = sol

    best_by_stops_sim: Dict[int, SimulationResult] = {}
    for stops, (_, seq, pits) in best_by_stops_raw.items():
        plan = StrategyPlan.from_compounds_and_pits(seq, pits, n)
        best_by_stops_sim[stops] = simulate_race(
            plan,
            sim_cfg,
            enforce_two_compound_rule=cfg.enforce_two_compound_rule,
            max_sets_per_compound=cfg.max_sets_per_compound,
        )

    best_overall_time = raw_solutions[0][0]
    top_candidates: List[StrategyCandidate] = []
    for rank, (_, seq, pits) in enumerate(raw_solutions[: cfg.top_k], start=1):
        plan = StrategyPlan.from_compounds_and_pits(seq, pits, n)
        sim_res = simulate_race(
            plan,
            sim_cfg,
            enforce_two_compound_rule=cfg.enforce_two_compound_rule,
            max_sets_per_compound=cfg.max_sets_per_compound,
        )
        delta = sim_res.total_race_time_s - best_overall_time
        rationale = (
            _build_rationale(sim_res, best_by_stops_sim, sim_cfg)
            if rank == 1
            else f"{len(seq)-1}-stop alternative finishing {delta:+.2f}s behind optimal (pit loss {sim_res.total_pit_loss_s:.1f}s, deg {sim_res.total_deg_loss_s:.1f}s)."
        )
        top_candidates.append(
            StrategyCandidate(
                rank=rank,
                strategy=plan,
                total_race_time_s=sim_res.total_race_time_s,
                delta_to_best_s=delta,
                num_stops=plan.num_stops,
                pit_laps=plan.pit_laps,
                compounds=plan.compounds,
                simulation_result=sim_res,
                rationale=rationale,
            )
        )

    best_by_stops: Dict[int, StrategyCandidate] = {}
    for stops, sim_res in sorted(best_by_stops_sim.items()):
        delta = sim_res.total_race_time_s - best_overall_time
        best_by_stops[stops] = StrategyCandidate(
            rank=0,
            strategy=sim_res.strategy,
            total_race_time_s=sim_res.total_race_time_s,
            delta_to_best_s=delta,
            num_stops=stops,
            pit_laps=sim_res.strategy.pit_laps,
            compounds=sim_res.strategy.compounds,
            simulation_result=sim_res,
            rationale="",
        )

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    notes = [
        f"Exact Dynamic Programming evaluated {len(sequences)} feasible compound sequences covering {equivalent_combinations:,} unique pit-lap combinations in {runtime_ms:.1f} ms."
    ]
    return OptimizationResult(
        top_strategies=top_candidates,
        best_by_stops=best_by_stops,
        evaluated_sequences=len(sequences),
        equivalent_combinations=equivalent_combinations,
        runtime_ms=runtime_ms,
        notes=notes,
    )


def compute_one_stop_sweep(
    compounds: Tuple[str, str],
    sim_cfg: SimulationConfig,
    min_stint_laps: int = 5,
) -> pd.DataFrame:
    """Evaluate every feasible pit lap for a 1-stop strategy (early vs. late stop curve)."""
    n = sim_cfg.total_laps
    rows: List[Dict[str, float]] = []
    for p in range(min_stint_laps, n - min_stint_laps + 1):
        plan = StrategyPlan.from_compounds_and_pits(compounds, (p,), n)
        res = simulate_race(plan, sim_cfg, enforce_two_compound_rule=False)
        rows.append(
            {
                "PitLap": p,
                "TotalTime": res.total_race_time_s,
                "DegLoss": res.total_deg_loss_s,
                "PitLoss": res.total_pit_loss_s,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["DeltaToBest"] = df["TotalTime"] - df["TotalTime"].min()
    return df


def compute_two_stop_heatmap(
    compounds: Tuple[str, str, str],
    sim_cfg: SimulationConfig,
    min_stint_laps: int = 5,
    step: int = 2,
) -> Tuple[pd.DataFrame, Tuple[int, int]]:
    """Compute 2D grid (PitLap1, PitLap2) -> DeltaToBest seconds for a 2-stop strategy."""
    n = sim_cfg.total_laps
    stint_costs, pit_transition = _precompute_cost_tables(tuple(set(compounds)), sim_cfg)
    c0, c1, c2 = stint_costs[compounds[0].upper()], stint_costs[compounds[1].upper()], stint_costs[compounds[2].upper()]

    p1_vals = list(range(min_stint_laps, n - 2 * min_stint_laps + 1, step))
    p2_vals = list(range(2 * min_stint_laps, n - min_stint_laps + 1, step))

    grid = np.full((len(p1_vals), len(p2_vals)), np.nan, dtype=float)
    best_time = np.inf
    best_pair = (p1_vals[0] if p1_vals else 1, p2_vals[0] if p2_vals else 2)

    for i, p1 in enumerate(p1_vals):
        for j, p2 in enumerate(p2_vals):
            if p2 - p1 < min_stint_laps:
                continue
            t = c0[1, p1] + pit_transition[p1] + c1[p1 + 1, p2] + pit_transition[p2] + c2[p2 + 1, n]
            grid[i, j] = t
            if t < best_time:
                best_time = t
                best_pair = (p1, p2)

    delta_grid = grid - best_time if np.isfinite(best_time) else grid
    df = pd.DataFrame(delta_grid, index=p1_vals, columns=p2_vals)
    df.index.name = "PitLap1"
    df.columns.name = "PitLap2"
    return df, best_pair


def analyze_undercut_overcut(
    baseline_strategy: StrategyPlan,
    pit_stop_index: int,
    sim_cfg: SimulationConfig,
    lap_shifts: Tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3),
    min_stint_laps: int = 3,
    initial_gap_behind_rival_s: float = 1.5,
) -> pd.DataFrame:
    """Simplified two-car clear-air approximation comparing undercut vs. overcut vs. a rival.

    Models Rival B pitting on the baseline lap `base_pit` and Car A starting
    `initial_gap_behind_rival_s` seconds behind, pitting on `base_pit + shift`.
    Reports the post-cycle gap once both cars have completed the stop window
    (negative = Car A emerges ahead of Rival B) as well as end-of-race delta.

    Note: This is a simplified clear-air pace approximation. Dynamic dirty-air
    following loss, defensive positioning, and overtaking difficulty are not modeled.
    """
    pits = list(baseline_strategy.pit_laps)
    if not (0 <= pit_stop_index < len(pits)):
        raise ValueError(f"pit_stop_index {pit_stop_index} out of range for {len(pits)} pit stop(s).")

    base_res = simulate_race(baseline_strategy, sim_cfg, enforce_two_compound_rule=False)
    base_cum = base_res.laps_df.set_index("Lap")["CumulativeTime"]
    base_pit = pits[pit_stop_index]
    lower_bound = (pits[pit_stop_index - 1] + min_stint_laps) if pit_stop_index > 0 else min_stint_laps
    upper_bound = (
        (pits[pit_stop_index + 1] - min_stint_laps) if pit_stop_index < len(pits) - 1 else (sim_cfg.total_laps - min_stint_laps)
    )

    rows: List[Dict[str, object]] = []
    for shift in lap_shifts:
        new_pit = base_pit + shift
        if new_pit < lower_bound or new_pit > upper_bound:
            continue
        new_pits = list(pits)
        new_pits[pit_stop_index] = new_pit
        plan = StrategyPlan.from_compounds_and_pits(baseline_strategy.compounds, new_pits, sim_cfg.total_laps)
        res = simulate_race(plan, sim_cfg, enforce_two_compound_rule=False)
        alt_cum = res.laps_df.set_index("Lap")["CumulativeTime"]

        cycle_lap = min(sim_cfg.total_laps, max(base_pit, new_pit) + 2)
        # Positive initial_gap means Car A starts behind Rival B at the pit window
        post_cycle_gap = float(alt_cum.loc[cycle_lap] - base_cum.loc[cycle_lap]) + float(initial_gap_behind_rival_s)
        delta = res.total_race_time_s - base_res.total_race_time_s
        label = "Baseline" if shift == 0 else (f"Undercut ({shift:+d}L)" if shift < 0 else f"Overcut ({shift:+d}L)")
        if shift == 0:
            outcome = "Hold position"
        elif post_cycle_gap < 0.0:
            outcome = "Passes rival (est.)"
        else:
            outcome = "Stays behind (est.)"
        rows.append(
            {
                "Shift": shift,
                "Label": label,
                "PitLap": new_pit,
                "CycleLap": cycle_lap,
                "PostCycleGap_s": round(post_cycle_gap, 3),
                "Outcome": outcome,
                "TotalTime": res.total_race_time_s,
                "DeltaToBaseline": round(delta, 3),
                "DegLoss": round(res.total_deg_loss_s, 3),
                "PitLoss": round(res.total_pit_loss_s, 3),
            }
        )
    return pd.DataFrame(rows)
