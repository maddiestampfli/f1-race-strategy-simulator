"""Unit tests proving DP optimizer matches brute-force exhaustive search exactly."""

from __future__ import annotations

import itertools

import pytest

from src.config import DRY_COMPOUNDS
from src.race_simulator import SimulationConfig, StrategyPlan, simulate_race
from src.strategy_optimizer import (
    OptimizationConfig,
    analyze_undercut_overcut,
    compute_one_stop_sweep,
    compute_two_stop_heatmap,
    optimize_strategies,
)


def test_dp_equals_brute_force_exact(simple_compounds):
    """Verify DP returns the exact same global minimum as brute-force enumeration on N=15."""
    n = 15
    min_stint = 3
    sim_cfg = SimulationConfig(
        total_laps=n,
        base_lap_time_s=88.0,
        pit_loss_green_s=18.0,
        fuel_effect_s_per_lap=0.06,
        traffic_loss_per_lap_s=0.45,
        traffic_window_laps=2,
        compound_params=simple_compounds,
    )
    opt_cfg = OptimizationConfig(
        min_stint_laps=min_stint,
        max_stops=2,
        allowed_compounds=DRY_COMPOUNDS,
        enforce_two_compound_rule=True,
        max_sets_per_compound=None,
        top_k=5,
    )

    dp_res = optimize_strategies(sim_cfg, opt_cfg)
    dp_best_time = dp_res.top_strategies[0].total_race_time_s

    # Independent brute force over all feasible 1-stop & 2-stop strategies
    bf_best_time = float("inf")
    for stops in (1, 2):
        for seq in itertools.product(DRY_COMPOUNDS, repeat=stops + 1):
            if len(set(seq)) < 2:
                continue
            for pits in itertools.combinations(range(min_stint, n - min_stint + 1), stops):
                # Enforce min stint length between consecutive stops
                bounds = (0,) + pits + (n,)
                if any(bounds[i + 1] - bounds[i] < min_stint for i in range(len(bounds) - 1)):
                    continue
                plan = StrategyPlan.from_compounds_and_pits(seq, pits, n)
                t = simulate_race(plan, sim_cfg).total_race_time_s
                if t < bf_best_time:
                    bf_best_time = t

    assert dp_best_time == pytest.approx(bf_best_time, abs=1e-9)

    # Top-k ranking must be monotonically non-decreasing
    times = [c.total_race_time_s for c in dp_res.top_strategies]
    assert times == sorted(times)
    assert dp_res.top_strategies[0].delta_to_best_s == pytest.approx(0.0, abs=1e-9)


def test_heatmap_sweep_and_undercut(simple_compounds):
    sim_cfg = SimulationConfig(total_laps=30, base_lap_time_s=90.0, pit_loss_green_s=20.0, compound_params=simple_compounds)
    hm_df, best_pair = compute_two_stop_heatmap(("SOFT", "MEDIUM", "HARD"), sim_cfg, min_stint_laps=5, step=2)
    assert not hm_df.empty
    assert best_pair[1] > best_pair[0]
    assert hm_df.min().min() == pytest.approx(0.0, abs=1e-9)

    sweep = compute_one_stop_sweep(("MEDIUM", "HARD"), sim_cfg, min_stint_laps=5)
    assert len(sweep) == 21
    assert sweep["DeltaToBest"].min() == pytest.approx(0.0, abs=1e-9)

    baseline = StrategyPlan.from_compounds_and_pits(("MEDIUM", "HARD"), (15,), total_laps=30)
    uc_df = analyze_undercut_overcut(baseline, 0, sim_cfg, lap_shifts=(-3, -1, 0, 1, 3), initial_gap_behind_rival_s=1.5)
    base_row = uc_df.loc[uc_df["Shift"] == 0].iloc[0]
    assert base_row["DeltaToBaseline"] == pytest.approx(0.0, abs=1e-9)
    assert base_row["PostCycleGap_s"] == pytest.approx(1.5, abs=1e-9)
    assert "Outcome" in uc_df.columns
