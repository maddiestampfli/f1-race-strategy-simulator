"""Unit tests for Monte Carlo reproducibility, quantiles, and sensitivity sweeps."""

from __future__ import annotations

import numpy as np
import pytest

from src.monte_carlo import MonteCarloConfig, check_monte_carlo_convergence, run_monte_carlo, run_sensitivity_analysis
from src.race_simulator import SafetyCarEvent, SimulationConfig, StrategyPlan, simulate_race


def test_monte_carlo_deterministic_limit_matches_simulator(simple_compounds):
    """When all stochastic noise/probabilities are zero, Monte Carlo MUST match simulate_race()."""
    sim_cfg = SimulationConfig(
        total_laps=25,
        base_lap_time_s=90.0,
        pit_loss_green_s=21.0,
        traffic_loss_per_lap_s=0.6,
        traffic_window_laps=2,
        safety_car_events=(SafetyCarEvent(10, 11, "SC"),),
        compound_params=simple_compounds,
    )
    p1 = StrategyPlan.from_compounds_and_pits(("MEDIUM", "HARD"), (13,), total_laps=25)
    p2 = StrategyPlan.from_compounds_and_pits(("SOFT", "MEDIUM", "HARD"), (8, 17), total_laps=25)

    det_mc = MonteCarloConfig(
        n_simulations=20,
        seed=7,
        deg_std_pct=0.0,
        lap_noise_std_s=0.0,
        pit_loss_std_s=0.0,
        slow_pit_prob=0.0,
        traffic_prob=0.0,
        sc_prob=0.0,
        vsc_prob=0.0,
    )
    mc_res = run_monte_carlo({"1-Stop": p1, "2-Stop": p2}, sim_cfg, det_mc)
    t1_sim = simulate_race(p1, sim_cfg).total_race_time_s
    t2_sim = simulate_race(p2, sim_cfg).total_race_time_s

    np.testing.assert_allclose(mc_res.race_times_matrix[:, 0], t1_sim, atol=1e-9)
    np.testing.assert_allclose(mc_res.race_times_matrix[:, 1], t2_sim, atol=1e-9)


def test_monte_carlo_reproducibility_and_stats(simple_compounds):
    sim_cfg = SimulationConfig(total_laps=30, base_lap_time_s=90.0, pit_loss_green_s=21.0, compound_params=simple_compounds)
    strats = {
        "1-Stop": StrategyPlan.from_compounds_and_pits(("MEDIUM", "HARD"), (15,), total_laps=30),
        "2-Stop": StrategyPlan.from_compounds_and_pits(("SOFT", "MEDIUM", "HARD"), (10, 20), total_laps=30),
    }

    r1 = run_monte_carlo(strats, sim_cfg, MonteCarloConfig(n_simulations=300, seed=42))
    r2 = run_monte_carlo(strats, sim_cfg, MonteCarloConfig(n_simulations=300, seed=42))
    r3 = run_monte_carlo(strats, sim_cfg, MonteCarloConfig(n_simulations=300, seed=99))

    np.testing.assert_array_equal(r1.race_times_matrix, r2.race_times_matrix)
    assert not np.array_equal(r1.race_times_matrix, r3.race_times_matrix)

    # Fastest probabilities sum to 100%
    assert r1.summary_df["Fastest Prob (%)"].sum() == pytest.approx(100.0, abs=0.3)

    # Quantile ordering invariant: P5 <= Median <= P95
    for _, row in r1.summary_df.iterrows():
        assert row["P5 (s)"] <= row["Median (s)"] <= row["P95 (s)"]

    conv_df = check_monte_carlo_convergence(strats, sim_cfg, MonteCarloConfig(seed=42), sample_sizes=(100, 300))
    assert set(conv_df["Trials"].unique()) == {100, 300}
    assert len(conv_df) == 4


def test_sensitivity_pit_loss_scales_with_stop_count(simple_compounds):
    sim_cfg = SimulationConfig(total_laps=30, base_lap_time_s=90.0, pit_loss_green_s=20.0, compound_params=simple_compounds)
    strats = {
        "1-Stop": StrategyPlan.from_compounds_and_pits(("MEDIUM", "HARD"), (15,), total_laps=30),
        "2-Stop": StrategyPlan.from_compounds_and_pits(("SOFT", "MEDIUM", "HARD"), (10, 20), total_laps=30),
    }
    sens = run_sensitivity_analysis(strats, sim_cfg)
    p1 = sens.loc[(sens["Strategy"] == "1-Stop") & (sens["Parameter"] == "Pit Loss (Green)")].iloc[0]
    p2 = sens.loc[(sens["Strategy"] == "2-Stop") & (sens["Parameter"] == "Pit Loss (Green)")].iloc[0]
    # ±3s pit loss -> 6s swing for 1-stop, 12s swing for 2-stop
    assert p1["TotalSwing_s"] == pytest.approx(6.0, abs=1e-6)
    assert p2["TotalSwing_s"] == pytest.approx(12.0, abs=1e-6)
