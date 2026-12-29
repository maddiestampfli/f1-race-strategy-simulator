"""Unit tests for historical extraction, validation modes, and Plotly visualizations."""

from __future__ import annotations

import plotly.graph_objects as go
import pytest

from src.data_loader import generate_synthetic_demo_session
from src.monte_carlo import MonteCarloConfig, run_monte_carlo, run_sensitivity_analysis
from src.race_simulator import SimulationConfig, StrategyPlan, simulate_race
from src.data_cleaning import clean_laps_for_modeling
from src.tire_model import fit_compound_degradation_models
from src.validation import compare_historical_vs_simulated, extract_actual_strategy, run_multi_driver_validation
from src.visualizations import (
    plot_cumulative_delta,
    plot_degradation_curves,
    plot_historical_validation,
    plot_lap_times,
    plot_monte_carlo_distributions,
    plot_sensitivity_tornado,
    plot_stint_timeline,
)


def test_historical_extraction_and_leakage_free_modes():
    sess = generate_synthetic_demo_session("Bahrain Grand Prix", seed=7)
    assert not sess.is_historical
    assert sess.source == "synthetic_demo"

    actual = extract_actual_strategy(sess.laps_df, "DRV1", sess.total_laps)
    assert actual.finished_full_distance
    assert actual.actual_strategy is not None
    assert len(actual.stints) == 3
    assert actual.actual_race_time_s is not None

    sim_cfg = SimulationConfig(total_laps=sess.total_laps, base_lap_time_s=94.0, pit_loss_green_s=sess.pit_loss_estimate_s)
    retro = compare_historical_vs_simulated(actual, sim_cfg, session_data=sess, mode="retrospective")
    prerace = compare_historical_vs_simulated(actual, sim_cfg, session_data=sess, mode="pre_race_predictive")

    # Retrospective includes SC laps, pre-race MUST strip them (no future leakage)
    assert (retro.sim_actual_strategy.laps_df["TrackStatus"] == "SC").any()
    assert not (prerace.sim_actual_strategy.laps_df["TrackStatus"] == "SC").any()

    val_df = run_multi_driver_validation(sess, max_drivers=3)
    assert len(val_df) == 3
    assert val_df["Clean Lap MAE (s)"].notna().all()


def test_all_visualizations_render_valid_figures():
    sess = generate_synthetic_demo_session("Bahrain Grand Prix", seed=11)
    sim_cfg = SimulationConfig(total_laps=sess.total_laps, base_lap_time_s=94.0, pit_loss_green_s=22.5)
    p1 = StrategyPlan.from_compounds_and_pits(("MEDIUM", "HARD"), (27,), sess.total_laps, name="1-Stop")
    p2 = StrategyPlan.from_compounds_and_pits(("SOFT", "MEDIUM", "HARD"), (16, 36), sess.total_laps, name="2-Stop")
    sims = {"1-Stop": simulate_race(p1, sim_cfg), "2-Stop": simulate_race(p2, sim_cfg)}

    assert isinstance(plot_stint_timeline({"1-Stop": p1, "2-Stop": p2}, sess.total_laps), go.Figure)
    assert isinstance(plot_lap_times(sims), go.Figure)
    assert isinstance(plot_cumulative_delta(sims, "1-Stop"), go.Figure)

    clean_df, _ = clean_laps_for_modeling(sess.laps_df, sess.total_laps)
    models = fit_compound_degradation_models(clean_df)
    assert isinstance(plot_degradation_curves(models), go.Figure)

    mc = run_monte_carlo({"1-Stop": p1, "2-Stop": p2}, sim_cfg, MonteCarloConfig(n_simulations=100, seed=1))
    assert isinstance(plot_monte_carlo_distributions(mc), go.Figure)

    sens = run_sensitivity_analysis({"1-Stop": p1, "2-Stop": p2}, sim_cfg)
    assert isinstance(plot_sensitivity_tornado(sens, "1-Stop"), go.Figure)

    actual = extract_actual_strategy(sess.laps_df, "DRV1", sess.total_laps)
    comp = compare_historical_vs_simulated(actual, sim_cfg, session_data=sess, mode="retrospective")
    fig_val = plot_historical_validation(comp)
    assert isinstance(fig_val, go.Figure)
    assert len(fig_val.data) >= 3
