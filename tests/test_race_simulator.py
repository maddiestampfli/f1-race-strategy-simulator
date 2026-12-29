"""Unit tests for the mathematical race simulation engine."""

from __future__ import annotations

import pytest

from src.config import CompoundParams
from src.race_simulator import (
    SafetyCarEvent,
    SimulationConfig,
    StintPlan,
    StrategyPlan,
    WeatherEvent,
    compute_tire_degradation,
    simulate_race,
    validate_strategy,
)


def test_exact_hand_calculated_6_lap_race(clean_sim_cfg):
    """Hand-computed 6-lap race: SOFT (L1-3) -> HARD (L4-6), pit on lap 3.

    Base=90.0, fuel_eff=0.10, pit_loss_green=20.0
    SOFT: offset=-1.0, lin_deg=0.20
    HARD: offset=+0.5, lin_deg=0.05

    Lap 1 (S, age=1): 90 - 1.0 + 0.00 + 0.50 = 89.50
    Lap 2 (S, age=2): 90 - 1.0 + 0.20 + 0.40 = 89.60
    Lap 3 (S, age=3): 90 - 1.0 + 0.40 + 0.30 + 20.0 (pit) = 109.70
    Lap 4 (H, age=1): 90 + 0.5 + 0.00 + 0.20 = 90.70
    Lap 5 (H, age=2): 90 + 0.5 + 0.05 + 0.10 = 90.65
    Lap 6 (H, age=3): 90 + 0.5 + 0.10 + 0.00 = 90.60
    Total = 288.80 + 271.95 = 560.75 s
    """
    plan = StrategyPlan.from_compounds_and_pits(("SOFT", "HARD"), (3,), total_laps=6)
    res = simulate_race(plan, clean_sim_cfg)
    assert res.total_race_time_s == pytest.approx(560.75, abs=1e-9)
    assert res.total_pit_loss_s == pytest.approx(20.0, abs=1e-9)
    assert res.total_deg_loss_s == pytest.approx(0.75, abs=1e-9)
    assert res.total_fuel_loss_s == pytest.approx(1.50, abs=1e-9)


def test_tire_cliff_and_temp_scaling():
    params = CompoundParams("SOFT", -0.5, 0.10, 0.0, cliff_lap=10, cliff_penalty_s=0.20, max_recommended_stint=20)
    # At age 14 (4 laps past cliff): lin = 0.10*13 = 1.30, cliff = 0.20 * 4^1.5 = 1.60 -> 2.90
    deg_ref = compute_tire_degradation(params, tire_age=14, track_temp_c=32.0, reference_track_temp_c=32.0)
    assert deg_ref == pytest.approx(2.90, abs=1e-9)

    # +10°C above ref with sensitivity 0.012 -> factor = 1.12
    deg_hot = compute_tire_degradation(params, tire_age=14, track_temp_c=42.0, reference_track_temp_c=32.0, temp_sensitivity=0.012)
    assert deg_hot == pytest.approx(2.90 * 1.12, abs=1e-9)


def test_pit_loss_green_vs_vsc_vs_sc(clean_sim_cfg):
    plan = StrategyPlan.from_compounds_and_pits(("SOFT", "HARD"), (3,), total_laps=6)
    res_green = simulate_race(plan, clean_sim_cfg)

    cfg_vsc = SimulationConfig(**{**clean_sim_cfg.__dict__, "safety_car_events": (SafetyCarEvent(3, 3, "VSC"),)})
    cfg_sc = SimulationConfig(**{**clean_sim_cfg.__dict__, "safety_car_events": (SafetyCarEvent(3, 3, "SC"),)})
    res_vsc = simulate_race(plan, cfg_vsc)
    res_sc = simulate_race(plan, cfg_sc)

    assert res_green.total_pit_loss_s == pytest.approx(20.0)
    assert res_vsc.total_pit_loss_s == pytest.approx(12.0)
    assert res_sc.total_pit_loss_s == pytest.approx(9.0)


def test_traffic_window_and_weather_mismatch(clean_sim_cfg):
    cfg = SimulationConfig(
        **{
            **clean_sim_cfg.__dict__,
            "traffic_loss_per_lap_s": 0.50,
            "traffic_window_laps": 2,
            "weather_events": (WeatherEvent(5, 6, "WET"),),
        }
    )
    plan = StrategyPlan.from_compounds_and_pits(("SOFT", "HARD"), (3,), total_laps=6)
    res = simulate_race(plan, cfg)
    # Traffic applies to laps 4 and 5: 2 * 0.50 = 1.00s
    assert res.total_traffic_loss_s == pytest.approx(1.00, abs=1e-9)
    # Slick on WET on laps 5 and 6: 2 * 14.0 = 28.0s
    assert res.total_weather_loss_s == pytest.approx(28.0, abs=1e-9)


def test_validation_rejects_invalid_strategies(clean_sim_cfg):
    # Single dry compound violation
    one_comp = StrategyPlan.from_compounds_and_pits(("MEDIUM", "MEDIUM"), (3,), total_laps=6)
    assert any("two distinct dry" in e.lower() for e in validate_strategy(one_comp, clean_sim_cfg, enforce_two_compound_rule=True))
    with pytest.raises(ValueError):
        simulate_race(one_comp, clean_sim_cfg, enforce_two_compound_rule=True)

    # Gap in laps
    gapped = StrategyPlan("Gap", (StintPlan("SOFT", 1, 2), StintPlan("HARD", 4, 6)))
    assert any("gap or overlap" in e.lower() for e in validate_strategy(gapped, clean_sim_cfg))

    # Wrong total distance
    short = StrategyPlan("Short", (StintPlan("SOFT", 1, 2), StintPlan("HARD", 3, 5)))
    assert any("race distance" in e.lower() for e in validate_strategy(short, clean_sim_cfg))

    # Tire allocation exceeded
    triple_soft = StrategyPlan.from_compounds_and_pits(("SOFT", "SOFT", "HARD"), (2, 4), total_laps=6)
    errs = validate_strategy(triple_soft, clean_sim_cfg, max_sets_per_compound={"SOFT": 1, "HARD": 2})
    assert any("allocation exceeded" in e.lower() for e in errs)


def test_tire_age_resets_and_sc_reduces_wear(clean_sim_cfg):
    cfg = SimulationConfig(
        **{
            **clean_sim_cfg.__dict__,
            "safety_car_events": (SafetyCarEvent(2, 2, "SC"),),
            "sc_wear_factor": 0.20,
        }
    )
    plan = StrategyPlan.from_compounds_and_pits(("SOFT", "HARD"), (3,), total_laps=6)
    res = simulate_race(plan, cfg)
    ages = res.laps_df["TireAge"].tolist()
    # Lap 1: age 1.0 (green -> +1.0), Lap 2: age 2.0 (SC -> +0.2), Lap 3: age 2.2 (pit), Lap 4: RESET to 1.0
    assert ages == pytest.approx([1.0, 2.0, 2.2, 1.0, 2.0, 3.0], abs=1e-9)
