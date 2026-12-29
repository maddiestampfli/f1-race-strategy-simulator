"""Shared synthetic fixtures with known analytical ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CompoundParams
from src.race_simulator import SimulationConfig


@pytest.fixture
def simple_compounds() -> dict[str, CompoundParams]:
    """Deterministic linear-only compounds for hand-calculated verification."""
    return {
        "SOFT": CompoundParams("SOFT", pace_offset_s=-1.0, linear_deg_s_per_lap=0.20, quad_deg_s_per_lap2=0.0, cliff_lap=50, cliff_penalty_s=0.0, max_recommended_stint=30),
        "MEDIUM": CompoundParams("MEDIUM", pace_offset_s=0.0, linear_deg_s_per_lap=0.10, quad_deg_s_per_lap2=0.0, cliff_lap=50, cliff_penalty_s=0.0, max_recommended_stint=40),
        "HARD": CompoundParams("HARD", pace_offset_s=0.5, linear_deg_s_per_lap=0.05, quad_deg_s_per_lap2=0.0, cliff_lap=50, cliff_penalty_s=0.0, max_recommended_stint=50),
        "INTERMEDIATE": CompoundParams("INTERMEDIATE", pace_offset_s=1.5, linear_deg_s_per_lap=0.06, quad_deg_s_per_lap2=0.0, cliff_lap=50, cliff_penalty_s=0.0, max_recommended_stint=40),
        "WET": CompoundParams("WET", pace_offset_s=3.5, linear_deg_s_per_lap=0.04, quad_deg_s_per_lap2=0.0, cliff_lap=50, cliff_penalty_s=0.0, max_recommended_stint=45),
    }


@pytest.fixture
def clean_sim_cfg(simple_compounds) -> SimulationConfig:
    """Zero-evolution, zero-traffic 6-lap config for exact hand-computed math tests."""
    return SimulationConfig(
        total_laps=6,
        base_lap_time_s=90.0,
        pit_loss_green_s=20.0,
        pit_loss_vsc_s=12.0,
        pit_loss_sc_s=9.0,
        fuel_effect_s_per_lap=0.10,
        track_temp_c=32.0,
        reference_track_temp_c=32.0,
        temp_deg_sensitivity=0.012,
        track_evolution_s_per_lap=0.0,
        deg_scale=1.0,
        traffic_loss_per_lap_s=0.0,
        traffic_window_laps=0,
        sc_pace_penalty_s=25.0,
        vsc_pace_penalty_s=15.0,
        compound_params=simple_compounds,
    )


@pytest.fixture
def synthetic_laps_for_cleaning() -> pd.DataFrame:
    """Synthetic laps containing clean rows plus every category of excluded anomaly."""
    rows = [
        # Valid clean laps for D1 stint 1 (MEDIUM)
        {"Driver": "D1", "LapNumber": 1, "LapTimeSeconds": 98.0, "Compound": "MEDIUM", "TyreLife": 1, "Stint": 1, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},  # Lap 1 -> excluded
        {"Driver": "D1", "LapNumber": 2, "LapTimeSeconds": 92.0, "Compound": "MEDIUM", "TyreLife": 2, "Stint": 1, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},
        {"Driver": "D1", "LapNumber": 3, "LapTimeSeconds": 92.1, "Compound": "MEDIUM", "TyreLife": 3, "Stint": 1, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},
        {"Driver": "D1", "LapNumber": 4, "LapTimeSeconds": 92.2, "Compound": "MEDIUM", "TyreLife": 4, "Stint": 1, "IsPitInLap": True, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},  # Pit in -> excluded
        {"Driver": "D1", "LapNumber": 5, "LapTimeSeconds": 105.0, "Compound": "HARD", "TyreLife": 1, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": True, "TrackStatus": "1", "IsAccurate": True},  # Pit out -> excluded
        {"Driver": "D1", "LapNumber": 6, "LapTimeSeconds": 120.0, "Compound": "HARD", "TyreLife": 2, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "4", "IsAccurate": True},  # SC -> excluded
        {"Driver": "D1", "LapNumber": 7, "LapTimeSeconds": 108.0, "Compound": "HARD", "TyreLife": 3, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "6", "IsAccurate": True},  # VSC -> excluded
        {"Driver": "D1", "LapNumber": 8, "LapTimeSeconds": 115.0, "Compound": "HARD", "TyreLife": 4, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "7", "IsAccurate": True},  # VSC ending -> excluded
        {"Driver": "D1", "LapNumber": 9, "LapTimeSeconds": 92.5, "Compound": "HARD", "TyreLife": 5, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "5", "IsAccurate": True},  # Red flag -> excluded
        {"Driver": "D1", "LapNumber": 10, "LapTimeSeconds": np.nan, "Compound": "HARD", "TyreLife": 6, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},  # Missing time -> excluded
        {"Driver": "D1", "LapNumber": 11, "LapTimeSeconds": 92.6, "Compound": "UNKNOWN", "TyreLife": 7, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},  # Unknown comp -> excluded
        {"Driver": "D1", "LapNumber": 12, "LapTimeSeconds": 92.6, "Compound": "HARD", "TyreLife": 8, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": False},  # Inaccurate -> excluded
        {"Driver": "D1", "LapNumber": 13, "LapTimeSeconds": 92.4, "Compound": "HARD", "TyreLife": 9, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},  # Clean!
        {"Driver": "D1", "LapNumber": 14, "LapTimeSeconds": 130.0, "Compound": "HARD", "TyreLife": 10, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},  # Outlier -> excluded
        {"Driver": "D1", "LapNumber": 15, "LapTimeSeconds": 92.5, "Compound": "HARD", "TyreLife": 11, "Stint": 2, "IsPitInLap": False, "IsPitOutLap": False, "TrackStatus": "1", "IsAccurate": True},  # Clean!
    ]
    return pd.DataFrame(rows)
