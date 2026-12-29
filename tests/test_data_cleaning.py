"""Unit tests for data cleaning audit logic."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_cleaning import CleaningConfig, clean_laps_for_modeling


def test_clean_laps_filters_all_anomalies(synthetic_laps_for_cleaning):
    clean_df, report = clean_laps_for_modeling(
        synthetic_laps_for_cleaning,
        total_laps=50,
        config=CleaningConfig(outlier_threshold_pct=1.07, fuel_effect_s_per_lap=0.05),
    )
    assert report.total_laps == 15
    # Only laps 2, 3 (MEDIUM) and 13, 15 (HARD) survive all filters
    assert sorted(clean_df["LapNumber"].tolist()) == [2, 3, 13, 15]
    assert report.retained_laps == 4
    assert "FuelCorrectedLapTime" in clean_df.columns
    assert "StintRelativeDelta" in clean_df.columns
    assert "StintGroup" in clean_df.columns


def test_clean_laps_handles_empty_and_missing_columns():
    clean_empty, rep_empty = clean_laps_for_modeling(pd.DataFrame(), total_laps=50)
    assert clean_empty.empty
    assert rep_empty.total_laps == 0

    bad_df = pd.DataFrame([{"Driver": "VER", "LapNumber": 2}])
    clean_bad, rep_bad = clean_laps_for_modeling(bad_df, total_laps=50)
    assert clean_bad.empty
    assert "missing_lap_time" in rep_bad.excluded_reasons
