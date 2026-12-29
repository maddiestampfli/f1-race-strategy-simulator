"""Data cleaning and fuel-correction pipeline for historical F1 lap data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CleaningConfig:
    """Configuration controlling which non-representative laps are excluded."""

    exclude_lap_one: bool = True
    exclude_pit_laps: bool = True
    exclude_sc_vsc: bool = True
    exclude_inaccurate: bool = True
    outlier_threshold_pct: float = 1.07  # Drop laps > 107% of per-compound median
    fuel_effect_s_per_lap: float = 0.055  # Estimated lap-time penalty per lap of fuel
    min_baseline_laps: int = 2  # Number of earliest clean laps used for stint baseline
    dry_compounds_only: bool = True


@dataclass
class CleaningReport:
    """Audit summary of rows retained and removed during data cleaning."""

    total_laps: int = 0
    retained_laps: int = 0
    excluded_reasons: Dict[str, int] = field(default_factory=dict)

    @property
    def retained_pct(self) -> float:
        if self.total_laps == 0:
            return 0.0
        return 100.0 * self.retained_laps / self.total_laps

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            {"Stage / Filter": "Total Raw Laps", "Count": self.total_laps, "Share (%)": 100.0 if self.total_laps else 0.0}
        ]
        for reason, count in self.excluded_reasons.items():
            pct = (100.0 * count / self.total_laps) if self.total_laps else 0.0
            rows.append({"Stage / Filter": f"Excluded: {reason}", "Count": -count, "Share (%)": round(pct, 1)})
        rows.append(
            {"Stage / Filter": "Retained Clean Laps", "Count": self.retained_laps, "Share (%)": round(self.retained_pct, 1)}
        )
        return pd.DataFrame(rows)


def _has_flagged_status(series: pd.Series) -> pd.Series:
    """Return True where TrackStatus contains SC ('4'), Red Flag ('5'), or VSC ('6'/'7')."""
    text = series.fillna("").astype(str)
    return (
        text.str.contains("4", regex=False)
        | text.str.contains("5", regex=False)
        | text.str.contains("6", regex=False)
        | text.str.contains("7", regex=False)
    )


def clean_laps_for_modeling(
    laps_df: pd.DataFrame,
    total_laps: int,
    config: CleaningConfig | None = None,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Filter non-representative laps and compute fuel-corrected, stint-relative deltas.

    To avoid confounding tire wear with differences in car/driver pace, each clean
    lap is normalized against the median fuel-corrected lap time of the opening
    clean laps of its own driver-stint.
    """
    cfg = config or CleaningConfig()
    report = CleaningReport(total_laps=0 if laps_df is None else len(laps_df))

    if laps_df is None or laps_df.empty:
        return pd.DataFrame(), report

    df = laps_df.copy()

    # Ensure required columns exist with sensible fallbacks
    if "LapTimeSeconds" not in df.columns:
        report.excluded_reasons["missing_lap_time"] = len(df)
        return pd.DataFrame(), report

    if "Compound" not in df.columns:
        report.excluded_reasons["missing_tire_info"] = len(df)
        return pd.DataFrame(), report

    df["Compound"] = df["Compound"].fillna("UNKNOWN").astype(str).str.strip().str.upper()

    if "TyreLife" not in df.columns:
        report.excluded_reasons["missing_tire_info"] = len(df)
        return pd.DataFrame(), report

    # Sequential filtering so each exclusion count is disjoint and auditable
    excluded: Dict[str, int] = {}

    # 1. Missing / non-positive lap time
    valid_time = df["LapTimeSeconds"].notna() & np.isfinite(df["LapTimeSeconds"]) & (df["LapTimeSeconds"] > 0)
    excluded["Missing / invalid lap time"] = int((~valid_time).sum())
    df = df.loc[valid_time].copy()

    # 2. Missing tire information
    valid_tire = (
        df["Compound"].notna()
        & (~df["Compound"].isin(["UNKNOWN", "NAN", "NONE", ""]))
        & df["TyreLife"].notna()
        & np.isfinite(df["TyreLife"])
        & (df["TyreLife"] >= 1)
    )
    excluded["Missing tire compound / age"] = int((~valid_tire).sum())
    df = df.loc[valid_tire].copy()

    if cfg.dry_compounds_only:
        is_dry = df["Compound"].isin(["SOFT", "MEDIUM", "HARD"])
        excluded["Wet / inter laps (dry filter)"] = int((~is_dry).sum())
        df = df.loc[is_dry].copy()

    if df.empty:
        report.excluded_reasons = excluded
        return df, report

    # 3. Lap 1 (standing start & heavy pack congestion)
    if cfg.exclude_lap_one and "LapNumber" in df.columns:
        is_lap1 = df["LapNumber"] == 1
        excluded["Lap 1 (standing start)"] = int(is_lap1.sum())
        df = df.loc[~is_lap1].copy()

    # 4. Pit-in and pit-out laps
    if cfg.exclude_pit_laps:
        pit_mask = pd.Series(False, index=df.index)
        if "IsPitInLap" in df.columns:
            pit_mask = pit_mask | df["IsPitInLap"].fillna(False).astype(bool)
        if "IsPitOutLap" in df.columns:
            pit_mask = pit_mask | df["IsPitOutLap"].fillna(False).astype(bool)
        if "PitInTime" in df.columns:
            pit_mask = pit_mask | df["PitInTime"].notna()
        if "PitOutTime" in df.columns:
            pit_mask = pit_mask | df["PitOutTime"].notna()
        excluded["Pit-in / pit-out laps"] = int(pit_mask.sum())
        df = df.loc[~pit_mask].copy()

    # 5. Safety Car / VSC / Red Flag laps
    if cfg.exclude_sc_vsc and "TrackStatus" in df.columns:
        sc_mask = _has_flagged_status(df["TrackStatus"])
        excluded["SC / VSC / Red Flag laps"] = int(sc_mask.sum())
        df = df.loc[~sc_mask].copy()

    # 6. FastF1 timing accuracy flag
    if cfg.exclude_inaccurate and "IsAccurate" in df.columns:
        inacc_mask = ~df["IsAccurate"].fillna(True).astype(bool)
        excluded["Inaccurate timing flag"] = int(inacc_mask.sum())
        df = df.loc[~inacc_mask].copy()

    if df.empty:
        report.excluded_reasons = excluded
        return df, report

    # Fuel correction: higher fuel load early in the race makes cars heavier & slower
    effective_total_laps = max(int(total_laps), int(df["LapNumber"].max()) if "LapNumber" in df.columns else 1)
    if "LapNumber" in df.columns:
        laps_remaining = (effective_total_laps - df["LapNumber"]).clip(lower=0)
    else:
        laps_remaining = 0.0
    df["FuelCorrectionSeconds"] = cfg.fuel_effect_s_per_lap * laps_remaining
    df["FuelCorrectedLapTime"] = df["LapTimeSeconds"] - df["FuelCorrectionSeconds"]

    # 7. Outlier removal (> threshold_pct * median fuel-corrected lap time per compound)
    compound_medians = df.groupby("Compound")["FuelCorrectedLapTime"].transform("median")
    upper_bound = compound_medians * cfg.outlier_threshold_pct
    lower_bound = compound_medians * 0.90
    is_outlier = (df["FuelCorrectedLapTime"] > upper_bound) | (df["FuelCorrectedLapTime"] < lower_bound)
    excluded[f"Outliers (>{(cfg.outlier_threshold_pct - 1) * 100:.0f}% / <-10%)"] = int(is_outlier.sum())
    df = df.loc[~is_outlier].copy()

    if df.empty:
        report.excluded_reasons = excluded
        return df, report

    # Construct unique stint identifier for leakage-free GroupKFold splitting
    driver_col = df["Driver"].astype(str) if "Driver" in df.columns else pd.Series("DRV", index=df.index)
    stint_col = df["Stint"].fillna(0).astype(int).astype(str) if "Stint" in df.columns else pd.Series("1", index=df.index)
    df["StintGroup"] = driver_col + "_S" + stint_col

    sort_cols = ["StintGroup", "TyreLife"]
    if "LapNumber" in df.columns:
        sort_cols.append("LapNumber")
    df = df.sort_values(sort_cols).copy()

    # Stint baseline pace = median of the first `min_baseline_laps` clean laps of that stint
    baseline_map: Dict[str, float] = {}
    first_age_map: Dict[str, float] = {}
    for stint_id, grp in df.groupby("StintGroup", sort=False):
        head = grp.head(max(1, cfg.min_baseline_laps))
        baseline_map[stint_id] = float(head["FuelCorrectedLapTime"].median())
        first_age_map[stint_id] = float(head["TyreLife"].min())

    df["StintBaselinePace"] = df["StintGroup"].map(baseline_map)
    df["StintFirstCleanAge"] = df["StintGroup"].map(first_age_map)
    # Age elapsed since stint baseline; lets us fit degradation relative to stint start
    df["AgeFromBaseline"] = (df["TyreLife"] - df["StintFirstCleanAge"]).clip(lower=0)
    df["StintRelativeDelta"] = df["FuelCorrectedLapTime"] - df["StintBaselinePace"]

    report.excluded_reasons = excluded
    report.retained_laps = len(df)
    return df.reset_index(drop=True), report
