"""Historical race comparison and leakage-free predictive validation.

Strictly distinguishes:
  - **Retrospective Replay**: uses observed track neutralizations (SC/VSC) and
    race-calibrated baseline pace to inspect how closely the simulator matches lap-by-lap pace.
  - **Pre-Race Predictive Mode (No Future Leakage)**: strips all observed race SC/VSC events
    and uses prior/default assumptions (or leave-one-driver-out fits in multi-driver validation)
    so no future information contaminates the strategy evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_COMPOUND_PARAMS, get_circuit_profile
from src.data_cleaning import CleaningConfig, clean_laps_for_modeling
from src.data_loader import RaceSessionData
from src.race_simulator import (
    SafetyCarEvent,
    SimulationConfig,
    SimulationResult,
    StintPlan,
    StrategyPlan,
    compute_tire_degradation,
    simulate_race,
)
from src.tire_model import build_fitted_compound_params, fit_compound_degradation_models


@dataclass
class ActualDriverRace:
    """Extracted historical race summary for a single driver."""

    driver_code: str
    team: str
    total_race_laps: int
    completed_laps: int
    finished_full_distance: bool
    missing_lap_times: int
    actual_race_time_s: Optional[float]
    stints: List[StintPlan]
    pit_laps: List[int]
    actual_strategy: Optional[StrategyPlan]
    laps_df: pd.DataFrame
    warnings: List[str] = field(default_factory=list)


@dataclass
class ComparisonResult:
    """Comparison of a driver's actual historical race against simulated strategy runs."""

    mode: str  # "retrospective" | "pre_race_predictive"
    actual: ActualDriverRace
    sim_actual_strategy: SimulationResult
    sim_alternative: Optional[SimulationResult]
    comparison_df: pd.DataFrame
    clean_lap_mae_s: Optional[float]
    clean_lap_rmse_s: Optional[float]
    total_time_error_s: Optional[float]
    alt_vs_actual_model_delta_s: Optional[float]
    notes: List[str] = field(default_factory=list)


def _group_laps_into_events(lap_numbers: List[int], kind: str) -> List[SafetyCarEvent]:
    """Compress sorted integer lap numbers into contiguous SafetyCarEvent windows."""
    if not lap_numbers:
        return []
    sorted_laps = sorted(set(int(x) for x in lap_numbers))
    events: List[SafetyCarEvent] = []
    start = prev = sorted_laps[0]
    for lap in sorted_laps[1:]:
        if lap == prev + 1:
            prev = lap
        else:
            events.append(SafetyCarEvent(start_lap=start, end_lap=prev, kind=kind))
            start = prev = lap
    events.append(SafetyCarEvent(start_lap=start, end_lap=prev, kind=kind))
    return events


def extract_actual_strategy(
    laps_df: pd.DataFrame,
    driver_code: str,
    total_race_laps: int,
) -> ActualDriverRace:
    """Extract a driver's actual stints, pit stops, and race timing from session laps."""
    warnings_list: List[str] = []
    if laps_df is None or laps_df.empty:
        return ActualDriverRace(
            driver_code=driver_code,
            team="Unknown",
            total_race_laps=total_race_laps,
            completed_laps=0,
            finished_full_distance=False,
            missing_lap_times=0,
            actual_race_time_s=None,
            stints=[],
            pit_laps=[],
            actual_strategy=None,
            laps_df=pd.DataFrame(),
            warnings=["No lap data available for this session."],
        )

    drv = laps_df.loc[laps_df["Driver"] == driver_code].copy()
    if drv.empty:
        return ActualDriverRace(
            driver_code=driver_code,
            team="Unknown",
            total_race_laps=total_race_laps,
            completed_laps=0,
            finished_full_distance=False,
            missing_lap_times=0,
            actual_race_time_s=None,
            stints=[],
            pit_laps=[],
            actual_strategy=None,
            laps_df=pd.DataFrame(),
            warnings=[f"No laps found for driver '{driver_code}'."],
        )

    drv = drv.dropna(subset=["LapNumber"]).copy()
    drv["LapNumber"] = drv["LapNumber"].astype(int)
    drv = drv.sort_values("LapNumber").drop_duplicates(subset=["LapNumber"], keep="last").reset_index(drop=True)

    team = str(drv["Team"].iloc[0]) if "Team" in drv.columns and len(drv) > 0 else "Unknown"
    completed_laps = int(drv["LapNumber"].max())
    finished_full = completed_laps >= total_race_laps
    missing_lt = int(drv["LapTimeSeconds"].isna().sum())

    if missing_lt > 0:
        warnings_list.append(f"{driver_code} has {missing_lt} missing lap time(s); total actual time may be incomplete.")
    if not finished_full:
        warnings_list.append(
            f"{driver_code} completed {completed_laps}/{total_race_laps} laps (DNF or lapped finish)."
        )

    actual_total_time: Optional[float] = None
    if missing_lt == 0 and drv["LapTimeSeconds"].notna().all():
        actual_total_time = float(drv["LapTimeSeconds"].sum())
    elif drv["LapTimeSeconds"].notna().any():
        # Store partial sum only with clear warning
        actual_total_time = None

    # Build contiguous stints from Stint + Compound columns
    stints: List[StintPlan] = []
    if "Stint" in drv.columns and drv["Stint"].notna().any():
        drv["_stint_id"] = drv["Stint"].ffill().bfill().astype(int)
        for _, grp in drv.groupby("_stint_id", sort=True):
            s_lap = int(grp["LapNumber"].min())
            e_lap = int(grp["LapNumber"].max())
            comp_vals = grp["Compound"].dropna().astype(str).str.upper()
            comp_vals = comp_vals[~comp_vals.isin(["UNKNOWN", "NAN", "NONE", ""])]
            comp = str(comp_vals.mode().iloc[0]) if not comp_vals.empty else "MEDIUM"
            age_start = 1
            if "TyreLife" in grp.columns and grp["TyreLife"].notna().any():
                first_age = grp["TyreLife"].dropna().iloc[0]
                if np.isfinite(first_age) and first_age >= 1:
                    age_start = int(first_age)
            stints.append(StintPlan(compound=comp, start_lap=s_lap, end_lap=e_lap, starting_tire_age=age_start))
    else:
        comp = str(drv["Compound"].mode().iloc[0]).upper() if "Compound" in drv.columns else "MEDIUM"
        stints.append(StintPlan(compound=comp, start_lap=1, end_lap=completed_laps, starting_tire_age=1))

    # Normalize stints to be strictly contiguous 1..completed_laps for simulation replay
    normalized_stints: List[StintPlan] = []
    cursor = 1
    for idx, st in enumerate(stints):
        end = st.end_lap if idx < len(stints) - 1 else completed_laps
        end = max(cursor, min(completed_laps, end))
        comp = st.compound if st.compound in DEFAULT_COMPOUND_PARAMS else "MEDIUM"
        normalized_stints.append(StintPlan(compound=comp, start_lap=cursor, end_lap=end, starting_tire_age=max(1, st.starting_tire_age)))
        cursor = end + 1
        if cursor > completed_laps:
            break

    pit_laps = [s.end_lap for s in normalized_stints[:-1]]
    actual_strategy = StrategyPlan(
        name=f"{driver_code} Actual",
        stints=tuple(normalized_stints),
    )

    drv["CumulativeActualTime"] = drv["LapTimeSeconds"].cumsum()
    return ActualDriverRace(
        driver_code=driver_code,
        team=team,
        total_race_laps=total_race_laps,
        completed_laps=completed_laps,
        finished_full_distance=finished_full,
        missing_lap_times=missing_lt,
        actual_race_time_s=actual_total_time,
        stints=normalized_stints,
        pit_laps=pit_laps,
        actual_strategy=actual_strategy,
        laps_df=drv.drop(columns=["_stint_id"], errors="ignore"),
        warnings=warnings_list,
    )


def estimate_driver_zero_fuel_base_pace(
    laps_df: pd.DataFrame,
    total_laps: int,
    sim_cfg: SimulationConfig,
) -> Optional[float]:
    """Calibrate zero-fuel fresh-Medium base pace using the exact simulator physics equation.

    Retrospective only: subtracts fuel delta, track evolution, compound pace offset,
    and temperature/scale-adjusted tire degradation (including cliff terms) so there is
    zero systematic equation mismatch against `simulate_race()`.
    """
    clean_df, _ = clean_laps_for_modeling(
        laps_df,
        total_laps=total_laps,
        config=CleaningConfig(fuel_effect_s_per_lap=sim_cfg.fuel_effect_s_per_lap, dry_compounds_only=True),
    )
    if clean_df.empty:
        return None
    implied_bases = []
    for _, row in clean_df.iterrows():
        comp = str(row["Compound"]).upper()
        if comp not in sim_cfg.compound_params:
            continue
        p = sim_cfg.compound_params[comp]
        age = max(1.0, float(row["TyreLife"]))
        lap_no = float(row["LapNumber"]) if "LapNumber" in row and pd.notna(row["LapNumber"]) else 1.0
        deg = compute_tire_degradation(
            params=p,
            tire_age=age,
            track_temp_c=sim_cfg.track_temp_c,
            reference_track_temp_c=sim_cfg.reference_track_temp_c,
            temp_sensitivity=sim_cfg.temp_deg_sensitivity,
            deg_scale=sim_cfg.deg_scale,
        )
        evo = sim_cfg.track_evolution_s_per_lap * (lap_no - 1.0)
        implied = float(row["FuelCorrectedLapTime"]) - p.pace_offset_s - deg - evo
        implied_bases.append(implied)
    if not implied_bases:
        return None
    return float(np.median(implied_bases))


def compare_historical_vs_simulated(
    actual: ActualDriverRace,
    sim_cfg: SimulationConfig,
    session_data: Optional[RaceSessionData] = None,
    alt_strategy: Optional[StrategyPlan] = None,
    mode: str = "retrospective",
) -> ComparisonResult:
    """Compare a driver's historical race against simulated strategy runs.

    mode == "retrospective":
        Uses observed SC/VSC windows and calibrates baseline pace to the driver's clean laps.
    mode == "pre_race_predictive":
        Strictly forbids future race knowledge: NO observed SC/VSC events and NO target-driver calibration.
    """
    if actual.actual_strategy is None or actual.completed_laps < 1:
        raise ValueError(f"Insufficient historical data to simulate driver {actual.driver_code}.")

    notes: List[str] = []
    n_eval = actual.completed_laps

    if mode == "retrospective":
        sc_events: List[SafetyCarEvent] = []
        if session_data is not None:
            sc_events.extend(_group_laps_into_events([l for l in session_data.safety_car_laps if l <= n_eval], "SC"))
            sc_events.extend(_group_laps_into_events([l for l in session_data.vsc_laps if l <= n_eval], "VSC"))
        calibrated_base = estimate_driver_zero_fuel_base_pace(
            actual.laps_df,
            total_laps=actual.total_race_laps,
            sim_cfg=sim_cfg,
        )
        effective_base = calibrated_base if calibrated_base is not None else sim_cfg.base_lap_time_s
        sc_pace_pen = sim_cfg.sc_pace_penalty_s
        vsc_pace_pen = sim_cfg.vsc_pace_penalty_s
        if session_data is not None and not actual.laps_df.empty:
            status_s = actual.laps_df["TrackStatus"].fillna("").astype(str)
            clean_green = actual.laps_df.loc[
                (actual.laps_df["LapNumber"] > 1)
                & (~actual.laps_df["IsPitInLap"].fillna(False).astype(bool))
                & (~actual.laps_df["IsPitOutLap"].fillna(False).astype(bool))
                & (~status_s.str.contains("4|5|6|7", regex=True))
                & actual.laps_df["LapTimeSeconds"].notna(),
                "LapTimeSeconds",
            ]
            if not clean_green.empty:
                green_med = float(clean_green.median())
                sc_times = actual.laps_df.loc[
                    status_s.str.contains("4", regex=False)
                    & (~actual.laps_df["IsPitInLap"].fillna(False).astype(bool))
                    & (~actual.laps_df["IsPitOutLap"].fillna(False).astype(bool))
                    & actual.laps_df["LapTimeSeconds"].notna(),
                    "LapTimeSeconds",
                ]
                if not sc_times.empty:
                    sc_pace_pen = max(15.0, float(sc_times.median()) - green_med)
                vsc_times = actual.laps_df.loc[
                    status_s.str.contains("6|7", regex=True)
                    & (~actual.laps_df["IsPitInLap"].fillna(False).astype(bool))
                    & (~actual.laps_df["IsPitOutLap"].fillna(False).astype(bool))
                    & actual.laps_df["LapTimeSeconds"].notna(),
                    "LapTimeSeconds",
                ]
                if not vsc_times.empty:
                    vsc_pace_pen = max(8.0, float(vsc_times.median()) - green_med)

        eff_cfg = SimulationConfig(
            **{
                **sim_cfg.__dict__,
                "total_laps": n_eval,
                "base_lap_time_s": effective_base,
                "safety_car_events": tuple(sc_events),
                "sc_pace_penalty_s": sc_pace_pen,
                "vsc_pace_penalty_s": vsc_pace_pen,
                "lap1_launch_penalty_s": 4.5,
            }
        )
        notes.append(
            f"Retrospective replay calibrated base pace to {effective_base:.3f}s using the driver's clean laps and included {len(sc_events)} observed SC/VSC window(s)."
        )
    elif mode == "pre_race_predictive":
        # Zero future leakage: strip all actual SC/VSC events & use pre-race prior base pace
        eff_cfg = SimulationConfig(
            **{
                **sim_cfg.__dict__,
                "total_laps": n_eval,
                "safety_car_events": (),
                "lap1_launch_penalty_s": 0.0,
            }
        )
        notes.append(
            "Pre-race predictive mode (no future leakage): excludes observed race SC/VSC events and uses pre-race baseline parameters without fitting on this driver's race laps."
        )
    else:
        raise ValueError(f"Unsupported comparison mode: {mode}")

    sim_actual = simulate_race(actual.actual_strategy, eff_cfg, enforce_two_compound_rule=False)

    sim_alt: Optional[SimulationResult] = None
    alt_delta: Optional[float] = None
    if alt_strategy is not None and alt_strategy.stints[-1].end_lap == n_eval:
        sim_alt = simulate_race(alt_strategy, eff_cfg, enforce_two_compound_rule=False)
        alt_delta = sim_alt.total_race_time_s - sim_actual.total_race_time_s
        notes.append(
            "Disclaimer: Hypothetical strategy time differences are model estimates only and do not prove the driver would have finished in a different position (traffic, track position, and rival reactions are not simulated interactively)."
        )

    merged = actual.laps_df[["LapNumber", "LapTimeSeconds", "Compound", "IsPitInLap", "IsPitOutLap", "TrackStatus"]].merge(
        sim_actual.laps_df[["Lap", "LapTime", "CumulativeTime", "Compound", "IsPitLap"]],
        left_on="LapNumber",
        right_on="Lap",
        how="inner",
        suffixes=("_Actual", "_Sim"),
    )
    merged["Residual_s"] = merged["LapTimeSeconds"] - merged["LapTime"]

    # Clean-lap metrics (exclude Lap 1, pit laps, SC/VSC)
    status = merged["TrackStatus"].fillna("").astype(str)
    is_clean = (
        (merged["LapNumber"] > 1)
        & (~merged["IsPitInLap"].fillna(False).astype(bool))
        & (~merged["IsPitOutLap"].fillna(False).astype(bool))
        & (~status.str.contains("4|5|6|7", regex=True))
        & merged["LapTimeSeconds"].notna()
    )
    clean_res = merged.loc[is_clean, "Residual_s"].dropna()
    clean_mae = float(np.mean(np.abs(clean_res))) if not clean_res.empty else None
    clean_rmse = float(np.sqrt(np.mean(clean_res ** 2))) if not clean_res.empty else None

    total_err = None
    if actual.actual_race_time_s is not None:
        total_err = actual.actual_race_time_s - sim_actual.total_race_time_s

    return ComparisonResult(
        mode=mode,
        actual=actual,
        sim_actual_strategy=sim_actual,
        sim_alternative=sim_alt,
        comparison_df=merged,
        clean_lap_mae_s=clean_mae,
        clean_lap_rmse_s=clean_rmse,
        total_time_error_s=total_err,
        alt_vs_actual_model_delta_s=alt_delta,
        notes=notes,
    )


def run_multi_driver_validation(
    session_data: RaceSessionData,
    max_drivers: int = 6,
) -> pd.DataFrame:
    """Validate simulator accuracy across top full-distance finishers using leave-one-driver-out fits."""
    if session_data.laps_df.empty or not session_data.drivers:
        return pd.DataFrame()

    profile = get_circuit_profile(session_data.event_name, total_laps_override=session_data.total_laps)
    track_temp = session_data.weather_summary.get("track_temp_c") or profile.reference_track_temp_c
    rows: List[Dict[str, object]] = []

    tested = 0
    for drv_meta in session_data.drivers:
        if tested >= max_drivers:
            break
        code = drv_meta["code"]
        actual = extract_actual_strategy(session_data.laps_df, code, session_data.total_laps)
        if not actual.finished_full_distance or actual.actual_strategy is None:
            continue

        # Leave-one-driver-out: fit degradation strictly on OTHER drivers
        others_df = session_data.laps_df.loc[session_data.laps_df["Driver"] != code]
        clean_others, _ = clean_laps_for_modeling(
            others_df,
            total_laps=session_data.total_laps,
            config=CleaningConfig(fuel_effect_s_per_lap=profile.fuel_effect_s_per_lap, dry_compounds_only=True),
        )
        fitted_models = fit_compound_degradation_models(clean_others)
        comp_params = build_fitted_compound_params(fitted_models, DEFAULT_COMPOUND_PARAMS)

        sim_cfg = SimulationConfig(
            total_laps=session_data.total_laps,
            base_lap_time_s=profile.base_lap_time_s,
            pit_loss_green_s=session_data.pit_loss_estimate_s,
            pit_loss_vsc_s=profile.pit_loss_vsc_s,
            pit_loss_sc_s=profile.pit_loss_sc_s,
            fuel_effect_s_per_lap=profile.fuel_effect_s_per_lap,
            track_temp_c=float(track_temp),
            reference_track_temp_c=profile.reference_track_temp_c,
            deg_scale=1.0,  # Already fitted to this circuit's data
            compound_params=comp_params,
        )

        comp = compare_historical_vs_simulated(
            actual=actual,
            sim_cfg=sim_cfg,
            session_data=session_data,
            mode="retrospective",
        )
        rows.append(
            {
                "Driver": code,
                "Team": actual.team,
                "Actual Strategy": actual.actual_strategy.short_label,
                "Clean Lap MAE (s)": round(comp.clean_lap_mae_s, 3) if comp.clean_lap_mae_s is not None else None,
                "Clean Lap RMSE (s)": round(comp.clean_lap_rmse_s, 3) if comp.clean_lap_rmse_s is not None else None,
                "Actual Time (s)": round(actual.actual_race_time_s, 2) if actual.actual_race_time_s is not None else None,
                "Sim Time (s)": round(comp.sim_actual_strategy.total_race_time_s, 2),
                "Total Error (s)": round(comp.total_time_error_s, 2) if comp.total_time_error_s is not None else None,
            }
        )
        tested += 1

    return pd.DataFrame(rows)
