"""Historical Formula 1 data loader (FastF1 + OpenF1) with local caching and demo fallback.

Never fabricates historical F1 data: synthetic data is strictly isolated in
`generate_synthetic_demo_session` and explicitly tagged `source="synthetic_demo"`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.config import (
    DEFAULT_CIRCUIT_LIST,
    DEFAULT_COMPOUND_PARAMS,
    FASTF1_CACHE_DIR,
    OPENF1_CACHE_DIR,
    get_circuit_profile,
)

logger = logging.getLogger(__name__)

# Use OS-native TLS certificate store when available (fixes Windows root CA lookup securely)
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

OPENF1_BASE_URL = "https://api.openf1.org/v1"


@dataclass
class RaceSessionData:
    """Standardized session container shared across all PitWall analytics modules."""

    source: str  # "fastf1_live" | "fastf1_cached" | "openf1" | "synthetic_demo"
    season: int
    event_name: str
    circuit_name: str
    session_type: str
    total_laps: int
    laps_df: pd.DataFrame
    weather_summary: Dict[str, Any] = field(default_factory=dict)
    weather_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    drivers: List[Dict[str, Any]] = field(default_factory=list)
    safety_car_laps: List[int] = field(default_factory=list)
    vsc_laps: List[int] = field(default_factory=list)
    red_flag_laps: List[int] = field(default_factory=list)
    pit_loss_estimate_s: float = 22.0
    pit_metrics: Dict[str, Optional[float]] = field(default_factory=dict)
    race_date: str = ""
    is_wet_race: bool = False
    warnings: List[str] = field(default_factory=list)

    @property
    def is_historical(self) -> bool:
        return self.source in {"fastf1_live", "fastf1_cached", "openf1"}

    @property
    def source_label(self) -> str:
        mapping = {
            "fastf1_live": "Historical — FastF1 (Downloaded & Cached)",
            "fastf1_cached": "Historical — FastF1 (Local Cache)",
            "openf1": "Historical — OpenF1 API",
            "synthetic_demo": "Synthetic Demonstration Dataset (NOT Historical F1 Data)",
        }
        return mapping.get(self.source, self.source)


def configure_fastf1_cache(cache_dir: Path | str = FASTF1_CACHE_DIR) -> Path:
    """Ensure FastF1 cache directory exists and enable caching."""
    import fastf1

    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    if hasattr(fastf1.Cache, "configure"):
        fastf1.Cache.configure(cache_dir=str(path))
    else:
        fastf1.Cache.enable_cache(str(path))
    return path


def _safe_timedelta_to_seconds(series: pd.Series) -> pd.Series:
    """Convert pandas Timedelta or numeric series safely to float seconds."""
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    return pd.to_numeric(series, errors="coerce")


def _extract_track_status_laps(laps_df: pd.DataFrame) -> Tuple[List[int], List[int], List[int]]:
    """Extract sorted unique lap numbers for SC ('4'), VSC ('6'/'7'), and Red Flag ('5')."""
    if laps_df.empty or "TrackStatus" not in laps_df.columns or "LapNumber" not in laps_df.columns:
        return [], [], []

    status = laps_df["TrackStatus"].fillna("").astype(str)
    sc_laps = sorted(
        int(x) for x in laps_df.loc[status.str.contains("4", regex=False), "LapNumber"].dropna().unique()
    )
    red_laps = sorted(
        int(x) for x in laps_df.loc[status.str.contains("5", regex=False), "LapNumber"].dropna().unique()
    )
    vsc_mask = status.str.contains("6", regex=False) | status.str.contains("7", regex=False)
    vsc_laps = sorted(int(x) for x in laps_df.loc[vsc_mask, "LapNumber"].dropna().unique())
    return sc_laps, vsc_laps, red_laps


def _estimate_green_pit_loss(laps_df: pd.DataFrame, default_pit_loss_s: float) -> Tuple[float, bool]:
    """Estimate green-flag pit-lane loss (in+out lap delta vs clean median pace).

    Returns (estimate_seconds, used_observed_data).
    """
    if laps_df.empty or "LapTimeSeconds" not in laps_df.columns:
        return default_pit_loss_s, False

    df = laps_df.copy()
    status = df["TrackStatus"].fillna("").astype(str) if "TrackStatus" in df.columns else pd.Series("", index=df.index)
    is_green = ~(
        status.str.contains("4", regex=False)
        | status.str.contains("5", regex=False)
        | status.str.contains("6", regex=False)
        | status.str.contains("7", regex=False)
    )

    is_in = df["IsPitInLap"].fillna(False).astype(bool) if "IsPitInLap" in df.columns else pd.Series(False, index=df.index)
    is_out = df["IsPitOutLap"].fillna(False).astype(bool) if "IsPitOutLap" in df.columns else pd.Series(False, index=df.index)
    valid_time = df["LapTimeSeconds"].notna() & (df["LapTimeSeconds"] > 0)

    clean = df.loc[valid_time & is_green & (~is_in) & (~is_out) & (df["LapNumber"] > 1)]
    if len(clean) < 20:
        return default_pit_loss_s, False

    clean_by_lap = clean.groupby("LapNumber")["LapTimeSeconds"].median().to_dict()
    global_median = float(clean["LapTimeSeconds"].median())

    deltas: List[float] = []
    # For each driver, find green-flag pit-in lap immediately followed by green-flag pit-out lap
    for _, drv_df in df.sort_values("LapNumber").groupby("Driver"):
        drv_df = drv_df.reset_index(drop=True)
        for i in range(len(drv_df) - 1):
            r_in = drv_df.iloc[i]
            r_out = drv_df.iloc[i + 1]
            if (
                bool(r_in.get("IsPitInLap", False))
                and bool(r_out.get("IsPitOutLap", False))
                and int(r_out["LapNumber"]) == int(r_in["LapNumber"]) + 1
                and pd.notna(r_in["LapTimeSeconds"])
                and pd.notna(r_out["LapTimeSeconds"])
            ):
                s_in = str(r_in.get("TrackStatus", ""))
                s_out = str(r_out.get("TrackStatus", ""))
                if any(flag in (s_in + s_out) for flag in ("4", "5", "6", "7")):
                    continue
                ref_in = clean_by_lap.get(int(r_in["LapNumber"]), global_median)
                ref_out = clean_by_lap.get(int(r_out["LapNumber"]), global_median)
                loss = float(r_in["LapTimeSeconds"] + r_out["LapTimeSeconds"] - (ref_in + ref_out))
                if 14.0 <= loss <= 40.0:
                    deltas.append(loss)

    if len(deltas) >= 3:
        return round(float(np.median(deltas)), 2), True
    return default_pit_loss_s, False


def _summarize_weather(weather_df: pd.DataFrame) -> Tuple[Dict[str, Any], bool]:
    """Summarize session weather dataframe into clean KPIs."""
    if weather_df is None or weather_df.empty:
        return {
            "track_temp_c": None,
            "track_temp_min_c": None,
            "track_temp_max_c": None,
            "air_temp_c": None,
            "humidity_pct": None,
            "wind_speed_ms": None,
            "rainfall_detected": False,
        }, False

    def _mean(col: str) -> Optional[float]:
        if col in weather_df.columns and weather_df[col].notna().any():
            return round(float(weather_df[col].dropna().mean()), 1)
        return None

    rain = False
    if "Rainfall" in weather_df.columns:
        rain = bool(weather_df["Rainfall"].fillna(False).astype(bool).any())

    summary = {
        "track_temp_c": _mean("TrackTemp"),
        "track_temp_min_c": round(float(weather_df["TrackTemp"].min()), 1)
        if "TrackTemp" in weather_df.columns and weather_df["TrackTemp"].notna().any()
        else None,
        "track_temp_max_c": round(float(weather_df["TrackTemp"].max()), 1)
        if "TrackTemp" in weather_df.columns and weather_df["TrackTemp"].notna().any()
        else None,
        "air_temp_c": _mean("AirTemp"),
        "humidity_pct": _mean("Humidity"),
        "wind_speed_ms": _mean("WindSpeed"),
        "rainfall_detected": rain,
    }
    return summary, rain


def get_season_events(season: int, use_cache: bool = True) -> Tuple[List[Dict[str, Any]], bool]:
    """Return Grand Prix schedule for a season via FastF1 (cached JSON) with offline fallback.

    Returns (events_list, is_live_or_cached_fastf1).
    """
    OPENF1_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = OPENF1_CACHE_DIR / f"schedule_{season}.json"

    if use_cache and cache_file.exists():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(payload, list) and payload:
                return payload, True
        except Exception as exc:
            logger.warning("Failed reading cached schedule %s: %s", cache_file, exc)

    try:
        import fastf1

        configure_fastf1_cache()
        schedule = fastf1.get_event_schedule(int(season), include_testing=False)
        events: List[Dict[str, Any]] = []
        for _, row in schedule.iterrows():
            event_name = str(row.get("EventName", "")).strip()
            if not event_name:
                continue
            events.append(
                {
                    "round": int(row.get("RoundNumber", 0)) if pd.notna(row.get("RoundNumber")) else 0,
                    "event_name": event_name,
                    "country": str(row.get("Country", "")),
                    "location": str(row.get("Location", "")),
                    "event_date": str(row.get("EventDate", ""))[:10],
                }
            )
        if events:
            cache_file.write_text(json.dumps(events, indent=2), encoding="utf-8")
            return events, True
    except Exception as exc:
        logger.warning("FastF1 schedule lookup failed for %s: %s", season, exc)

    # Graceful offline fallback list (names only; does not fabricate lap data)
    fallback = [
        {"round": idx + 1, "event_name": name, "country": "", "location": "", "event_date": ""}
        for idx, name in enumerate(DEFAULT_CIRCUIT_LIST)
    ]
    return fallback, False


def _extract_drivers_list(session: Any, laps_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Build clean driver roster ordered by final classification position."""
    drivers: List[Dict[str, Any]] = []
    results = getattr(session, "results", None)

    if results is not None and isinstance(results, pd.DataFrame) and not results.empty:
        sorted_res = results.copy()
        if "Position" in sorted_res.columns:
            sorted_res["_pos"] = pd.to_numeric(sorted_res["Position"], errors="coerce").fillna(999)
            sorted_res = sorted_res.sort_values("_pos")
        for _, row in sorted_res.iterrows():
            code = str(row.get("Abbreviation", "")).strip()
            if not code:
                continue
            pos = row.get("Position")
            drivers.append(
                {
                    "code": code,
                    "name": str(row.get("FullName", code)).strip(),
                    "team": str(row.get("TeamName", "Unknown")).strip(),
                    "number": str(row.get("DriverNumber", "")).strip(),
                    "final_position": int(pos) if pd.notna(pos) else None,
                    "status": str(row.get("Status", "")).strip(),
                }
            )
        if drivers:
            return drivers

    if not laps_df.empty and "Driver" in laps_df.columns:
        last_laps = laps_df.sort_values("LapNumber").groupby("Driver").tail(1)
        if "Position" in last_laps.columns:
            last_laps = last_laps.sort_values("Position", na_position="last")
        for _, row in last_laps.iterrows():
            code = str(row.get("Driver", "")).strip()
            pos = row.get("Position")
            drivers.append(
                {
                    "code": code,
                    "name": code,
                    "team": str(row.get("Team", "Unknown")).strip(),
                    "number": str(row.get("DriverNumber", "")).strip(),
                    "final_position": int(pos) if pd.notna(pos) else None,
                    "status": "",
                }
            )
    return drivers


def load_fastf1_race_session(
    season: int,
    event_name: str,
    session_type: str = "R",
    cache_dir: Path | str = FASTF1_CACHE_DIR,
) -> RaceSessionData:
    """Load historical Formula 1 session data using FastF1 with persistent local cache."""
    import fastf1

    cache_path = configure_fastf1_cache(cache_dir)
    cache_existed_before = any(cache_path.rglob("*"))

    warnings_list: List[str] = []
    session = fastf1.get_session(int(season), event_name, session_type)
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    raw_laps = session.laps.copy() if session.laps is not None else pd.DataFrame()
    if raw_laps.empty:
        raise ValueError(f"No lap timing records returned by FastF1 for {season} {event_name} ({session_type}).")

    laps_df = pd.DataFrame(
        {
            "Driver": raw_laps["Driver"].astype(str) if "Driver" in raw_laps.columns else "",
            "DriverNumber": raw_laps["DriverNumber"].astype(str) if "DriverNumber" in raw_laps.columns else "",
            "Team": raw_laps["Team"].astype(str) if "Team" in raw_laps.columns else "Unknown",
            "LapNumber": pd.to_numeric(raw_laps["LapNumber"], errors="coerce").astype("Int64"),
            "LapTimeSeconds": _safe_timedelta_to_seconds(raw_laps["LapTime"]) if "LapTime" in raw_laps.columns else np.nan,
            "Compound": raw_laps["Compound"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
            if "Compound" in raw_laps.columns
            else "UNKNOWN",
            "TyreLife": pd.to_numeric(raw_laps["TyreLife"], errors="coerce") if "TyreLife" in raw_laps.columns else np.nan,
            "Stint": pd.to_numeric(raw_laps["Stint"], errors="coerce") if "Stint" in raw_laps.columns else np.nan,
            "Position": pd.to_numeric(raw_laps["Position"], errors="coerce") if "Position" in raw_laps.columns else np.nan,
            "PitInTime": _safe_timedelta_to_seconds(raw_laps["PitInTime"]) if "PitInTime" in raw_laps.columns else np.nan,
            "PitOutTime": _safe_timedelta_to_seconds(raw_laps["PitOutTime"]) if "PitOutTime" in raw_laps.columns else np.nan,
            "TrackStatus": raw_laps["TrackStatus"].fillna("").astype(str) if "TrackStatus" in raw_laps.columns else "",
            "IsAccurate": raw_laps["IsAccurate"].fillna(False).astype(bool) if "IsAccurate" in raw_laps.columns else True,
            "Sector1Seconds": _safe_timedelta_to_seconds(raw_laps["Sector1Time"]) if "Sector1Time" in raw_laps.columns else np.nan,
            "Sector2Seconds": _safe_timedelta_to_seconds(raw_laps["Sector2Time"]) if "Sector2Time" in raw_laps.columns else np.nan,
            "Sector3Seconds": _safe_timedelta_to_seconds(raw_laps["Sector3Time"]) if "Sector3Time" in raw_laps.columns else np.nan,
        }
    )
    laps_df["IsPitInLap"] = laps_df["PitInTime"].notna()
    laps_df["IsPitOutLap"] = laps_df["PitOutTime"].notna()

    # Determine official race lap count
    total_laps_attr = getattr(session, "total_laps", None)
    if total_laps_attr and int(total_laps_attr) > 0:
        total_laps = int(total_laps_attr)
    else:
        total_laps = int(laps_df["LapNumber"].dropna().max())

    # Event metadata
    event_obj = getattr(session, "event", {})
    resolved_event_name = str(event_obj.get("EventName", event_name)) if hasattr(event_obj, "get") else event_name
    circuit_name = str(event_obj.get("Location", resolved_event_name)) if hasattr(event_obj, "get") else resolved_event_name
    raw_date = event_obj.get("EventDate", "") if hasattr(event_obj, "get") else ""
    race_date = str(raw_date)[:10] if raw_date else ""

    # Track statuses
    sc_laps, vsc_laps, red_laps = _extract_track_status_laps(laps_df)

    # Weather
    weather_raw = session.weather_data.copy() if hasattr(session, "weather_data") and session.weather_data is not None else pd.DataFrame()
    weather_summary, rain_detected = _summarize_weather(weather_raw)

    # Wet detection from actual tire compounds used (avoid pre-race rain false positives)
    wet_compounds_used = bool(laps_df["Compound"].isin(["INTERMEDIATE", "WET"]).any())
    if rain_detected and not wet_compounds_used:
        warnings_list.append(
            "Weather log recorded rainfall, but no driver used Intermediate/Wet tires; treated as dry race."
        )
    is_wet_race = wet_compounds_used

    # Pit loss estimate (net racing-time lost vs staying out)
    circuit_profile = get_circuit_profile(resolved_event_name)
    pit_loss_est, used_obs_pit = _estimate_green_pit_loss(laps_df, circuit_profile.pit_loss_green_s)
    if not used_obs_pit:
        warnings_list.append(
            f"Insufficient clean green-flag pit stops to estimate net pit loss; using circuit default ({pit_loss_est:.1f}s)."
        )

    pit_metrics: Dict[str, Optional[float]] = {
        "net_pit_loss_green_s": pit_loss_est,
        "net_pit_loss_observed": 1.0 if used_obs_pit else 0.0,
        "median_lane_transit_s": None,
        "median_stationary_stop_s": None,
    }

    drivers = _extract_drivers_list(session, laps_df)

    missing_lt = int(laps_df["LapTimeSeconds"].isna().sum())
    if missing_lt > 0:
        warnings_list.append(f"{missing_lt} lap record(s) are missing lap times and will be excluded from modeling.")

    source = "fastf1_cached" if cache_existed_before else "fastf1_live"

    return RaceSessionData(
        source=source,
        season=int(season),
        event_name=resolved_event_name,
        circuit_name=circuit_name,
        session_type=session_type,
        total_laps=total_laps,
        laps_df=laps_df,
        weather_summary=weather_summary,
        weather_df=weather_raw,
        drivers=drivers,
        safety_car_laps=sc_laps,
        vsc_laps=vsc_laps,
        red_flag_laps=red_laps,
        pit_loss_estimate_s=pit_loss_est,
        pit_metrics=pit_metrics,
        race_date=race_date,
        is_wet_race=is_wet_race,
        warnings=warnings_list,
    )


def match_openf1_session_from_list(sessions: List[Dict[str, Any]], event_name: str) -> Optional[Dict[str, Any]]:
    """Select the exact OpenF1 session matching `event_name`, distinguishing multi-race countries.

    Prioritizes circuit/location-specific keywords (e.g. Imola vs Monza, Miami vs Austin vs Las Vegas)
    before falling back to country name matching.
    """
    if not sessions:
        return None

    profile = get_circuit_profile(event_name)
    keywords = tuple(k.lower() for k in profile.openf1_keywords)
    target_tokens = [
        t for t in event_name.lower().replace("grand prix", "").strip().split() if len(t) >= 3
    ]

    # Pass 1: unique circuit/location keywords against circuit_short_name, location, meeting_name
    for s in sessions:
        loc_haystack = " ".join(
            [
                str(s.get("circuit_short_name", "")),
                str(s.get("location", "")),
                str(s.get("meeting_name", "")),
            ]
        ).lower()
        if keywords and any(k in loc_haystack for k in keywords):
            return s

    # Pass 2: event name tokens against location/circuit/meeting
    for s in sessions:
        loc_haystack = " ".join(
            [
                str(s.get("circuit_short_name", "")),
                str(s.get("location", "")),
                str(s.get("meeting_name", "")),
            ]
        ).lower()
        if target_tokens and all(tok in loc_haystack for tok in target_tokens):
            return s

    # Pass 3: country fallback ONLY if a single session in that country exists
    country_target = profile.country.lower()
    if country_target != "unknown":
        country_matches = [
            s for s in sessions if country_target in str(s.get("country_name", "")).lower()
        ]
        if len(country_matches) == 1:
            return country_matches[0]
    return None


def _match_openf1_session(year: int, event_name: str, session_type: str = "R", timeout_s: float = 10.0) -> Optional[Dict[str, Any]]:
    """Query OpenF1 sessions for a year/type and match the requested Grand Prix unambiguously."""
    sess_name = "Race" if session_type == "R" else "Sprint"
    resp = requests.get(
        f"{OPENF1_BASE_URL}/sessions",
        params={"year": int(year), "session_name": sess_name},
        timeout=timeout_s,
    )
    resp.raise_for_status()
    return match_openf1_session_from_list(resp.json(), event_name)


def parse_openf1_neutralizations(
    rc_records: List[Dict[str, Any]],
    total_laps: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Chronological state machine mapping OpenF1 race_control events to SC, VSC, and Red Flag laps.

    Correctly marks all active laps from DEPLOYED until IN THIS LAP / ENDING / TRACK CLEAR,
    ignoring pre-race system tests and single-sector yellow flags.
    """
    if not rc_records or total_laps < 1:
        return [], [], []

    def _sort_key(r: Dict[str, Any]) -> Tuple[str, int]:
        return (str(r.get("date") or ""), int(r.get("lap_number") or 0))

    sc_laps: set[int] = set()
    vsc_laps: set[int] = set()
    red_laps: set[int] = set()

    sc_active_from: Optional[int] = None
    vsc_active_from: Optional[int] = None
    red_active_from: Optional[int] = None

    for r in sorted(rc_records, key=_sort_key):
        msg = str(r.get("message") or "").upper()
        flag = str(r.get("flag") or "").upper()
        scope = str(r.get("scope") or "").upper()
        lap_raw = r.get("lap_number")
        if lap_raw is None or (isinstance(lap_raw, float) and np.isnan(lap_raw)):
            continue
        lap_no = int(lap_raw)
        if lap_no < 1 or "TEST" in msg:
            continue

        # Ignore pre-race grid/pit-exit green lights on lap 1
        if "PIT EXIT OPEN" in msg:
            continue

        if "SAFETY CAR DEPLOYED" in msg and "VIRTUAL" not in msg:
            if sc_active_from is None:
                sc_active_from = lap_no
        elif "SAFETY CAR IN THIS LAP" in msg:
            start = sc_active_from if sc_active_from is not None else lap_no
            sc_laps.update(range(start, lap_no + 1))
            sc_active_from = None
        elif "VIRTUAL SAFETY CAR DEPLOYED" in msg:
            if vsc_active_from is None:
                vsc_active_from = lap_no
        elif "VIRTUAL SAFETY CAR ENDING" in msg:
            start = vsc_active_from if vsc_active_from is not None else lap_no
            vsc_laps.update(range(start, lap_no + 1))
            vsc_active_from = None
        elif flag == "RED" and ("TRACK" in scope or "RED FLAG" in msg):
            if red_active_from is None:
                red_active_from = lap_no
        elif "TRACK CLEAR" in msg or ("GREEN" in flag and "TRACK" in scope and "PIT EXIT" not in msg):
            if sc_active_from is not None:
                sc_laps.update(range(sc_active_from, lap_no + 1))
                sc_active_from = None
            if vsc_active_from is not None:
                vsc_laps.update(range(vsc_active_from, lap_no + 1))
                vsc_active_from = None
            if red_active_from is not None:
                red_laps.update(range(red_active_from, lap_no + 1))
                red_active_from = None

    # Close any window still open at race end
    if sc_active_from is not None:
        sc_laps.update(range(sc_active_from, total_laps + 1))
    if vsc_active_from is not None:
        vsc_laps.update(range(vsc_active_from, total_laps + 1))
    if red_active_from is not None:
        red_laps.update(range(red_active_from, total_laps + 1))

    return (
        sorted(l for l in sc_laps if 1 <= l <= total_laps),
        sorted(l for l in vsc_laps if 1 <= l <= total_laps),
        sorted(l for l in red_laps if 1 <= l <= total_laps),
    )


def load_openf1_race_session(
    season: int,
    event_name: str,
    session_type: str = "R",
    timeout_s: float = 12.0,
) -> RaceSessionData:
    """Load real historical Formula 1 race data directly from OpenF1 with local JSON caching.

    Works with zero authentication for 2023+ Formula 1 seasons.
    """
    OPENF1_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch.lower() if ch.isalnum() else "_" for ch in event_name).strip("_")
    cache_file = OPENF1_CACHE_DIR / f"session_{season}_{safe_name}_{session_type}.json"

    from_cache = False
    if cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        from_cache = True
    else:
        meta = _match_openf1_session(season, event_name, session_type, timeout_s=timeout_s)
        if meta is None:
            raise ValueError(f"No OpenF1 session found for {season} {event_name} ({session_type}).")
        skey = meta["session_key"]
        drivers_raw = requests.get(f"{OPENF1_BASE_URL}/drivers", params={"session_key": skey}, timeout=timeout_s).json()
        laps_raw = requests.get(f"{OPENF1_BASE_URL}/laps", params={"session_key": skey}, timeout=timeout_s).json()
        stints_raw = requests.get(f"{OPENF1_BASE_URL}/stints", params={"session_key": skey}, timeout=timeout_s).json()
        pits_raw = requests.get(f"{OPENF1_BASE_URL}/pit", params={"session_key": skey}, timeout=timeout_s).json()
        weather_raw = requests.get(f"{OPENF1_BASE_URL}/weather", params={"session_key": skey}, timeout=timeout_s).json()
        rc_raw = requests.get(f"{OPENF1_BASE_URL}/race_control", params={"session_key": skey}, timeout=timeout_s).json()
        payload = {
            "meta": meta,
            "drivers": drivers_raw,
            "laps": laps_raw,
            "stints": stints_raw,
            "pit": pits_raw,
            "weather": weather_raw,
            "race_control": rc_raw,
        }
        cache_file.write_text(json.dumps(payload), encoding="utf-8")

    meta = payload["meta"]
    drivers_map = {str(d["driver_number"]): d for d in payload.get("drivers", [])}
    laps_raw = payload.get("laps", [])
    if not laps_raw:
        raise ValueError(f"OpenF1 returned zero lap records for {season} {event_name}.")

    laps_df = pd.DataFrame(laps_raw)
    stints_df = pd.DataFrame(payload.get("stints", []))
    pits_df = pd.DataFrame(payload.get("pit", []))
    weather_raw_df = pd.DataFrame(payload.get("weather", []))
    rc_df = pd.DataFrame(payload.get("race_control", []))

    # Build lookup for driver metadata
    laps_df["DriverNumber"] = laps_df["driver_number"].astype(str)
    laps_df["Driver"] = laps_df["DriverNumber"].map(lambda n: drivers_map.get(n, {}).get("name_acronym", n))
    laps_df["Team"] = laps_df["DriverNumber"].map(lambda n: drivers_map.get(n, {}).get("team_name", "Unknown"))
    laps_df["LapNumber"] = pd.to_numeric(laps_df["lap_number"], errors="coerce").astype("Int64")
    laps_df["LapTimeSeconds"] = pd.to_numeric(laps_df["lap_duration"], errors="coerce")
    laps_df["Sector1Seconds"] = pd.to_numeric(laps_df.get("duration_sector_1"), errors="coerce")
    laps_df["Sector2Seconds"] = pd.to_numeric(laps_df.get("duration_sector_2"), errors="coerce")
    laps_df["Sector3Seconds"] = pd.to_numeric(laps_df.get("duration_sector_3"), errors="coerce")
    laps_df["IsPitOutLap"] = laps_df.get("is_pit_out_lap", False).fillna(False).astype(bool)

    # Map pit-in laps from /pit endpoint; keep raw PitInTime/PitOutTime NaN when exact timestamps are unavailable
    pit_pairs = set()
    lane_durations: List[float] = []
    stop_durations: List[float] = []
    if not pits_df.empty and {"driver_number", "lap_number"}.issubset(pits_df.columns):
        for _, prow in pits_df.iterrows():
            pit_pairs.add((str(int(prow["driver_number"])), int(prow["lap_number"])))
            ld = prow.get("lane_duration")
            if ld is None or (isinstance(ld, float) and np.isnan(ld)):
                ld = prow.get("pit_duration")
            if ld is not None and np.isfinite(float(ld)) and 12.0 <= float(ld) <= 60.0:
                lane_durations.append(float(ld))
            sd = prow.get("stop_duration")
            if sd is not None and np.isfinite(float(sd)) and 1.5 <= float(sd) <= 15.0:
                stop_durations.append(float(sd))
    laps_df["IsPitInLap"] = [
        (dn, int(ln)) in pit_pairs if pd.notna(ln) else False
        for dn, ln in zip(laps_df["DriverNumber"], laps_df["LapNumber"])
    ]
    laps_df["PitInTime"] = np.nan
    laps_df["PitOutTime"] = np.nan

    # Map stints, compounds, and tyre age
    laps_df["Stint"] = np.nan
    laps_df["Compound"] = "UNKNOWN"
    laps_df["TyreLife"] = np.nan
    if not stints_df.empty:
        stint_lookup: Dict[Tuple[str, int], Tuple[int, str, float]] = {}
        for _, srow in stints_df.iterrows():
            dn = str(int(srow["driver_number"]))
            s_num = int(srow.get("stint_number", 1))
            l_start = int(srow.get("lap_start", 1) or 1)
            l_end = int(srow.get("lap_end", l_start) or l_start)
            comp = str(srow.get("compound", "UNKNOWN") or "UNKNOWN").upper()
            age0 = float(srow.get("tyre_age_at_start", 0) or 0)
            for l in range(l_start, l_end + 1):
                stint_lookup[(dn, l)] = (s_num, comp, age0 + (l - l_start) + 1.0)
        stint_vals, comp_vals, age_vals = [], [], []
        for dn, ln in zip(laps_df["DriverNumber"], laps_df["LapNumber"]):
            info = stint_lookup.get((dn, int(ln))) if pd.notna(ln) else None
            if info:
                stint_vals.append(info[0])
                comp_vals.append(info[1])
                age_vals.append(info[2])
            else:
                stint_vals.append(np.nan)
                comp_vals.append("UNKNOWN")
                age_vals.append(np.nan)
        laps_df["Stint"] = stint_vals
        laps_df["Compound"] = comp_vals
        laps_df["TyreLife"] = age_vals

    total_laps = int(laps_df["LapNumber"].dropna().max())
    # Chronological state-machine parser for multi-lap SC / VSC / Red Flag windows
    rc_records = payload.get("race_control", []) if isinstance(payload.get("race_control", []), list) else []
    sc_laps, vsc_laps, red_laps = parse_openf1_neutralizations(rc_records, total_laps)
    sc_laps_set = set(sc_laps)
    vsc_laps_set = set(vsc_laps)
    red_laps_set = set(red_laps)

    track_statuses = []
    for ln in laps_df["LapNumber"]:
        if pd.isna(ln):
            track_statuses.append("1")
        elif int(ln) in red_laps_set:
            track_statuses.append("5")
        elif int(ln) in sc_laps_set:
            track_statuses.append("4")
        elif int(ln) in vsc_laps_set:
            track_statuses.append("6")
        else:
            track_statuses.append("1")
    laps_df["TrackStatus"] = track_statuses
    laps_df["IsAccurate"] = laps_df["LapTimeSeconds"].notna() & (~laps_df["IsPitInLap"]) & (~laps_df["IsPitOutLap"])

    # Compute approximate race classification order by (laps completed desc, cumulative lap time asc)
    clean_cols = [
        "Driver", "DriverNumber", "Team", "LapNumber", "LapTimeSeconds", "Compound",
        "TyreLife", "Stint", "PitInTime", "PitOutTime", "IsPitInLap", "IsPitOutLap",
        "TrackStatus", "IsAccurate", "Sector1Seconds", "Sector2Seconds", "Sector3Seconds",
    ]
    std_df = laps_df[clean_cols].copy()
    std_df["_cum"] = std_df.sort_values("LapNumber").groupby("Driver")["LapTimeSeconds"].cumsum()
    std_df["Position"] = std_df.groupby("LapNumber")["_cum"].rank(method="first")
    std_df = std_df.drop(columns=["_cum"])

    # Weather normalization to match FastF1 column names
    weather_std = pd.DataFrame()
    if not weather_raw_df.empty:
        weather_std = pd.DataFrame(
            {
                "TrackTemp": pd.to_numeric(weather_raw_df.get("track_temperature"), errors="coerce"),
                "AirTemp": pd.to_numeric(weather_raw_df.get("air_temperature"), errors="coerce"),
                "Humidity": pd.to_numeric(weather_raw_df.get("humidity"), errors="coerce"),
                "WindSpeed": pd.to_numeric(weather_raw_df.get("wind_speed"), errors="coerce"),
                "Rainfall": pd.to_numeric(weather_raw_df.get("rainfall"), errors="coerce").fillna(0) > 0,
            }
        )
    weather_summary, rain_detected = _summarize_weather(weather_std)

    # Drivers roster sorted by completed laps desc, total time asc
    drv_stats = []
    for dn, dinfo in drivers_map.items():
        sub = std_df.loc[std_df["DriverNumber"] == dn]
        max_l = int(sub["LapNumber"].max()) if not sub.empty and sub["LapNumber"].notna().any() else 0
        tot_t = float(sub["LapTimeSeconds"].sum()) if not sub.empty else float("inf")
        drv_stats.append((max_l, tot_t, dn, dinfo))
    drv_stats.sort(key=lambda x: (-x[0], x[1]))
    drivers = [
        {
            "code": str(dinfo.get("name_acronym", dn)),
            "name": str(dinfo.get("full_name", dn)),
            "team": str(dinfo.get("team_name", "Unknown")),
            "number": str(dn),
            "final_position": idx + 1,
            "status": "Finished" if max_l >= total_laps else f"{max_l} Laps",
        }
        for idx, (max_l, _, dn, dinfo) in enumerate(drv_stats)
    ]

    profile = get_circuit_profile(event_name)
    pit_loss_est, used_obs_pit = _estimate_green_pit_loss(std_df, profile.pit_loss_green_s)
    warnings_list: List[str] = []
    if not used_obs_pit:
        warnings_list.append(
            f"Insufficient clean green-flag pit stops to estimate pit loss; using circuit default ({pit_loss_est:.1f}s)."
        )
    missing_lt = int(std_df["LapTimeSeconds"].isna().sum())
    if missing_lt > 0:
        warnings_list.append(f"{missing_lt} lap record(s) are missing lap times and are excluded from modeling.")
    if from_cache:
        warnings_list.append("Loaded from local OpenF1 JSON cache (data/cache/openf1/).")

    pit_metrics: Dict[str, Optional[float]] = {
        "net_pit_loss_green_s": pit_loss_est,
        "net_pit_loss_observed": 1.0 if used_obs_pit else 0.0,
        "median_lane_transit_s": round(float(np.median(lane_durations)), 2) if lane_durations else None,
        "median_stationary_stop_s": round(float(np.median(stop_durations)), 2) if stop_durations else None,
    }
    race_date = str(meta.get("date_start", ""))[:10]

    # Only classify race as wet when Inter/Wet compounds were actually used; pre-race weather samples can contain earlier showers
    wet_compounds_used = bool(std_df["Compound"].isin(["INTERMEDIATE", "WET"]).any())
    if rain_detected and not wet_compounds_used:
        warnings_list.append(
            "Weather log recorded rainfall (likely pre-race or brief), but no driver used Intermediate/Wet tires; treated as dry race."
        )
    is_wet = wet_compounds_used
    return RaceSessionData(
        source="openf1",
        season=int(season),
        event_name=str(event_name),
        circuit_name=str(meta.get("circuit_short_name") or meta.get("location") or profile.country),
        session_type=session_type,
        total_laps=total_laps,
        laps_df=std_df,
        weather_summary=weather_summary,
        weather_df=weather_std,
        drivers=drivers,
        safety_car_laps=sc_laps,
        vsc_laps=vsc_laps,
        red_flag_laps=red_laps,
        pit_loss_estimate_s=pit_loss_est,
        pit_metrics=pit_metrics,
        race_date=race_date,
        is_wet_race=is_wet,
        warnings=warnings_list,
    )


def load_historical_session(
    season: int,
    event_name: str,
    session_type: str = "R",
) -> RaceSessionData:
    """Try FastF1 first; seamlessly fall back to OpenF1 public historical API when FastF1 requires credentials."""
    try:
        return load_fastf1_race_session(season, event_name, session_type)
    except Exception as fastf1_exc:
        logger.info("FastF1 unavailable (%s); falling back to OpenF1 API.", fastf1_exc)
        session = load_openf1_race_session(season, event_name, session_type)
        session.warnings.insert(
            0,
            "FastF1 live timing required F1 account auth; seamlessly loaded verified historical data from OpenF1 API.",
        )
        return session


def generate_synthetic_demo_session(
    event_name: str = "Bahrain Grand Prix",
    seed: int = 2024,
) -> RaceSessionData:
    """Generate a clearly labeled SYNTHETIC demonstration dataset for offline exploration.

    Uses physically motivated parameters — NEVER represented as actual historical F1 telemetry.
    """
    rng = np.random.default_rng(seed)
    profile = get_circuit_profile(event_name)
    total_laps = profile.total_laps
    sc_laps = [28, 29, 30] if total_laps >= 50 else []
    vsc_laps: List[int] = []

    roster = [
        ("DRV1", "Demo Driver A", "Demo Racing Red", "1", 0.00, [("SOFT", 16), ("HARD", 20), ("SOFT", total_laps - 36)]),
        ("DRV2", "Demo Driver B", "Demo Silver", "2", 0.25, [("SOFT", 14), ("MEDIUM", 22), ("HARD", total_laps - 36)]),
        ("DRV3", "Demo Driver C", "Demo Papaya", "3", 0.42, [("MEDIUM", 24), ("HARD", total_laps - 24)]),
        ("DRV4", "Demo Driver D", "Demo Blue", "4", 0.58, [("SOFT", 17), ("HARD", 22), ("MEDIUM", total_laps - 39)]),
        ("DRV5", "Demo Driver E", "Demo Green", "5", 0.75, [("MEDIUM", 20), ("HARD", 20), ("SOFT", total_laps - 40)]),
        ("DRV6", "Demo Driver F", "Demo Red", "6", 0.90, [("SOFT", 15), ("MEDIUM", 20), ("MEDIUM", total_laps - 35)]),
    ]

    rows: List[Dict[str, Any]] = []
    final_times: List[Tuple[str, float]] = []

    for code, name, team, number, pace_offset, stint_specs in roster:
        lap = 1
        cum_time = 0.0
        for stint_idx, (compound, length) in enumerate(stint_specs, start=1):
            params = DEFAULT_COMPOUND_PARAMS[compound]
            for age in range(1, length + 1):
                if lap > total_laps:
                    break
                is_pit_out = stint_idx > 1 and age == 1
                is_pit_in = stint_idx < len(stint_specs) and age == length
                track_status = "4" if lap in sc_laps else "1"

                fuel_penalty = profile.fuel_effect_s_per_lap * (total_laps - lap)
                deg = params.linear_deg_s_per_lap * (age - 1) + params.quad_deg_s_per_lap2 * ((age - 1) ** 2)
                if age > params.cliff_lap:
                    deg += params.cliff_penalty_s * ((age - params.cliff_lap) ** 1.5)
                deg *= profile.deg_severity

                lt = (
                    profile.base_lap_time_s
                    + pace_offset
                    + params.pace_offset_s
                    + deg
                    + fuel_penalty
                    + float(rng.normal(0.0, 0.18))
                )
                if lap == 1:
                    lt += 4.5
                if track_status == "4":
                    lt += 28.0
                pit_in_t = cum_time + lt if is_pit_in else np.nan
                pit_out_t = cum_time + 18.0 if is_pit_out else np.nan
                if is_pit_in:
                    lt += profile.pit_loss_green_s * 0.45
                if is_pit_out:
                    lt += profile.pit_loss_green_s * 0.55

                cum_time += lt
                rows.append(
                    {
                        "Driver": code,
                        "DriverNumber": number,
                        "Team": team,
                        "LapNumber": lap,
                        "LapTimeSeconds": round(float(lt), 3),
                        "Compound": compound,
                        "TyreLife": float(age),
                        "Stint": float(stint_idx),
                        "Position": np.nan,
                        "PitInTime": pit_in_t,
                        "PitOutTime": pit_out_t,
                        "IsPitInLap": is_pit_in,
                        "IsPitOutLap": is_pit_out,
                        "TrackStatus": track_status,
                        "IsAccurate": not (is_pit_in or is_pit_out or track_status == "4" or lap == 1),
                        "Sector1Seconds": round(float(lt * 0.30), 3),
                        "Sector2Seconds": round(float(lt * 0.42), 3),
                        "Sector3Seconds": round(float(lt * 0.28), 3),
                        "_cum_time": cum_time,
                    }
                )
                lap += 1
        final_times.append((code, cum_time))

    laps_df = pd.DataFrame(rows)
    # Assign lap-by-lap positions based on cumulative time
    laps_df["Position"] = laps_df.groupby("LapNumber")["_cum_time"].rank(method="first").astype(int)
    laps_df = laps_df.drop(columns=["_cum_time"])

    final_times.sort(key=lambda x: x[1])
    pos_map = {code: idx + 1 for idx, (code, _) in enumerate(final_times)}
    drivers = [
        {
            "code": code,
            "name": name,
            "team": team,
            "number": number,
            "final_position": pos_map[code],
            "status": "Finished",
        }
        for code, name, team, number, _, _ in roster
    ]
    drivers.sort(key=lambda d: d["final_position"])

    weather_df = pd.DataFrame(
        {
            "Time": pd.to_timedelta(np.linspace(0, 5400, 30), unit="s"),
            "TrackTemp": profile.reference_track_temp_c + np.linspace(1.5, -2.0, 30),
            "AirTemp": profile.reference_track_temp_c - 9.0 + np.linspace(0.5, -1.0, 30),
            "Humidity": np.full(30, 48.0),
            "WindSpeed": np.full(30, 2.4),
            "Rainfall": np.full(30, False),
        }
    )

    return RaceSessionData(
        source="synthetic_demo",
        season=2024,
        event_name=profile.name,
        circuit_name=profile.country,
        session_type="R",
        total_laps=total_laps,
        laps_df=laps_df,
        weather_summary={
            "track_temp_c": profile.reference_track_temp_c,
            "track_temp_min_c": profile.reference_track_temp_c - 2.0,
            "track_temp_max_c": profile.reference_track_temp_c + 1.5,
            "air_temp_c": profile.reference_track_temp_c - 9.0,
            "humidity_pct": 48.0,
            "wind_speed_ms": 2.4,
            "rainfall_detected": False,
        },
        weather_df=weather_df,
        drivers=drivers,
        safety_car_laps=sc_laps,
        vsc_laps=vsc_laps,
        red_flag_laps=[],
        pit_loss_estimate_s=profile.pit_loss_green_s,
        is_wet_race=False,
        warnings=[
            "SYNTHETIC DEMO MODE ACTIVE: These laps are mathematically generated for offline exploration "
            "and testing — they are NOT historical Formula 1 race results."
        ],
    )
