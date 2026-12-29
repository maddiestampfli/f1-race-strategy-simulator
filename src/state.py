"""Shared Streamlit session-state helpers for PitWall."""

from __future__ import annotations

from typing import Dict

import streamlit as st

from src.config import DEFAULT_COMPOUND_PARAMS, DRY_COMPOUNDS, OPENF1_CACHE_DIR, CompoundParams, get_circuit_profile
from src.data_loader import RaceSessionData, generate_synthetic_demo_session, load_openf1_race_session
from src.race_simulator import SimulationConfig, StrategyPlan
from src.strategy_optimizer import OptimizationConfig, OptimizationResult, optimize_strategies


def init_session_state() -> None:
    """Initialize required Streamlit session state keys once."""
    if "session_data" not in st.session_state:
        cached_bahrain = OPENF1_CACHE_DIR / "session_2024_bahrain_grand_prix_R.json"
        loaded = None
        if cached_bahrain.exists():
            try:
                loaded = load_openf1_race_session(2024, "Bahrain Grand Prix", "R")
            except Exception:
                loaded = None
        st.session_state.session_data = loaded if loaded is not None else generate_synthetic_demo_session("Bahrain Grand Prix")
    if "selected_driver" not in st.session_state:
        drivers = st.session_state.session_data.drivers
        st.session_state.selected_driver = drivers[0]["code"] if drivers else "DRV1"
    if "compound_params" not in st.session_state:
        st.session_state.compound_params = dict(DEFAULT_COMPOUND_PARAMS)
    if "params_source" not in st.session_state:
        st.session_state.params_source = "Default physical estimates"
    if "observed_compounds" not in st.session_state:
        st.session_state.observed_compounds = list(DRY_COMPOUNDS)
    if "saved_strategies" not in st.session_state:
        st.session_state.saved_strategies = {}


@st.cache_data(show_spinner=False, max_entries=32)
def cached_optimize_strategies(sim_cfg: SimulationConfig, opt_cfg: OptimizationConfig) -> OptimizationResult:
    """Memoize exact DP optimization across UI reruns for identical assumptions."""
    return optimize_strategies(sim_cfg, opt_cfg)


def get_session_data() -> RaceSessionData:
    init_session_state()
    return st.session_state.session_data


def get_compound_params() -> Dict[str, CompoundParams]:
    init_session_state()
    return st.session_state.compound_params


def build_base_sim_config(session_data: RaceSessionData) -> SimulationConfig:
    """Construct a sensible baseline SimulationConfig from the loaded session."""
    profile = get_circuit_profile(session_data.event_name, total_laps_override=session_data.total_laps)
    track_temp = session_data.weather_summary.get("track_temp_c")
    if track_temp is None:
        track_temp = profile.reference_track_temp_c

    # Estimate baseline pace cleanly from session if available
    base_pace = profile.base_lap_time_s
    if not session_data.laps_df.empty and "LapTimeSeconds" in session_data.laps_df.columns:
        valid = session_data.laps_df.loc[
            (session_data.laps_df["LapNumber"] > 2)
            & (~session_data.laps_df["IsPitInLap"].fillna(False))
            & (~session_data.laps_df["IsPitOutLap"].fillna(False))
            & session_data.laps_df["LapTimeSeconds"].notna(),
            "LapTimeSeconds",
        ]
        if len(valid) >= 20:
            # Approximate zero-fuel pace by subtracting half-race fuel load from 35th-percentile clean lap
            half_fuel = profile.fuel_effect_s_per_lap * (session_data.total_laps / 2.0)
            base_pace = round(float(valid.quantile(0.35) - half_fuel), 2)

    # Do NOT inject future SC/VSC by default in pre-race optimizer config
    return SimulationConfig(
        total_laps=session_data.total_laps,
        base_lap_time_s=base_pace,
        pit_loss_green_s=float(session_data.pit_loss_estimate_s or profile.pit_loss_green_s),
        pit_loss_vsc_s=profile.pit_loss_vsc_s,
        pit_loss_sc_s=profile.pit_loss_sc_s,
        fuel_effect_s_per_lap=profile.fuel_effect_s_per_lap,
        track_temp_c=float(track_temp),
        reference_track_temp_c=profile.reference_track_temp_c,
        deg_scale=1.0 if st.session_state.params_source.startswith("Fitted") else profile.deg_severity,
        compound_params=dict(get_compound_params()),
        safety_car_events=(),
        is_wet_declared=session_data.is_wet_race,
    )


def render_source_banner(session_data: RaceSessionData) -> None:
    """Display an unmistakable badge distinguishing historical vs. synthetic demo data."""
    if session_data.is_historical:
        st.markdown(
            f"""
            <div class="source-banner source-historical">
                <span class="badge-dot badge-green"></span>
                <strong>{session_data.source_label}</strong> &nbsp;|&nbsp;
                {session_data.season} {session_data.event_name} ({session_data.session_type}) &nbsp;|&nbsp;
                {session_data.total_laps} Laps
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="source-banner source-demo">
                <span class="badge-dot badge-amber"></span>
                <strong>{session_data.source_label}</strong> &nbsp;|&nbsp;
                Simulated fixture based on {session_data.event_name} ({session_data.total_laps} Laps).
                Use the sidebar to load real historical races via FastF1.
            </div>
            """,
            unsafe_allow_html=True,
        )


def register_saved_strategy(label: str, plan: StrategyPlan) -> None:
    init_session_state()
    st.session_state.saved_strategies[label] = plan
