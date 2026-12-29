"""PitWall — Formula 1 Race Strategy Simulator (Streamlit entry point)."""

from __future__ import annotations

import streamlit as st

from src.config import APP_DISCLAIMER, APP_NAME, APP_SUBTITLE, ASSETS_DIR, SUPPORTED_SEASONS
from src.data_loader import (
    generate_synthetic_demo_session,
    get_season_events,
    load_historical_session,
)
from src.state import get_session_data, init_session_state

st.set_page_config(
    page_title=f"{APP_NAME} | {APP_SUBTITLE}",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject motorsport engineering dark CSS theme
css_path = ASSETS_DIR / "styles.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

init_session_state()

# ---------------------------------------------------------------------------
# Shared Pit-Wall Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding-bottom:0.6rem; border-bottom:1px solid #2A3244; margin-bottom:0.8rem;">
            <span style="color:#E10600; font-weight:900; font-size:1.35rem; letter-spacing:0.02em;">PIT</span><span style="color:#F1F3F6; font-weight:800; font-size:1.35rem;">WALL</span>
            <div style="color:#94A0B4; font-size:0.78rem; margin-top:2px;">F1 Race Strategy Simulator</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data_mode = st.radio(
        "Data Source Mode",
        options=["Historical (FastF1 / OpenF1)", "Synthetic Demo (Offline)"],
        index=1 if not get_session_data().is_historical else 0,
        help="Historical mode fetches & caches real Formula 1 timing data via FastF1 (or OpenF1 API fallback when FastF1 requires credentials). Synthetic Demo generates labeled mathematical fixture data offline.",
    )

    season = st.selectbox("Season", options=SUPPORTED_SEASONS, index=1)

    events, schedule_live = get_season_events(season, use_cache=True)
    event_names = [e["event_name"] for e in events]
    default_ev_idx = 0
    for i, name in enumerate(event_names):
        if name == get_session_data().event_name:
            default_ev_idx = i
            break
    selected_event = st.selectbox("Grand Prix", options=event_names, index=default_ev_idx)

    session_type = "R"
    if data_mode == "Historical (FastF1 / OpenF1)":
        session_type = st.selectbox(
            "Session",
            options=["R", "S"],
            format_func=lambda s: "Race (R)" if s == "R" else "Sprint (S)",
            index=0,
        )
        if not schedule_live:
            st.caption("Schedule lookup offline; showing standard circuit list.")

    if st.button("Load Session Data", type="primary", use_container_width=True):
        if data_mode == "Synthetic Demo (Offline)":
            with st.spinner(f"Generating synthetic demo for {selected_event}..."):
                st.session_state.session_data = generate_synthetic_demo_session(selected_event)
                st.session_state.selected_driver = st.session_state.session_data.drivers[0]["code"]
                st.session_state.saved_strategies = {}
                st.rerun()
        else:
            with st.spinner(f"Loading {season} {selected_event} ({session_type}) via FastF1 / OpenF1..."):
                try:
                    loaded = load_historical_session(season, selected_event, session_type)
                    st.session_state.session_data = loaded
                    if loaded.drivers:
                        st.session_state.selected_driver = loaded.drivers[0]["code"]
                    st.session_state.saved_strategies = {}
                    st.success(f"Loaded {loaded.event_name} ({len(loaded.laps_df):,} laps)")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load historical session: {exc}")
                    st.caption("Tip: Check internet connectivity or switch to 'Synthetic Demo (Offline)' mode.")

    st.markdown("---")
    sess = get_session_data()

    # Team filter + Driver selector
    teams = sorted({d.get("team", "Unknown") for d in sess.drivers}) if sess.drivers else []
    team_choice = st.selectbox("Team Filter", options=["All Teams"] + teams, index=0)
    filtered_drivers = [
        d for d in sess.drivers if team_choice == "All Teams" or d.get("team") == team_choice
    ]
    if filtered_drivers:
        drv_codes = [d["code"] for d in filtered_drivers]
        drv_labels = {
            d["code"]: f"P{d['final_position']} · {d['code']} ({d['team']})"
            if d.get("final_position")
            else f"{d['code']} ({d['team']})"
            for d in filtered_drivers
        }
        cur_idx = drv_codes.index(st.session_state.selected_driver) if st.session_state.selected_driver in drv_codes else 0
        st.session_state.selected_driver = st.selectbox(
            "Driver Focus",
            options=drv_codes,
            index=cur_idx,
            format_func=lambda c: drv_labels.get(c, c),
        )

    st.markdown("---")
    st.caption(f"**Degradation Params:** {st.session_state.params_source}")
    if st.session_state.params_source != "Default physical estimates":
        if st.button("Reset to Default Params", use_container_width=True):
            from src.config import DEFAULT_COMPOUND_PARAMS

            st.session_state.compound_params = dict(DEFAULT_COMPOUND_PARAMS)
            st.session_state.params_source = "Default physical estimates"
            st.rerun()

    st.caption(f"Port `8502` · Independent educational tool")

# ---------------------------------------------------------------------------
# Multipage Navigation (7 Required Engineering Pages)
# ---------------------------------------------------------------------------
nav = st.navigation(
    [
        st.Page("pages/overview.py", title="Overview", icon="📊", default=True),
        st.Page("pages/strategy_simulator.py", title="Strategy Simulator", icon="⚙️"),
        st.Page("pages/strategy_optimizer.py", title="Strategy Optimizer", icon="🎯"),
        st.Page("pages/tire_analytics.py", title="Tire Analytics", icon="🛞"),
        st.Page("pages/monte_carlo.py", title="Monte Carlo Analysis", icon="🎲"),
        st.Page("pages/historical_comparison.py", title="Historical Comparison", icon="🏁"),
        st.Page("pages/methodology.py", title="Methodology", icon="📐"),
    ]
)

nav.run()
