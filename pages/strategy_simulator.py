"""Interactive Strategy Simulator page."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import ALL_COMPOUNDS, DRY_COMPOUNDS, format_race_time
from src.race_simulator import (
    SafetyCarEvent,
    SimulationConfig,
    StrategyPlan,
    WeatherEvent,
    simulate_race,
    validate_strategy,
)
from src.state import (
    build_base_sim_config,
    cached_optimize_strategies,
    get_compound_params,
    get_session_data,
    register_saved_strategy,
    render_source_banner,
)
from src.strategy_optimizer import OptimizationConfig
from src.visualizations import plot_cumulative_delta, plot_lap_times, plot_stint_timeline

sess = get_session_data()
base_cfg = build_base_sim_config(sess)
comp_params = get_compound_params()
n_laps = base_cfg.total_laps

st.title("Strategy Simulator")
st.caption("Configure tire stints, pit-stop laps, degradation assumptions, traffic, Safety Car, and weather conditions.")
render_source_banner(sess)

# Layout: Left column controls, right column live charts
left, right = st.columns([1.0, 2.0], gap="large")

with left:
    st.subheader("1. Strategy Plan")
    num_stops = st.selectbox("Number of Pit Stops", options=[1, 2, 3], index=1)
    available_comps = list(ALL_COMPOUNDS) if base_cfg.is_wet_declared else list(DRY_COMPOUNDS) + ["INTERMEDIATE", "WET"]

    compounds = []
    pit_laps = []
    default_splits = {
        1: [n_laps // 2],
        2: [n_laps // 3, (2 * n_laps) // 3],
        3: [n_laps // 4, n_laps // 2, (3 * n_laps) // 4],
    }[num_stops]
    default_comps = {
        1: ["MEDIUM", "HARD"],
        2: ["SOFT", "MEDIUM", "HARD"],
        3: ["SOFT", "MEDIUM", "MEDIUM", "SOFT"],
    }[num_stops]

    for s_idx in range(num_stops + 1):
        c_col, p_col = st.columns([1.2, 1.0])
        with c_col:
            def_c = default_comps[s_idx]
            idx_c = available_comps.index(def_c) if def_c in available_comps else 0
            comp = st.selectbox(f"Stint {s_idx + 1} Compound", options=available_comps, index=idx_c, key=f"sim_comp_{s_idx}")
            compounds.append(comp)
        with p_col:
            if s_idx < num_stops:
                min_p = (pit_laps[-1] + 2) if pit_laps else 3
                max_p = max(min_p, n_laps - (num_stops - s_idx) * 2)
                def_p = max(min_p, min(max_p, default_splits[s_idx]))
                pit_lap = st.number_input(
                    f"Pit {s_idx + 1} (Lap)", min_value=1, max_value=n_laps - 1, value=int(def_p), step=1, key=f"sim_pit_{s_idx}"
                )
                pit_laps.append(int(pit_lap))
            else:
                st.markdown(f"<div style='padding-top:1.9rem;color:#94A0B4;font-size:0.85rem;'>To Lap {n_laps}</div>", unsafe_allow_html=True)

    enforce_fia = st.checkbox("Enforce FIA 2-Compound Dry Rule", value=True)

    st.subheader("2. Physical & Race Assumptions")
    pit_loss_green = st.slider("Pit-Lane Time Loss — Green (s)", 15.0, 34.0, float(round(base_cfg.pit_loss_green_s, 1)), 0.2)
    deg_scale = st.slider("Tire Degradation Multiplier", 0.50, 2.00, float(round(base_cfg.deg_scale, 2)), 0.05)
    fuel_effect = st.slider("Fuel Burn Effect (s / lap remaining)", 0.020, 0.090, float(round(base_cfg.fuel_effect_s_per_lap, 3)), 0.002)
    track_temp = st.slider("Track Temperature (°C)", 12.0, 55.0, float(round(base_cfg.track_temp_c, 1)), 0.5)
    traffic_loss = st.slider("Post-Pit Traffic Penalty (s / lap)", 0.0, 2.5, float(base_cfg.traffic_loss_per_lap_s), 0.1)
    traffic_win = st.slider("Post-Pit Traffic Window (laps)", 0, 5, int(base_cfg.traffic_window_laps), 1)

    with st.expander("Safety Car / VSC Scenario"):
        use_sc = st.checkbox("Inject Safety Car / VSC Window", value=False)
        sc_events = ()
        if use_sc:
            sc_kind = st.selectbox("Type", options=["SC", "VSC"], index=0)
            sc_start = st.slider("Start Lap", 2, max(3, n_laps - 3), max(2, n_laps // 2))
            sc_dur = st.slider("Duration (laps)", 1, 8, 3)
            sc_events = (SafetyCarEvent(start_lap=int(sc_start), end_lap=min(n_laps, int(sc_start + sc_dur - 1)), kind=sc_kind),)

    with st.expander("Optional Weather Change"):
        use_weather = st.checkbox("Inject Rain / Damp Period", value=False)
        weather_events = ()
        if use_weather:
            w_cond = st.selectbox("Condition", options=["DAMP", "WET"], index=0)
            w_start = st.slider("Rain Start Lap", 1, n_laps - 1, max(1, n_laps // 2))
            w_end = st.slider("Rain End Lap", w_start, n_laps, min(n_laps, w_start + 12))
            weather_events = (WeatherEvent(start_lap=int(w_start), end_lap=int(w_end), condition=w_cond),)

    custom_name = st.text_input("Strategy Label (optional)", value="")

sim_cfg = SimulationConfig(
    total_laps=n_laps,
    base_lap_time_s=base_cfg.base_lap_time_s,
    pit_loss_green_s=pit_loss_green,
    pit_loss_vsc_s=base_cfg.pit_loss_vsc_s,
    pit_loss_sc_s=base_cfg.pit_loss_sc_s,
    fuel_effect_s_per_lap=fuel_effect,
    track_temp_c=track_temp,
    reference_track_temp_c=base_cfg.reference_track_temp_c,
    deg_scale=deg_scale,
    traffic_loss_per_lap_s=traffic_loss,
    traffic_window_laps=traffic_win,
    compound_params=dict(comp_params),
    safety_car_events=sc_events,
    weather_events=weather_events,
    is_wet_declared=base_cfg.is_wet_declared,
)

with right:
    try:
        strategy = StrategyPlan.from_compounds_and_pits(
            compounds=compounds,
            pit_laps=pit_laps,
            total_laps=n_laps,
            name=custom_name.strip() or None,
        )
        errors = validate_strategy(strategy, sim_cfg, enforce_two_compound_rule=enforce_fia)
        if errors:
            st.error("Strategy validation failed:\n" + "\n".join(f"- {e}" for e in errors))
            st.stop()

        res = simulate_race(strategy, sim_cfg, enforce_two_compound_rule=enforce_fia)

        btn_col1, btn_col2, btn_col3 = st.columns(3)
        with btn_col1:
            if st.button("Save for Monte Carlo", use_container_width=True):
                register_saved_strategy(strategy.name, strategy)
                st.success(f"Saved '{strategy.name}' for Monte Carlo comparison.")
        with btn_col2:
            export_payload = {
                "event": sess.event_name,
                "season": sess.season,
                "data_source": sess.source,
                "strategy_name": strategy.name,
                "compounds": list(strategy.compounds),
                "pit_laps": list(strategy.pit_laps),
                "total_race_time_s": round(res.total_race_time_s, 3),
                "total_pit_loss_s": round(res.total_pit_loss_s, 3),
                "total_deg_loss_s": round(res.total_deg_loss_s, 3),
                "assumptions": {
                    "pit_loss_green_s": sim_cfg.pit_loss_green_s,
                    "deg_scale": sim_cfg.deg_scale,
                    "fuel_effect_s_per_lap": sim_cfg.fuel_effect_s_per_lap,
                    "track_temp_c": sim_cfg.track_temp_c,
                },
            }
            st.download_button(
                "Export Strategy JSON",
                data=json.dumps(export_payload, indent=2),
                file_name=f"pitwall_strategy_{sess.season}_{strategy.num_stops}stop.json",
                mime="application/json",
                use_container_width=True,
            )
        with btn_col3:
            st.download_button(
                "Export Lap Data CSV",
                data=res.laps_df.to_csv(index=False),
                file_name=f"pitwall_laps_{sess.season}_{strategy.num_stops}stop.csv",
                mime="text/csv",
                use_container_width=True,
            )

        # Compute optimal benchmark under the exact same configured assumptions
        compare_dict = {strategy.name: res}
        stint_dict = {strategy.name: strategy}
        try:
            opt_res = cached_optimize_strategies(
                sim_cfg,
                OptimizationConfig(min_stint_laps=5, max_stops=3, enforce_two_compound_rule=enforce_fia),
            )
            opt_best = opt_res.top_strategies[0]
            if opt_best.strategy.short_label != strategy.short_label:
                opt_label = f"DP Optimal ({opt_best.strategy.short_label})"
                compare_dict[opt_label] = opt_best.simulation_result
                stint_dict[opt_label] = opt_best.strategy
        except Exception:
            opt_best = None

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Total Time", format_race_time(res.total_race_time_s))
        m2.metric("Total Pit-Lane Loss", f"{res.total_pit_loss_s:.2f} s")
        m3.metric("Cumulative Tire Deg", f"{res.total_deg_loss_s:.2f} s")
        m4.metric("Traffic / Weather Loss", f"{res.total_traffic_loss_s + res.total_weather_loss_s:.2f} s")

        for w in res.warnings:
            st.warning(w)

        st.plotly_chart(plot_stint_timeline(stint_dict, n_laps, title="Configured Strategy vs. Optimizer Benchmark"), use_container_width=True)
        st.plotly_chart(plot_lap_times(compare_dict, sc_events=sc_events, title="Predicted Lap-by-Lap Pace Profile"), use_container_width=True)

        show_raw = st.toggle("Show Raw Cumulative Race Time (instead of Gap to Custom Strategy)", value=False)
        st.plotly_chart(plot_cumulative_delta(compare_dict, baseline_name=strategy.name, show_raw=show_raw), use_container_width=True)

        st.subheader("Pit-Stop Breakdown")
        st.dataframe(res.pit_stop_summary, hide_index=True, use_container_width=True)

    except ValueError as exc:
        st.error(str(exc))
