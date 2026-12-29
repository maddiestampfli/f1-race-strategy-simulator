"""Overview page — race briefing, KPIs, recommended strategy, and quick comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import APP_DISCLAIMER, format_race_time
from src.state import build_base_sim_config, cached_optimize_strategies, get_session_data, render_source_banner
from src.strategy_optimizer import OptimizationConfig
from src.visualizations import plot_stint_timeline

sess = get_session_data()
sim_cfg = build_base_sim_config(sess)

st.markdown(
    """
    <div class="pw-hero">
        <div class="pw-hero-title">PIT<span style="color:#E10600;">WALL</span> &mdash; Race Strategy Decision Support</div>
        <div class="pw-hero-sub">
            Lap-by-lap physics simulation, exact dynamic programming optimization, empirical tire degradation modeling,
            and Common-Random-Numbers Monte Carlo risk analysis.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

render_source_banner(sess)

if sess.warnings:
    for w in sess.warnings:
        st.warning(w)

# Key session telemetry KPI strip
weather = sess.weather_summary
track_temp_txt = f"{weather['track_temp_c']:.1f}°C" if weather.get("track_temp_c") is not None else "N/A"
air_temp_txt = f"{weather['air_temp_c']:.1f}°C" if weather.get("air_temp_c") is not None else "N/A"
sc_count = len(sess.safety_car_laps)
vsc_count = len(sess.vsc_laps)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(
        f'<div class="kpi-card kpi-accent"><div class="kpi-label">Grand Prix</div>'
        f'<div class="kpi-value" style="font-size:1.12rem;">{sess.event_name}</div>'
        f'<div class="kpi-sub">{sess.season} · {sess.total_laps} Laps</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    lane_t = sess.pit_metrics.get("median_lane_transit_s") if getattr(sess, "pit_metrics", None) else None
    pit_sub = f"Lane transit: {lane_t:.1f}s" if lane_t is not None else f"VSC {sim_cfg.pit_loss_vsc_s:.1f}s · SC {sim_cfg.pit_loss_sc_s:.1f}s"
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Net Pit Loss (Green)</div>'
        f'<div class="kpi-value">{sim_cfg.pit_loss_green_s:.1f} s</div>'
        f'<div class="kpi-sub">{pit_sub}</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Track / Air Temp</div>'
        f'<div class="kpi-value">{track_temp_txt}</div>'
        f'<div class="kpi-sub">Air: {air_temp_txt} · {"Wet" if sess.is_wet_race else "Dry"}</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">SC / VSC Laps</div>'
        f'<div class="kpi-value">{sc_count} / {vsc_count}</div>'
        f'<div class="kpi-sub">Red Flag: {len(sess.red_flag_laps)} laps</div></div>',
        unsafe_allow_html=True,
    )
with c5:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Dataset Size</div>'
        f'<div class="kpi-value">{len(sess.laps_df):,}</div>'
        f'<div class="kpi-sub">{len(sess.drivers)} drivers recorded</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("### Pre-Race Optimal Strategy Recommendation")

try:
    opt = cached_optimize_strategies(sim_cfg, OptimizationConfig(min_stint_laps=5, max_stops=3))
    best = opt.top_strategies[0]

    pills_html = " ".join(
        f'<span class="compound-pill pill-{c}">{c}</span>' for c in best.compounds
    )
    pit_txt = ", ".join(f"Lap {p}" for p in best.pit_laps) if best.pit_laps else "No stops"

    col_left, col_right = st.columns([1.1, 1.15])
    with col_left:
        st.markdown(
            f"""
            <div class="kpi-card kpi-accent" style="padding:1.15rem 1.3rem;">
                <div class="kpi-label">Recommended Optimal Strategy (No Pre-Race SC Assumed)</div>
                <div class="kpi-value" style="font-size:1.55rem; margin-bottom:0.4rem;">
                    {best.num_stops}-Stop &nbsp;&middot;&nbsp; {format_race_time(best.total_race_time_s)}
                </div>
                <div style="margin-bottom:0.45rem;">{pills_html}</div>
                <div class="kpi-sub"><strong>Pit Laps:</strong> {pit_txt}</div>
                <div class="kpi-sub" style="margin-top:0.45rem; color:#CBD5E1; line-height:1.45;">
                    {best.rationale}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        comp_rows = []
        for stops, cand in sorted(opt.best_by_stops.items()):
            comp_rows.append(
                {
                    "Stops": f"{stops}",
                    "Strategy": cand.strategy.short_label,
                    "Time": format_race_time(cand.total_race_time_s),
                    "Gap": f"{cand.delta_to_best_s:+.2f}s" if cand.delta_to_best_s > 0.001 else "BEST",
                    "Pit": f"{cand.simulation_result.total_pit_loss_s:.1f}s",
                    "Deg": f"{cand.simulation_result.total_deg_loss_s:.1f}s",
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, use_container_width=True)
        st.caption(opt.notes[0])

    st.markdown("### Quick Strategy Comparison — Stint Timeline")
    timeline_strats = {
        f"Best {stops}-Stop ({cand.delta_to_best_s:+.2f}s)": cand.strategy
        for stops, cand in sorted(opt.best_by_stops.items())
    }
    st.plotly_chart(
        plot_stint_timeline(timeline_strats, sim_cfg.total_laps, title="Optimal 1-Stop vs. 2-Stop vs. 3-Stop Stint Plan"),
        use_container_width=True,
    )

except Exception as exc:
    st.error(f"Could not compute pre-race strategy recommendation: {exc}")

st.markdown(
    """
    ### Navigation Guide
    - **Strategy Simulator** — Build custom tire/pit-stop plans, adjust track temp, fuel, traffic, Safety Car, and weather events.
    - **Strategy Optimizer** — Run exact Dynamic Programming across 1/2/3-stop options with pit-window heatmaps and undercut/overcut analysis.
    - **Tire Analytics** — Inspect data-cleaning audit logs, fit leakage-free degradation models, and push fitted curves into the simulator.
    - **Monte Carlo Analysis** — Stress-test competing strategies across thousands of uncertain race realizations with sensitivity tornado charts.
    - **Historical Comparison** — Replay a driver's actual race strategy vs. model predictions and compare retrospective vs. pre-race modes.
    - **Methodology** — Review mathematical equations, complexity analysis, assumptions, limitations, and system architecture.
    """
)

st.markdown(f'<div class="pw-disclaimer"><strong>Disclaimer:</strong> {APP_DISCLAIMER}</div>', unsafe_allow_html=True)
