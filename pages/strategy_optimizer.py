"""Strategy Optimizer page — exact DP solver, pit-window heatmap, and undercut/overcut."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import COMPOUND_SHORT, DEFAULT_MAX_SETS_PER_COMPOUND, DRY_COMPOUNDS, format_race_time
from src.race_simulator import SafetyCarEvent, SimulationConfig
from src.state import (
    build_base_sim_config,
    cached_optimize_strategies,
    get_session_data,
    register_saved_strategy,
    render_source_banner,
)
from src.strategy_optimizer import (
    OptimizationConfig,
    analyze_undercut_overcut,
    compute_one_stop_sweep,
    compute_two_stop_heatmap,
)
from src.visualizations import (
    plot_cumulative_delta,
    plot_one_stop_sweep,
    plot_optimization_heatmap,
    plot_stint_timeline,
    plot_undercut_overcut,
)

sess = get_session_data()
base_cfg = build_base_sim_config(sess)
n_laps = base_cfg.total_laps

st.title("Strategy Optimizer")
st.caption(
    "Exact Dynamic Programming solver over 1-stop, 2-stop, and 3-stop strategies with compound regulations, "
    "tire allocation limits, pit-window heatmaps, and undercut/overcut analysis."
)
render_source_banner(sess)

with st.expander("Optimizer Constraints & Race Scenario", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_stops = st.selectbox("Max Pit Stops", options=[1, 2, 3], index=2)
        min_stint = st.slider("Min Stint Length (laps)", 3, 12, 5)
    with c2:
        enforce_fia = st.checkbox("Enforce FIA 2-Compound Rule", value=True)
        use_alloc = st.checkbox("Enforce Tire Set Allocation", value=True)
        obs_comps = tuple(c for c in st.session_state.get("observed_compounds", list(DRY_COMPOUNDS)) if c in DRY_COMPOUNDS)
        only_obs = st.checkbox(
            "Observed Compounds Only",
            value=False,
            disabled=len(obs_comps) < 2,
            help="Restricts optimizer to dry compounds actually fitted from this session (e.g., excludes Medium on 2024 Bahrain GP).",
        )
    with c3:
        pit_loss = st.slider("Green Pit Loss (s)", 15.0, 34.0, float(round(base_cfg.pit_loss_green_s, 1)), 0.2)
        deg_scale = st.slider("Degradation Scale", 0.50, 2.00, float(round(base_cfg.deg_scale, 2)), 0.05)
    with c4:
        use_sc = st.checkbox("Include Planned/Scenario SC", value=False)
        sc_events = ()
        if use_sc:
            sc_lap = st.number_input("SC Start Lap", min_value=2, max_value=n_laps - 3, value=max(2, n_laps // 2))
            sc_events = (SafetyCarEvent(start_lap=int(sc_lap), end_lap=min(n_laps, int(sc_lap) + 2), kind="SC"),)

sim_cfg = SimulationConfig(
    **{
        **base_cfg.__dict__,
        "pit_loss_green_s": pit_loss,
        "deg_scale": deg_scale,
        "safety_car_events": sc_events,
    }
)

allowed_comps = obs_comps if (only_obs and len(obs_comps) >= 2) else DRY_COMPOUNDS
alloc = dict(DEFAULT_MAX_SETS_PER_COMPOUND) if use_alloc else None
opt_cfg = OptimizationConfig(
    min_stint_laps=min_stint,
    max_stops=max_stops,
    allowed_compounds=allowed_comps,
    enforce_two_compound_rule=enforce_fia,
    max_sets_per_compound=alloc,
    top_k=5,
)

try:
    opt = cached_optimize_strategies(sim_cfg, opt_cfg)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Top Strategy", opt.top_strategies[0].strategy.short_label)
k2.metric("Optimal Time", format_race_time(opt.top_strategies[0].total_race_time_s))
k3.metric("Combinations Covered", f"{opt.equivalent_combinations:,}")
k4.metric("DP Solve Time", f"{opt.runtime_ms:.1f} ms")

st.info(f"**Why this strategy wins:** {opt.top_strategies[0].rationale}")

st.subheader("Top 5 Fastest Feasible Strategies")
rows = []
for c in opt.top_strategies:
    rows.append(
        {
            "Rank": c.rank,
            "Stops": c.num_stops,
            "Compounds": " → ".join(c.compounds),
            "Pit Laps": ", ".join(f"L{p}" for p in c.pit_laps),
            "Predicted Time": format_race_time(c.total_race_time_s),
            "Gap to #1": f"{c.delta_to_best_s:+.3f}s" if c.rank > 1 else "—",
            "Pit Loss": f"{c.simulation_result.total_pit_loss_s:.1f}s",
            "Tire Deg": f"{c.simulation_result.total_deg_loss_s:.1f}s",
            "Traffic": f"{c.simulation_result.total_traffic_loss_s:.1f}s",
        }
    )
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

exp_c1, exp_c2 = st.columns([1.0, 1.0])
with exp_c1:
    if st.button("Send Top 3 Strategies to Monte Carlo Analysis", use_container_width=True):
        for c in opt.top_strategies[:3]:
            register_saved_strategy(f"#{c.rank} {c.strategy.short_label}", c.strategy)
        st.success("Top 3 strategies saved for Monte Carlo risk comparison.")
with exp_c2:
    st.download_button(
        "Export Top 5 Table CSV",
        data=pd.DataFrame(rows).to_csv(index=False),
        file_name=f"pitwall_top5_{sess.season}.csv",
        mime="text/csv",
        use_container_width=True,
    )

timeline_strats = {f"#{c.rank} {c.strategy.short_label}": c.strategy for c in opt.top_strategies}
sim_dict = {f"#{c.rank} {c.strategy.short_label}": c.simulation_result for c in opt.top_strategies}
st.plotly_chart(plot_stint_timeline(timeline_strats, n_laps, title="Top 5 Feasible Strategies — Stint Allocation"), use_container_width=True)
st.plotly_chart(
    plot_cumulative_delta(sim_dict, baseline_name=next(iter(sim_dict.keys())), title="Cumulative Gap vs. #1 Optimal Strategy"),
    use_container_width=True,
)

st.markdown("---")
tab_hm, tab_1s, tab_uc = st.tabs(["2-Stop Pit Window Heatmap", "Early vs. Late 1-Stop", "Undercut / Overcut Analyzer"])

with tab_hm:
    col_a, col_b, col_c = st.columns(3)
    hm_c1 = col_a.selectbox("Stint 1", DRY_COMPOUNDS, index=0, key="hm_c1")
    hm_c2 = col_b.selectbox("Stint 2", DRY_COMPOUNDS, index=1, key="hm_c2")
    hm_c3 = col_c.selectbox("Stint 3", DRY_COMPOUNDS, index=2, key="hm_c3")
    step = 2 if n_laps >= 40 else 1
    hm_df, best_pair = compute_two_stop_heatmap((hm_c1, hm_c2, hm_c3), sim_cfg, min_stint_laps=min_stint, step=step)
    st.plotly_chart(plot_optimization_heatmap(hm_df, best_pair, (hm_c1, hm_c2, hm_c3)), use_container_width=True)

with tab_1s:
    s_col1, s_col2 = st.columns(2)
    o_c1 = s_col1.selectbox("Stint 1", DRY_COMPOUNDS, index=1, key="o_c1")
    o_c2 = s_col2.selectbox("Stint 2", DRY_COMPOUNDS, index=2, key="o_c2")
    sweep_df = compute_one_stop_sweep((o_c1, o_c2), sim_cfg, min_stint_laps=min_stint)
    st.plotly_chart(plot_one_stop_sweep(sweep_df, (o_c1, o_c2)), use_container_width=True)

with tab_uc:
    base_opt = opt.top_strategies[0].strategy
    uc_c1, uc_c2 = st.columns(2)
    stop_choice = uc_c1.selectbox(
        "Pit Stop to Shift",
        options=list(range(base_opt.num_stops)),
        format_func=lambda idx: f"Stop {idx + 1} (Lap {base_opt.pit_laps[idx]}: {COMPOUND_SHORT[base_opt.compounds[idx]]} → {COMPOUND_SHORT[base_opt.compounds[idx + 1]]})",
    )
    init_gap = uc_c2.slider(
        "Initial Gap Behind Rival at Window (s)",
        min_value=0.0,
        max_value=5.0,
        value=1.5,
        step=0.25,
    )
    uc_df = analyze_undercut_overcut(
        base_opt,
        stop_choice,
        sim_cfg,
        lap_shifts=(-4, -3, -2, -1, 0, 1, 2, 3, 4),
        initial_gap_behind_rival_s=init_gap,
    )
    st.plotly_chart(plot_undercut_overcut(uc_df, base_opt.pit_laps[stop_choice]), use_container_width=True)
    st.dataframe(uc_df, hide_index=True, use_container_width=True)
    st.caption(
        "Simplified two-car clear-air approximation: models a rival pitting on the baseline lap while Car A starts "
        f"{init_gap:.2f}s behind and shifts its stop earlier (undercut) or later (overcut). "
        "Dynamic dirty-air following loss, defensive lines, and overtaking difficulty are not modeled."
    )
