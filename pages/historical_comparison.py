"""Historical Comparison & Validation page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import DRY_COMPOUNDS, format_race_time
from src.state import build_base_sim_config, get_session_data, render_source_banner
from src.strategy_optimizer import OptimizationConfig, optimize_strategies
from src.validation import (
    compare_historical_vs_simulated,
    extract_actual_strategy,
    run_multi_driver_validation,
)
from src.visualizations import plot_historical_validation, plot_stint_timeline

sess = get_session_data()
sim_cfg = build_base_sim_config(sess)
driver_code = st.session_state.selected_driver

st.title("Historical Race Comparison & Validation")
st.caption(
    "Compare a driver's actual race strategy against simulated pace, strictly separating retrospective replay "
    "from leakage-free pre-race predictive evaluation."
)
render_source_banner(sess)

actual = extract_actual_strategy(sess.laps_df, driver_code, sess.total_laps)
if actual.actual_strategy is None:
    st.error(f"Could not extract historical strategy for {driver_code}.")
    st.stop()

for w in actual.warnings:
    st.warning(w)

mode_label = st.radio(
    "Evaluation Mode",
    options=[
        "Retrospective Replay (Observed SC/VSC + Pace Calibration)",
        "Pre-Race Predictive Mode (Zero Future Leakage)",
    ],
    horizontal=True,
)
mode = "retrospective" if mode_label.startswith("Retrospective") else "pre_race_predictive"

compare_alt = st.checkbox("Overlay DP Optimal Alternative Strategy (What-If)", value=True)
alt_strategy = None
if compare_alt and actual.completed_laps >= 10:
    try:
        alt_cfg = sim_cfg if actual.completed_laps == sim_cfg.total_laps else sim_cfg.__class__(**{**sim_cfg.__dict__, "total_laps": actual.completed_laps})
        opt = optimize_strategies(alt_cfg, OptimizationConfig(min_stint_laps=5, max_stops=3, allowed_compounds=DRY_COMPOUNDS))
        alt_strategy = opt.top_strategies[0].strategy
    except Exception:
        alt_strategy = None

comp = compare_historical_vs_simulated(
    actual=actual,
    sim_cfg=sim_cfg,
    session_data=sess,
    alt_strategy=alt_strategy,
    mode=mode,
)

for n in comp.notes:
    st.info(n)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Actual Race Time", format_race_time(actual.actual_race_time_s) if actual.actual_race_time_s is not None else "Incomplete")
m2.metric("Sim Time (Actual Plan)", format_race_time(comp.sim_actual_strategy.total_race_time_s))
m3.metric("Clean Lap MAE / RMSE", f"{comp.clean_lap_mae_s:.3f} / {comp.clean_lap_rmse_s:.3f} s" if comp.clean_lap_mae_s is not None else "N/A")
m4.metric(
    "Total Time Error",
    f"{comp.total_time_error_s:+.2f} s" if comp.total_time_error_s is not None else "N/A",
)

if comp.sim_alternative is not None and comp.alt_vs_actual_model_delta_s is not None:
    st.success(
        f"**Apples-to-Apples Model Comparison:** Alternative `{comp.sim_alternative.strategy.short_label}` "
        f"vs. Actual `{actual.actual_strategy.short_label}` = **{comp.alt_vs_actual_model_delta_s:+.2f} s** "
        "(modeled pace difference only — does not guarantee a better finishing position)."
    )

stint_dict = {f"{driver_code} Actual ({actual.actual_strategy.short_label})": actual.actual_strategy}
if comp.sim_alternative is not None:
    stint_dict[f"Model Alt ({comp.sim_alternative.strategy.short_label})"] = comp.sim_alternative.strategy
st.plotly_chart(plot_stint_timeline(stint_dict, actual.completed_laps, title="Actual vs. Alternative Strategy Stint Plan"), use_container_width=True)

st.plotly_chart(plot_historical_validation(comp), use_container_width=True)

st.subheader(f"{driver_code} Actual Stint Summary")
stint_rows = [
    {"Stint": i, "Compound": s.compound, "Start Lap": s.start_lap, "End Lap": s.end_lap, "Length (laps)": s.length, "Start Tire Age": s.starting_tire_age}
    for i, s in enumerate(actual.stints, start=1)
]
st.dataframe(pd.DataFrame(stint_rows), hide_index=True, use_container_width=True)

st.markdown("---")
st.subheader("Multi-Driver Leave-One-Driver-Out Validation")
st.caption("Fits tire degradation strictly on OTHER drivers before evaluating each full-distance finisher (no target-driver wear leakage).")
if st.button("Run Multi-Driver Validation (Top 5 Finishers)"):
    with st.spinner("Running leave-one-driver-out validation..."):
        val_df = run_multi_driver_validation(sess, max_drivers=5)
    if val_df.empty:
        st.warning("No full-distance finishers available for validation.")
    else:
        st.dataframe(val_df, hide_index=True, use_container_width=True)
        valid_mae = val_df["Clean Lap MAE (s)"].dropna()
        if not valid_mae.empty:
            st.metric("Mean Across Validated Drivers — Clean Lap MAE", f"{valid_mae.mean():.3f} s")
