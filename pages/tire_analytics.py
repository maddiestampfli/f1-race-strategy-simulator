"""Tire Analytics page — data cleaning audit, empirical degradation curves, and model evaluation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import DEFAULT_COMPOUND_PARAMS, DRY_COMPOUNDS
from src.data_cleaning import CleaningConfig, clean_laps_for_modeling
from src.state import get_session_data, render_source_banner
from src.tire_model import build_fitted_compound_params, fit_compound_degradation_models
from src.visualizations import plot_degradation_curves

sess = get_session_data()

st.title("Tire Analytics & Degradation Modeling")
st.caption(
    "Clean historical race laps, isolate fuel-corrected stint-relative wear, and compare interpretable regression "
    "models using leakage-free stint-grouped validation."
)
render_source_banner(sess)

c1, c2, c3 = st.columns(3)
with c1:
    fuel_corr = st.slider("Fuel-Burn Correction (s / lap)", 0.025, 0.085, 0.055, 0.002)
with c2:
    outlier_pct = st.slider("Outlier Threshold (% of compound median)", 103, 115, 107, 1) / 100.0
with c3:
    min_base_laps = st.selectbox("Stint Baseline Opening Laps", options=[1, 2, 3], index=1)

clean_cfg = CleaningConfig(
    exclude_lap_one=True,
    exclude_pit_laps=True,
    exclude_sc_vsc=True,
    exclude_inaccurate=True,
    outlier_threshold_pct=outlier_pct,
    fuel_effect_s_per_lap=fuel_corr,
    min_baseline_laps=min_base_laps,
    dry_compounds_only=True,
)

clean_df, report = clean_laps_for_modeling(sess.laps_df, total_laps=sess.total_laps, config=clean_cfg)

m1, m2, m3 = st.columns(3)
m1.metric("Raw Laps", f"{report.total_laps:,}")
m2.metric("Retained Clean Laps", f"{report.retained_laps:,}")
m3.metric("Retention Rate", f"{report.retained_pct:.1f}%")

with st.expander("Data-Cleaning Audit Breakdown", expanded=False):
    st.dataframe(report.to_dataframe(), hide_index=True, use_container_width=True)

if clean_df.empty:
    st.warning("No clean dry-compound laps remain after filtering. Try relaxing the outlier threshold or loading a dry race session.")
    st.stop()

model_results = fit_compound_degradation_models(clean_df, compounds=DRY_COMPOUNDS)

if not model_results:
    st.warning("Insufficient clean laps per compound (minimum 6 laps required) to fit degradation models.")
    st.stop()

st.plotly_chart(plot_degradation_curves(model_results), use_container_width=True)

st.info(
    "**Confounding-Factor Caution:** Observed lap-time progression across a stint reflects tire wear **plus** "
    "residual fuel-load error, track rubbering-in evolution, traffic/dirty air, weather/asphalt temperature shifts, "
    "and driver pace management (lift-and-coast or push laps). Stint-relative normalization removes between-car speed "
    "bias but cannot isolate every confounding factor without proprietary sensor data."
)

# Flag unrun compounds transparently so users know which parameters fall back to prior defaults
unrun_comps = [c for c in DRY_COMPOUNDS if c not in model_results]
if unrun_comps:
    st.warning(
        f"No sufficient clean stint data observed for **{', '.join(unrun_comps)}** in this session; "
        "default physical prior parameters are retained for unrun compounds."
    )

# Apply button to push fitted parameters into Simulator & Optimizer
fitted_params = build_fitted_compound_params(model_results, DEFAULT_COMPOUND_PARAMS)
if st.button("Apply Fitted Compound Parameters to Simulator & Optimizer", type="primary"):
    st.session_state.compound_params = fitted_params
    st.session_state.observed_compounds = list(model_results.keys())
    st.session_state.params_source = f"Fitted ({sess.season} {sess.event_name}, {'demo' if not sess.is_historical else sess.source.upper()})"
    st.success("Applied empirically fitted degradation parameters across all simulation pages!")

# Surface pit-metric definitions cleanly when OpenF1/FastF1 pit telemetry is available
if getattr(sess, "pit_metrics", None):
    pm = sess.pit_metrics
    with st.expander("Observed Pit-Stop Timing Definitions", expanded=False):
        p1, p2, p3 = st.columns(3)
        p1.metric("Net Pit Loss (Green)", f"{pm.get('net_pit_loss_green_s', sess.pit_loss_estimate_s):.2f} s")
        lane_val = pm.get("median_lane_transit_s")
        p2.metric("Pit-Lane Transit (Median)", f"{lane_val:.2f} s" if lane_val is not None else "Not reported")
        stop_val = pm.get("median_stationary_stop_s")
        p3.metric("Stationary Stop (Median)", f"{stop_val:.2f} s" if stop_val is not None else "Not reported")
        st.caption(
            "Net Pit Loss measures total racing time lost relative to staying out on clean pace (used in simulation). "
            "Pit-Lane Transit is pit-entry to pit-exit time; Stationary Stop is wheel-change duration only."
        )

st.subheader("Per-Compound Model Comparison (Leakage-Free Validation)")
for comp, res in model_results.items():
    with st.expander(
        f"{comp.title()} — {res.n_laps} laps across {res.n_stints} stints · Recommended: {res.recommended_model}",
        expanded=True,
    ):
        if res.low_sample_warning:
            st.warning(res.low_sample_warning)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Split Method", "Stint-Grouped" if "stint" in res.split_method else "Fallback")
        s2.metric("Raw Slope (s/lap)", f"{res.raw_linear_deg_s_per_lap:+.4f}")
        s3.metric(
            "Est. Pace Offset vs. M",
            f"{res.estimated_pace_offset_s:+.3f} s" if res.estimated_pace_offset_s is not None else "N/A",
        )
        s4.metric("Simulator Clamped Slope", f"{fitted_params[comp].linear_deg_s_per_lap:.4f} s/lap")
        st.caption(f"Validation strategy: `{res.split_method}` (zero stint overlap between train and test splits).")
        st.dataframe(res.metrics_dataframe(), hide_index=True, use_container_width=True)

st.subheader("Compound Summary Table")
summary_rows = []
for comp in DRY_COMPOUNDS:
    sub = clean_df.loc[clean_df["Compound"] == comp]
    if sub.empty:
        continue
    summary_rows.append(
        {
            "Compound": comp,
            "Clean Laps": len(sub),
            "Stints": int(sub["StintGroup"].nunique()),
            "Median Fuel-Corr Lap (s)": round(float(sub["FuelCorrectedLapTime"].median()), 3),
            "Max Tyre Life (laps)": int(sub["TyreLife"].max()),
            "Mean Stint-Rel Delta (s)": round(float(sub["StintRelativeDelta"].mean()), 3),
        }
    )
st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
