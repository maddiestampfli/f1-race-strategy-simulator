"""Monte Carlo Analysis page — CRN uncertainty simulation & sensitivity tornado."""

from __future__ import annotations

import streamlit as st

from src.config import DRY_COMPOUNDS
from src.monte_carlo import (
    MonteCarloConfig,
    check_monte_carlo_convergence,
    run_monte_carlo,
    run_sensitivity_analysis,
)
from src.state import build_base_sim_config, cached_optimize_strategies, get_session_data, render_source_banner
from src.strategy_optimizer import OptimizationConfig
from src.visualizations import plot_monte_carlo_distributions, plot_sensitivity_tornado

sess = get_session_data()
sim_cfg = build_base_sim_config(sess)

st.title("Monte Carlo Risk & Sensitivity Analysis")
st.caption(
    "Evaluate strategy robustness across hundreds or thousands of stochastic race outcomes using "
    "Common Random Numbers (CRN) for fair apples-to-apples comparisons."
)
render_source_banner(sess)

# Default candidate strategies = best 1-stop, 2-stop, 3-stop (+ any user-saved strategies)
candidate_strategies = {}
try:
    opt = cached_optimize_strategies(sim_cfg, OptimizationConfig(min_stint_laps=5, max_stops=3, allowed_compounds=DRY_COMPOUNDS))
    for stops, cand in sorted(opt.best_by_stops.items()):
        candidate_strategies[f"Opt {stops}-Stop ({cand.strategy.short_label})"] = cand.strategy
except Exception as exc:
    st.error(f"Could not generate default candidate strategies: {exc}")
    st.stop()

for label, plan in st.session_state.saved_strategies.items():
    if label not in candidate_strategies:
        candidate_strategies[label] = plan

selected_labels = st.multiselect(
    "Strategies to Compare",
    options=list(candidate_strategies.keys()),
    default=list(candidate_strategies.keys())[:3],
)

if not selected_labels:
    st.warning("Select at least one strategy to simulate.")
    st.stop()

selected_strats = {k: candidate_strategies[k] for k in selected_labels}

with st.expander("Uncertainty Parameters & Seed (Estimated / Hypothetical Defaults)", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n_sims = st.select_slider("Monte Carlo Trials", options=[200, 500, 1000, 2000, 3000, 5000], value=1000)
        seed = st.number_input("Random Seed (Reproducible)", min_value=0, max_value=999999, value=42, step=1)
    with c2:
        deg_std = st.slider("Degradation Std Dev (%)", 0, 45, 18, 1) / 100.0
        lap_noise = st.slider("Per-Lap Pace Noise (s)", 0.05, 0.80, 0.25, 0.05)
    with c3:
        pit_std = st.slider("Pit Execution Std Dev (s)", 0.1, 2.5, 0.85, 0.05)
        slow_prob = st.slider("Slow Pit-Stop Risk (%)", 0, 25, 6, 1) / 100.0
    with c4:
        traffic_prob = st.slider("Post-Pit Traffic Prob (%)", 0, 80, 35, 5) / 100.0
        sc_prob = st.slider("Safety Car Prob (%)", 0, 100, 45, 5) / 100.0
        vsc_prob = st.slider("VSC Prob (%)", 0, 100, 30, 5) / 100.0

mc_cfg = MonteCarloConfig(
    n_simulations=int(n_sims),
    seed=int(seed),
    deg_std_pct=deg_std,
    lap_noise_std_s=lap_noise,
    pit_loss_std_s=pit_std,
    slow_pit_prob=slow_prob,
    traffic_prob=traffic_prob,
    sc_prob=sc_prob,
    vsc_prob=vsc_prob,
)

mc_res = run_monte_carlo(selected_strats, sim_cfg, mc_cfg)

leader = mc_res.summary_df.iloc[0]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Most Often Fastest", str(leader["Strategy"]).split(" (")[0])
m2.metric("Fastest-Strategy Share", f"{leader['Fastest Prob (%)']:.1f}%")
m3.metric("Mean Regret", f"{leader['Mean Regret (s)']:.2f} s")
m4.metric("SC / VSC-Only Trials", f"{mc_res.sc_occurred_rate:.1f}% / {mc_res.vsc_occurred_rate:.1f}%")

st.plotly_chart(plot_monte_carlo_distributions(mc_res), use_container_width=True)

st.subheader("Stochastic Outcome Summary")
st.dataframe(mc_res.summary_df, hide_index=True, use_container_width=True)
for note in mc_res.notes:
    st.caption(note)

with st.expander("Trial-Count Convergence Check", expanded=False):
    st.caption("Checks whether strategy mean time and fastest-strategy share stabilize as sample size grows (using the same seed).")
    if st.button("Run Convergence Check (200 / 500 / 1,000 / 2,500 trials)"):
        conv_df = check_monte_carlo_convergence(selected_strats, sim_cfg, mc_cfg, sample_sizes=(200, 500, 1000, 2500))
        st.dataframe(conv_df, hide_index=True, use_container_width=True)

st.markdown("---")
st.subheader("Parameter Sensitivity Analysis (Tornado)")
sens_df = run_sensitivity_analysis(selected_strats, sim_cfg)
sens_target = st.selectbox("Inspect Sensitivity For", options=selected_labels, index=0)
st.plotly_chart(plot_sensitivity_tornado(sens_df, sens_target), use_container_width=True)
st.dataframe(sens_df.loc[sens_df["Strategy"] == sens_target], hide_index=True, use_container_width=True)
