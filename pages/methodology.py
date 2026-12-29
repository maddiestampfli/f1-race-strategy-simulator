"""Methodology & Technical Architecture page."""

from __future__ import annotations

import streamlit as st

from src.config import APP_DISCLAIMER

st.title("Methodology & Technical Architecture")
st.caption("Mathematical formulation, Dynamic Programming optimization, leakage-free modeling, and engineering limitations.")

st.markdown(f'<div class="pw-disclaimer"><strong>Scope & Disclaimer:</strong> {APP_DISCLAIMER}</div>', unsafe_allow_html=True)

st.markdown("## 1. Data Sources & Integrity Policy")
st.markdown(
    """
    - **Primary Historical Data:** [FastF1](https://docs.fastf1.dev/) — official-timing derived lap times, compounds, tire age, stints, pit-in/pit-out timestamps, track status flags (SC/VSC/Red Flag), and weather telemetry. Cached locally in `data/cache/fastf1/`.
    - **Supplementary Data:** [OpenF1 REST API](https://openf1.org/) — optional stint & pit-stop duration client cached in `data/cache/openf1/`.
    - **Offline Synthetic Mode:** Explicitly tagged `source="synthetic_demo"` with amber warning banners across every page. Never mixed with or labeled as historical Formula 1 results.
    """
)

st.markdown("## 2. Mathematical Race Simulation Equations")
st.markdown("For lap $l \\in \\{1, \\dots, N\\}$ inside a stint on compound $c$ with effective tire age $a_{l}$ and track temperature $T$:")
st.latex(
    r"t_{\text{lap}}(l) = t_{\text{base}} + \Delta_c + D_c(a_l, T) + f(l) + e(l) + \tau(l) + w(c, \text{cond}_l) + s(\text{status}_l) + p(l)"
)
st.markdown(
    """
    Where:
    - $t_{\\text{base}}$: Zero-fuel, fresh-Medium reference lap time (seconds).
    - $\\Delta_c$: Compound pace offset relative to Medium (negative for Soft, positive for Hard).
    - $D_c(a_l, T)$: Tire degradation penalty modeled with linear wear, quadratic acceleration, optional cliff term, and temperature scaling:
    """
)
st.latex(
    r"\phi(T) = \mathrm{clip}\!\left(1 + \kappa_T (T - T_{\text{ref}}),\ 0.70,\ 1.40\right)"
)
st.latex(
    r"D_c(a, T) = \sigma_{\text{circuit}} \cdot \phi(T) \cdot \left[\alpha_c (a - 1) + \beta_c (a - 1)^2 + \gamma_c \max(0, a - a_{\text{cliff}, c})^{1.5}\right]"
)
st.markdown(
    """
    - $f(l) = k_{\\text{fuel}} \\cdot (N - l)$: Linear fuel-burn penalty (heaviest at lap 1, zero on final lap).
    - $e(l) = k_{\\text{evo}} \\cdot (l - 1)$: Track rubbering-in evolution term.
    - $\\tau(l)$: Post-pit dirty-air traffic window penalty (applied under green flag only).
    - $w(c, \\text{cond}_l)$: Slick / Intermediate / Wet tire-to-surface mismatch penalty.
    - $s(\\text{status}_l)$: Neutralization slowdown under Safety Car (SC) or Virtual Safety Car (VSC); tire wear increments at reduced rates ($0.20\\times$ under SC, $0.35\\times$ under VSC).
    - $p(l)$: Pit-lane time loss on pit lap $l$ (reduced under SC/VSC vs. green flag).
    """
)

st.markdown("## 3. Exact Dynamic Programming Strategy Optimizer")
st.markdown(
    """
    For any fixed feasible compound sequence $(c_1, \\dots, c_m)$ with $m$ stints ($m-1$ pit stops), tire age resets
    at the start of every new stint. Therefore total race time satisfies **Bellman's principle of optimality**:
    """
)
st.latex(
    r"dp[k][j] = \min_{i \in [k L_{\min},\, j - L_{\min}]} \Big( dp[k-1][i] + \mathrm{pit\_trans}(i) + \mathrm{stint\_cost}(c_k, i+1, j) \Big)"
)
st.markdown(
    """
    - **Precomputation:** $O(|C| \\cdot N^2)$ to build exact stint-cost matrices and pit-transition costs (including post-pit traffic windows).
    - **DP Solver:** $O(|S| \\cdot M \\cdot N^2)$ where $|S|$ is the number of valid compound sequences satisfying FIA dry-race rules (≥ 2 distinct slick compounds) and tire set allocation limits, and $M \\le 3$ is max stops.
    - **Comparison vs. Brute Force:** Exhaustive enumeration of pit-lap tuples scales as $O(|S| \\cdot N^M)$ — e.g., $O(N^3)$ for 3-stop races — whereas DP reduces every stop count to $O(N^2)$ while guaranteeing the **exact global optimum**. Top candidates are re-verified through the full lap-by-lap simulator to ensure numerical parity.
    """
)

st.markdown("## 4. Empirical Tire Degradation Modeling & Leakage Prevention")
st.markdown(
    """
    - **Data Cleaning:** Sequentially excludes Lap 1, pit-in/pit-out laps, SC/VSC/Red Flag laps, missing/invalid lap times, unknown compounds, FastF1 inaccurate timing flags, and extreme lap outliers (> 107% of compound median by default).
    - **Normalization:** Applies linear fuel correction and subtracts each driver-stint's opening clean-lap median (`StintRelativeDelta`), separating tire degradation from car-to-car base pace.
    - **Leakage Control:** Splits train/test sets and cross-validation folds strictly by `StintGroup` (`Driver_Stint`) using `GroupShuffleSplit` and `GroupKFold` / `LeaveOneGroupOut` — **no stint ever appears in both training and evaluation sets**.
    - **Models Compared:** Linear OLS baseline, Huber Robust Linear regressor (outlier-resistant), and Degree-2 Polynomial (captures wear acceleration).
    """
)

st.markdown("## 5. Monte Carlo Simulation (Common Random Numbers)")
st.markdown(
    """
    Vectorized across $K$ trials with a user-configurable NumPy `Generator` seed. Every competing strategy faces the
    **exact same** trial-level Safety Car / VSC timing, ambient lap-pace noise, and circuit degradation multiplier (**Common Random Numbers, CRN**),
    sharply reducing estimator variance in pairwise deltas and win-probability estimates.
    """
)

st.markdown("## 6. Known Limitations")
st.markdown(
    """
    1. **Single-Car Pace Model:** Does not simulate dynamic multi-car interactions, DRS trains, overtaking difficulty, or competitor reactive pit stops.
    2. **Confounded Degradation:** Historical lap-time slopes mix rubber wear with fuel-correction error, track evolution, driver management, and wind/temperature shifts.
    3. **Non-Linear Fuel & Engine Modes:** Fuel consumption is modeled linearly; real teams vary fuel saving, ERS deployment, and engine modes.
    4. **Tire Cliff Calibration:** Public timing data rarely captures late-stint cliff physics cleanly; cliff thresholds use interpretable defaults.
    5. **No Track-Position Causality Claim:** Simulated time savings on historical races are analytical model estimates and do not prove a driver would have gained finishing positions.
    """
)
