# PitWall — Technical Methodology Specification

> **Disclaimer:** PitWall is an independent educational and analytical motorsport engineering tool. It does not reproduce proprietary Formula 1 team strategy models. Historical data loaded via FastF1/OpenF1 is strictly separated from simulated predictions, estimated parameters, and offline synthetic demonstration datasets.

---

## 1. System Architecture

PitWall follows a modular separation between data ingestion, cleaning, statistical modeling, deterministic simulation, optimization, stochastic evaluation, validation, and visualization:

```text
FastF1 / OpenF1 APIs (+ Local Cache)
              │
              ▼
    src/data_loader.py          ── Standardized RaceSessionData
              │
              ▼
    src/data_cleaning.py        ── Auditable filtering + Fuel correction + Stint-relative delta
              │
              ▼
    src/tire_model.py           ── Linear OLS / Huber / Quadratic (Stint-grouped CV)
              │
              ▼
    src/race_simulator.py       ── Exact lap-by-lap physics engine + rule validator
        │          │          │
        ▼          ▼          ▼
strategy_optimizer monte_carlo validation
 (Exact DP)          (CRN)      (Retro vs Pre-Race)
        │          │          │
        └──────────┼──────────┘
                   ▼
         src/visualizations.py  ── Dark motorsport Plotly charts
                   │
                   ▼
         app.py + pages/        ── 7-page Streamlit engineering UI (Port 8502)
```

---

## 2. Lap-by-Lap Race Simulation Model

For each race lap $l \in \{1, \dots, N\}$ within a stint on tire compound $c \in \{\text{SOFT}, \text{MEDIUM}, \text{HARD}, \text{INTERMEDIATE}, \text{WET}\}$ with effective tire age $a_l \ge 1$ and asphalt temperature $T$:

$$
t_{\text{lap}}(l) = t_{\text{base}} + \Delta_c + D_c(a_l, T) + f(l) + e(l) + \tau(l) + w(c, \text{cond}_l) + s(\text{status}_l) + p(l)
$$

### Term Definitions

1. **Zero-Fuel Reference Pace ($t_{\text{base}}$):** Baseline lap time on fresh Medium tires with zero remaining fuel.
2. **Compound Pace Offset ($\Delta_c$):** Relative fresh-tire speed offset vs. Medium ($\Delta_S < 0 < \Delta_H$).
3. **Tire Degradation ($D_c(a_l, T)$):**
   $$
   \phi(T) = \mathrm{clip}\!\left(1 + \kappa_T (T - T_{\text{ref}}),\ 0.70,\ 1.40\right)
   $$
   $$
   D_c(a, T) = \sigma_{\text{circuit}} \cdot \phi(T) \cdot \left[ \alpha_c (a - 1) + \beta_c (a - 1)^2 + \gamma_c \max(0, a - a_{\text{cliff}, c})^{1.5} \right]
   $$
   - $\alpha_c$: linear wear slope ($\text{s/lap}$)
   - $\beta_c$: quadratic degradation curvature ($\text{s/lap}^2$)
   - $\gamma_c, a_{\text{cliff}, c}$: thermal/wear cliff acceleration term
4. **Fuel Burn Penalty ($f(l)$):** Linear approximation $f(l) = k_{\text{fuel}} \cdot (N - l)$, reflecting lighter car mass as fuel burns off.
5. **Track Evolution ($e(l)$):** $e(l) = k_{\text{evo}} \cdot (l - 1)$, typically negative to represent rubbering-in grip gains.
6. **Post-Pit Dirty-Air Traffic ($\tau(l)$):** Constant penalty applied during the first $w$ green-flag laps after exiting the pit lane.
7. **Weather / Compound Mismatch ($w(c, \text{cond}_l)$):** Discrete penalty table penalizing slicks on damp/wet tracks and wets/inters on dry tracks.
8. **Neutralization Pace & Wear ($s(\text{status}_l)$):**
   - Full Safety Car (SC): adds slowdown penalty $s_{\text{SC}}$ and reduces tire age increment to $0.20\text{ laps/lap}$.
   - Virtual Safety Car (VSC): adds slowdown penalty $s_{\text{VSC}}$ and reduces tire age increment to $0.35\text{ laps/lap}$.
9. **Pit-Lane Time Loss ($p(l)$):** Reduced under SC/VSC relative to green-flag racing because the pack travels slower while the pit-lane speed limit remains constant.

### Rule & Feasibility Validation

`validate_strategy()` enforces:
- Strict contiguous lap coverage ($1 \dots N$) with no gaps or overlaps.
- Valid pit-stop laps ($1 \le p_i < N$, strictly increasing).
- Minimum stint lengths ($L_k \ge L_{\min}$).
- FIA dry-race regulation: at least 2 distinct dry slick compounds when no wet conditions/tires apply.
- Optional tire set allocation caps per compound.

---

## 3. Exact Dynamic Programming Strategy Optimizer

### Problem Formulation

Given a fixed feasible compound sequence $(c_1, \dots, c_m)$ with $m$ stints ($m - 1$ pit stops), tire age resets to $1$ on pit exit. Therefore total race time decomposes additively across stints and pit transitions, exhibiting **optimal substructure**:

$$
dp[k][j] = \min_{i \in [k L_{\min},\, j - L_{\min}]} \Big( dp[k-1][i] + \mathrm{pit\_trans}(i) + \mathrm{stint\_cost}(c_k, i+1, j) \Big)
$$

where:
- $\mathrm{stint\_cost}(c, i, j)$ is the exact sum of lap times for running fresh compound $c$ from lap $i$ through lap $j$ (excluding pit loss and post-pit traffic).
- $\mathrm{pit\_trans}(i)$ is the pit-lane time loss on lap $i$ plus the post-pit traffic window applied to laps $[i+1, \min(N, i+w)]$ under green flag.

### Complexity Comparison

Let $N$ be race laps, $|C|$ be compounds, $M$ be max pit stops, and $|S|$ be valid compound sequences obeying FIA and allocation rules:

| Method | Time Complexity | Guarantee | Typical 57-Lap, 3-Stop Effort |
| :--- | :--- | :--- | :--- |
| Brute-Force Pit-Lap Search | $O(|S| \cdot N^M)$ | Exact | Millions of evaluations |
| **Dynamic Programming (PitWall)** | $O(|C| \cdot N^2 + |S| \cdot M \cdot N^2)$ | **Exact** | Milliseconds |

Correctness is verified in `tests/test_strategy_optimizer.py` by asserting exact numerical parity ($< 10^{-9}\text{ s}$) against an independent brute-force enumerator on a 15-lap race with traffic and 2-compound rules.

---

## 4. Tire Degradation Modeling & Leakage Prevention

### Data Cleaning Pipeline (`src/data_cleaning.py`)

Exclusions are applied sequentially so every count in the audit table is disjoint:
1. Missing / non-positive lap times
2. Missing / `'UNKNOWN'` tire compound or invalid tire age
3. Optional dry-only filter
4. Lap 1 (standing start & pack congestion)
5. Pit-in and pit-out laps
6. SC (`'4'`), Red Flag (`'5'`), and VSC (`'6'`, `'7'`) track-status laps
7. FastF1 inaccurate timing flag (`IsAccurate == False`)
8. Extreme outliers (`> 107%` or `< 90%` of per-compound fuel-corrected median)

### Fuel Correction & Stint-Relative Normalization

Each clean lap is adjusted for remaining fuel mass:
$$
t_{\text{fc}}(l) = t_{\text{obs}}(l) - k_{\text{fuel}} \cdot (N - l)
$$
Because faster cars run uniformly faster laps than midfield cars, raw regression on $t_{\text{fc}}$ mixes car pace with tire wear. PitWall subtracts each driver-stint's opening clean-lap median to isolate wear progression:
$$
\Delta_{\text{stint}}(l) = t_{\text{fc}}(l) - \mathrm{median}\big(t_{\text{fc}}(\text{first } b \text{ clean laps of stint})\big)
$$

### Leakage-Free Validation (`src/tire_model.py`)

- When a compound has $\ge 4$ stints: `GroupShuffleSplit` (75/25 by `StintGroup = Driver_Stint`) plus up to 5-fold `GroupKFold` CV.
- When 2–3 stints exist: Leave-One-Stint-Out (`LeaveOneGroupOut`).
- When only 1 stint exists: chronological 70/30 fallback with an explicit low-sample warning.
- Models compared: **Constant (No Deg)** baseline (`DummyRegressor`), **Linear OLS**, **Huber Robust**, and **Degree-2 Polynomial** (`MAE`, `RMSE`, $R^2$, `CV MAE`).
- Unrun compounds lacking sufficient clean stints in a session retain documented physical prior defaults and are flagged transparently in the UI.

### Pit-Stop Metric Definitions

PitWall strictly distinguishes three separate timing quantities:
- **Net Pit-Stop Time Loss (`net_pit_loss_green_s`):** Total racing time lost on the pit-in and pit-out laps relative to median clean green-flag racing pace (used in simulation).
- **Pit-Lane Transit Time (`median_lane_transit_s`):** Pit-entry to pit-exit elapsed duration reported by OpenF1 (`lane_duration` / `pit_duration`).
- **Stationary Stop Duration (`median_stationary_stop_s`):** Wheel-change stationary duration only (`stop_duration`), reported when available and left `None` when absent.

### Simplified Two-Car Undercut / Overcut Approximation

`analyze_undercut_overcut()` models a rival pitting on the baseline lap while Car A starts `initial_gap_behind_rival_s` seconds behind and shifts its stop earlier (undercut) or later (overcut), reporting post-cycle gap (`max(base_pit, new_pit) + 2`) and end-of-race delta. Dynamic dirty-air following loss, defensive lines, and overtaking difficulty are **not** modeled.

---

## 5. Monte Carlo Simulation (Common Random Numbers)

In each trial $r \in \{1, \dots, R\}$ drawn from `np.random.default_rng(seed)`:
- Shared **race-level** Safety Car / VSC masks, ambient lap-time noise $\mathcal{N}(0, \sigma_{\text{lap}}^2)$, and circuit degradation multiplier $\mathrm{clip}(\mathcal{N}(1, \sigma_{\text{deg}}^2), 0.45, 1.85)$ are applied identically to every competing strategy (**Common Random Numbers, CRN**).
- Each pit stop samples execution noise $\mathcal{N}(0, \sigma_{\text{pit}}^2)$, a Bernoulli slow-stop tail delay, and a Bernoulli post-pit traffic penalty under green flag.

CRN sharply lowers the variance of pairwise time differences and fastest-strategy share estimates while guaranteeing bit-for-bit reproducibility for any chosen random seed. When all stochastic standard deviations and event probabilities are set to `0`, the Monte Carlo engine reproduces the deterministic `simulate_race()` totals (including SC/VSC windows and baseline post-pit traffic) to `< 1e-9 s`.

`'Fastest Prob (%)'` reflects the simulated fraction of trials where a strategy achieves the lowest total modeled race time among the compared candidates—it is **not** an actual Formula 1 Grand Prix win probability.

---

## 6. Historical Validation Modes

- **Retrospective Replay:** Replays a driver's actual stints with observed SC/VSC windows and median-calibrated clean-lap pace. Used to inspect lap-by-lap simulator fidelity.
- **Pre-Race Predictive Mode:** Strips all observed SC/VSC events and prohibits target-driver pace fitting — demonstrating strict separation of future race information from pre-race strategy planning.
- **Multi-Driver Leave-One-Driver-Out Validation:** For each full-distance finisher, degradation parameters are fitted strictly on all *other* drivers before evaluating that driver's race.

---

## 7. Known Limitations

- Single-car simulation without dynamic multi-agent overtaking, DRS trains, or competitor pit-reaction game theory.
- Linear fuel-consumption assumption (ignores lift-and-coast, engine modes, and ERS deployment cycles).
- Empirical degradation slopes remain partially confounded with residual fuel-model error, track evolution, wind, and driver management.
- Tire cliff parameters use physically motivated defaults rather than destructive rig/wear sensor data.
- Historical "what-if" time savings do not constitute causal proof of a higher finishing position.
