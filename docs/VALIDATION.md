# PitWall — Validation & Performance Report

All results in this document were produced directly by running the automated test suite (`pytest`) and `scripts/run_validation_benchmark.py` against local cached OpenF1 historical data. No values have been fabricated or adjusted.

---

## 1. Automated Verification Suite (`pytest`)

- **Command:** `pytest --cov=src --cov-report=term -q`
- **Result:** **22 passed in 10.23s** (`0 failed`)
- **Total `src/` Line Coverage:** **84%** (1,928 statements, 311 missed)

| Module | Statements | Missed | Coverage | Key Verifications |
| :--- | :---: | :---: | :---: | :--- |
| `src/strategy_optimizer.py` | 258 | 8 | **97%** | Exact DP vs. brute-force parity (`< 1e-9 s`), 2-car undercut/overcut, heatmap/sweep |
| `src/monte_carlo.py` | 156 | 6 | **96%** | Deterministic-limit parity (`< 1e-9 s`), CRN reproducibility, convergence, quantiles |
| `src/race_simulator.py` | 243 | 17 | **93%** | Hand-calculated 6-lap total (`560.75 s`), cliff/temp scaling, SC wear reset, rules |
| `src/state.py` | 56 | 6 | **89%** | Streamlit `AppTest` startup smoke test |
| `src/validation.py` | 194 | 21 | **89%** | Retrospective vs. zero-leakage pre-race separation, LODO multi-driver validation |
| `src/tire_model.py` | 187 | 23 | **88%** | Constant baseline vs. OLS/Huber/Quad, disjoint stint-grouped splits |
| `src/data_cleaning.py` | 127 | 20 | **84%** | Disjoint filtering of Lap 1, pit, SC/VSC/Red, unknown, inaccurate, outliers |
| `src/visualizations.py` | 151 | 31 | **79%** | Valid Plotly `Figure` objects across all chart builders |
| `src/config.py` | 79 | 18 | **77%** | Circuit lookups, formatting helpers |
| `src/data_loader.py` | 477 | 161 | **66%** | Multi-race country disambiguation, SC/VSC state machine, empty/edge handling *(live FastF1 auth path untested offline)* |

---

## 2. Independent Mathematical Checks

1. **Hand-Calculated 6-Lap Race (`tests/test_race_simulator.py`):**
   - `SOFT` (L1–3, offset `-1.0 s`, linear deg `0.20 s/L`) → pit L3 (`+20.0 s`) → `HARD` (L4–6, offset `+0.5 s`, linear deg `0.05 s/L`), base `90.0 s`, fuel `0.10 s/L`:
   - Lap totals: `89.50 + 89.60 + 109.70 + 90.70 + 90.65 + 90.60 = 560.75 s` — **exact match** (`abs=1e-9`).
2. **Vectorized DP vs. Exhaustive Brute-Force (`tests/test_strategy_optimizer.py`):**
   - Evaluated on a 15-lap synthetic race with post-pit traffic windows and FIA 2-compound rule enforced across all 1-stop and 2-stop compound sequences:
   - DP optimum matched independent exhaustive enumeration to **`< 1e-9 s`**.
3. **Monte Carlo Deterministic Limit (`tests/test_monte_carlo.py`):**
   - Setting all stochastic variances and event probabilities to `0` reproduced deterministic `simulate_race()` totals (including SC and post-pit traffic) to **`< 1e-9 s`**.

---

## 3. Multi-Race Historical Validation (2024 F1 Season, OpenF1)

Each race was executed via `scripts/run_validation_benchmark.py` using leave-one-driver-out (LODO) degradation fitting (target driver's laps are excluded from tire model training).

### Race Detection, Pit Metrics & Cleaning Summary

| Grand Prix (Date) | Laps | Winner (Order) | Detected SC Laps | Wet Flag | Net Pit Loss | Lane Transit | Clean Laps Retained |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bahrain GP** (`2024-03-02`) | 57 | VER | `[]` | No | `24.32 s` | `24.75 s` | `1,024 / 1,129` (**90.7%**) |
| **Saudi Arabian GP** (`2024-03-09`) | 50 | VER | `[7, 8, 9]` | No | `21.20 s` | `22.10 s` | `815 / 902` (**90.4%**) |
| **Spanish GP** (`2024-06-23`) | 66 | VER | `[]` | No\* | `22.62 s` | `22.25 s` | `1,204 / 1,310` (**91.9%**) |
| **Canadian GP** (`2024-06-09`) | 70 | VER | `[25..29, 54..58]` | Yes | `25.64 s` | `24.70 s` | `299 / 1,272` (**23.5%** dry) |

*\*Weather log contained a rainfall flag outside active wet running; because no driver fitted Intermediate or Wet tires, the race is correctly classified as dry.*

### Tire Degradation Models vs. Constant (No-Deg) Baseline (Stint-Grouped Split)

| Grand Prix | Compound | Laps (Stints) | Recommended | Raw Slope | Constant Baseline MAE | Rec. Test MAE | CV MAE | Test $R^2$ |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Bahrain** | SOFT | 293 (25) | Huber Robust | `+0.1057 s/L` | `0.5732 s` | **`0.4973 s`** | `0.4079 s` | `0.1458` |
| **Bahrain** | HARD | 731 (37) | Huber Robust | `+0.0934 s/L` | `0.6578 s` | **`0.4245 s`** | `0.4447 s` | `0.5250` |
| **Saudi Arabia** | SOFT | 55 (6) | Huber Robust | `+0.0826 s/L` | `1.1497 s` | **`1.0238 s`** | `0.4552 s` | `-1.0029` |
| **Saudi Arabia** | MEDIUM | 191 (17) | Linear OLS | `-0.0228 s/L` | `0.4986 s` | **`0.4204 s`** | `0.7035 s` | `0.0401` |
| **Saudi Arabia** | HARD | 569 (15) | Linear OLS | `-0.0232 s/L` | `0.7245 s` | **`0.7058 s`** | `0.8066 s` | `0.0859` |
| **Spain** | SOFT | 458 (30) | Linear OLS | `+0.0867 s/L` | `0.6132 s` | **`0.4685 s`** | `0.5801 s` | `0.3859` |
| **Spain** | MEDIUM | 401 (19) | Linear OLS | `+0.0774 s/L` | `0.5658 s` | **`0.4308 s`** | `0.4709 s` | `0.3938` |
| **Spain** | HARD | 345 (13) | Linear OLS | `+0.0746 s/L` | `0.9352 s` | **`0.8464 s`** | `0.8048 s` | `-0.2123` |

*Diagnostic notes:* Negative raw slopes in low-degradation Jeddah occur when track evolution and fuel-correction error outweigh rubber wear over a stint. Simulator export clamps non-physical negative wear rates while preserving raw fitted values for transparency.

### Leave-One-Driver-Out Race Replay Validation (Top 5 Finishers)

| Grand Prix | Driver | Actual Strategy | Clean Lap MAE | Clean Lap RMSE | Actual Time | Sim Time | Total Error |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Bahrain** | VER | `S-H-S (L17,37)` | `0.325 s` | `0.560 s` | `5505.22 s` | `5501.34 s` | `+3.87 s` |
| **Bahrain** | PER | `S-H-S (L12,36)` | `0.245 s` | `0.335 s` | `5527.68 s` | `5529.37 s` | `-1.69 s` |
| **Bahrain** | SAI | `S-H-H (L14,35)` | `0.199 s` | `0.276 s` | `5530.27 s` | `5533.46 s` | `-3.19 s` |
| **Bahrain** | LEC | `S-H-H (L11,34)` | `0.270 s` | `0.410 s` | `5544.82 s` | `5547.55 s` | `-2.73 s` |
| **Bahrain** | RUS | `S-H-H (L11,31)` | `0.292 s` | `0.410 s` | `5551.98 s` | `5557.30 s` | `-5.32 s` |
| **Saudi Arabia** | VER | `M-H (L7)` | `0.368 s` | `0.557 s` | `4843.60 s` | `4858.48 s` | `-14.88 s` |
| **Saudi Arabia** | PER | `M-H (L7)` | `0.345 s` | `0.518 s` | `4852.35 s` | `4865.69 s` | `-13.34 s` |
| **Saudi Arabia** | LEC | `M-H (L7)` | `0.272 s` | `0.421 s` | `4862.29 s` | `4885.11 s` | `-22.82 s` |
| **Saudi Arabia** | PIA | `M-H (L7)` | `0.307 s` | `0.497 s` | `4875.65 s` | `4885.20 s` | `-9.55 s` |
| **Saudi Arabia** | ALO | `M-H (L7)` | `0.301 s` | `0.496 s` | `4879.41 s` | `4888.49 s` | `-9.07 s` |
| **Spain** | VER | `S-M-S (L17,44)` | `0.195 s` | `0.304 s` | `5300.68 s` | `5306.67 s` | `-6.00 s` |
| **Spain** | NOR | `S-M-S (L23,47)` | `0.454 s` | `0.556 s` | `5302.91 s` | `5302.41 s` | `+0.49 s` |
| **Spain** | HAM | `S-M-S (L16,43)` | `0.418 s` | `0.640 s` | `5318.47 s` | `5326.31 s` | `-7.84 s` |
| **Spain** | RUS | `S-M-H (L15,36)` | `0.338 s` | `0.486 s` | `5323.02 s` | `5322.96 s` | `+0.06 s` |
| **Spain** | LEC | `S-M-S (L24,47)` | `0.293 s` | `0.385 s` | `5323.37 s` | `5328.40 s` | `-5.03 s` |

- **Bahrain GP summary:** Mean Clean Lap MAE **`0.266 s`**, Mean `|Total Error|` **`3.36 s`** (`0.06%`).
- **Saudi Arabian GP summary:** Mean Clean Lap MAE **`0.319 s`**, Mean `|Total Error|` **`13.93 s`** (`0.29%`).
- **Spanish GP summary:** Mean Clean Lap MAE **`0.340 s`**, Mean `|Total Error|` **`3.88 s`** (`0.07%`).
- **Audit improvement note:** Fixing `estimate_driver_zero_fuel_base_pace()` to subtract track evolution and temperature-scaled degradation identically to `simulate_race()` reduced Bahrain GP mean clean-lap MAE from **`0.427 s` → `0.266 s`** and mean `|Total Error|` from **`17.35 s` → `3.36 s`**. Adding observed SC pace calibration to retrospective replay reduced Saudi Arabian GP mean `|Total Error|` from **`96.21 s` → `13.93 s`**.

---

## 4. Monte Carlo Convergence (2024 Bahrain GP, Seed=42, CRN)

| Trials | Strategy | Mean (s) | Std Dev (s) | Fastest Prob (%) |
| :---: | :--- | :---: | :---: | :---: |
| 200 | 1-Stop `H-M (L28)` | `5560.72` | `40.02` | `63.5%` |
| 500 | 1-Stop `H-M (L28)` | `5564.67` | `37.06` | `54.8%` |
| 1,000 | 1-Stop `H-M (L28)` | `5563.04` | `38.79` | `63.7%` |
| 2,500 | 1-Stop `H-M (L28)` | `5563.32` | `38.28` | `59.7%` |
| 200 | 2-Stop `M-M-H (L20,40)` | `5562.68` | `39.36` | `36.0%` |
| 500 | 2-Stop `M-M-H (L20,40)` | `5564.96` | `36.41` | `43.8%` |
| 1,000 | 2-Stop `M-M-H (L20,40)` | `5564.54` | `37.78` | `35.1%` |
| 2,500 | 2-Stop `M-M-H (L20,40)` | `5564.72` | `37.60` | `38.7%` |

---

## 5. Measured Performance Benchmarks

| Operation | Dataset | Measured Runtime |
| :--- | :--- | :---: |
| Cached OpenF1 load | 2024 Bahrain GP (1,129 laps) | `251.3 ms` |
| Data cleaning & normalization | 2024 Bahrain GP | `71.1 ms` |
| Tire degradation modeling (4 models × CV) | 2024 Bahrain GP | `207.5 ms` |
| **DP Optimizer (Before Vectorization)** | Bahrain (57L, 714,592 combos) | `210.0 ms` |
| **DP Optimizer (After NumPy Vectorization)** | Bahrain (57L, 714,592 combos) | **`98.4–104.4 ms`** (~2× faster) |
| DP Optimizer (Vectorized) | Spain (66L, 1,323,094 combos) | `186.2 ms` |
| Monte Carlo CRN | 1,000 trials (3 strategies) | `18.9 ms` |
| Monte Carlo CRN | 5,000 trials (3 strategies) | `90.4 ms` |
