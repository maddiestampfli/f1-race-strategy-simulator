# PitWall — System Architecture

This document describes the modular design, data contracts, caching strategy, and integrity boundaries of **PitWall**.

---

## 1. High-Level Architecture

```mermaid
flowchart TD
    subgraph External["External Historical Data Sources"]
        F1["FastF1\n(Optional F1 Auth for v3.10+ Live Timing)"]
        O1["OpenF1 REST API\n(Public, Zero-Auth, 2023+)"]
    end

    subgraph Cache["Persistent Local Caches (Gitignored)"]
        CF["data/cache/fastf1/"]
        CO["data/cache/openf1/"]
    end

    subgraph Core["src/ — Pure Analytics & Simulation Modules"]
        CFG["config.py\nCircuit profiles, compound defaults, theme"]
        DL["data_loader.py\nFastF1/OpenF1 + SC state machine + Demo"]
        DC["data_cleaning.py\nSequential filtering + fuel & stint normalization"]
        TM["tire_model.py\nConstant / OLS / Huber / Quad · Stint-grouped CV"]
        RS["race_simulator.py\nLap-by-lap engine + rule validator"]
        SO["strategy_optimizer.py\nVectorized DP + heatmap + 2-car undercut"]
        MC["monte_carlo.py\nVectorized CRN + sensitivity + convergence"]
        VA["validation.py\nRetrospective vs. pre-race + LODO validation"]
        VZ["visualizations.py\nReusable Plotly dark-theme chart builders"]
    end

    subgraph UI["Streamlit Engineering Dashboard (Port 8502)"]
        ST["state.py\nSession state & @st.cache_data wrappers"]
        APP["app.py + pages/ (7 Engineering Pages)"]
    end

    F1 --> CF --> DL
    O1 --> CO --> DL
    DL --> DC --> TM
    TM --> RS
    RS --> SO
    RS --> MC
    RS --> VA
    SO --> VZ
    MC --> VZ
    VA --> VZ
    TM --> VZ
    ST --> APP
    VZ --> APP
```

---

## 2. Separation of Concerns

| Module | Responsibility | UI Imports? |
| :--- | :--- | :---: |
| `src/config.py` | Physical defaults, 24 circuit profiles (`openf1_keywords`), colors, formatters | No |
| `src/data_loader.py` | FastF1/OpenF1 ingestion, multi-race disambiguation, SC/VSC/Red Flag state machine, pit-metric extraction, synthetic demo fixture | No |
| `src/data_cleaning.py` | Disjoint lap-filtering pipeline with audit report, fuel correction, stint-relative deltas | No |
| `src/tire_model.py` | Zero-deg baseline + OLS/Huber/Quadratic fitting, stint-grouped splitting & CV | No |
| `src/race_simulator.py` | Pure dataclasses, FIA/allocation validator, deterministic lap-by-lap simulator | No |
| `src/strategy_optimizer.py` | Precomputed cost matrices, vectorized exact DP solver, 1-stop sweep, 2-stop heatmap, simplified 2-car undercut/overcut | No |
| `src/monte_carlo.py` | Vectorized CRN simulator, deterministic-limit parity, convergence check, sensitivity tornado | No |
| `src/validation.py` | Actual strategy extraction, retrospective vs. pre-race modes, LODO multi-driver validation | No |
| `src/visualizations.py` | Consistent dark-theme Plotly figure builders | No |
| `src/state.py` | Streamlit session initialization, `@st.cache_data` memoization, source badges | Yes |
| `app.py` / `pages/` | 7-page interactive dashboard UI & CSV/JSON export controls | Yes |

Because all math, data, modeling, and visualization modules are decoupled from Streamlit, they can be imported directly by automated tests (`pytest`), batch validation scripts (`scripts/run_validation_benchmark.py`), or external notebooks.

---

## 3. Core Data Contracts

- **`RaceSessionData`**: Standardized session schema carrying `source` (`fastf1_live`, `fastf1_cached`, `openf1`, `synthetic_demo`), `race_date`, `total_laps`, standardized `laps_df`, `weather_summary`, `drivers`, `safety_car_laps`, `vsc_laps`, `red_flag_laps`, `pit_loss_estimate_s`, `pit_metrics` (explicitly separating net pit loss, pit-lane transit duration, and stationary stop duration), `is_wet_race`, and `warnings`.
- **`SimulationConfig`**: Immutable frozen dataclass guaranteeing safe hashing for `@st.cache_data` and reproducible simulations.
- **`StrategyPlan`**: Ordered contiguous tuple of `StintPlan` objects covering laps `1..total_laps`.

---

## 4. Data-Integrity & Caching Strategy

1. **TLS Security:** Uses `truststore.inject_into_ssl()` when installed to validate HTTPS connections against the OS native root certificate store rather than disabling TLS verification.
2. **Multi-Race Country Disambiguation:** `match_openf1_session_from_list()` matches unique circuit/location keywords (`Imola` vs. `Monza`, `Miami` vs. `Austin` vs. `Las Vegas`) before ever falling back to `country_name`.
3. **Persistent Local Caches:** Schedules and OpenF1 race payloads cache under `data/cache/openf1/`; FastF1 caches under `data/cache/fastf1/`. Both directories are excluded from Git and Docker build contexts.
4. **No Silent Fabrication:** Synthetic demonstration fixtures live exclusively inside `generate_synthetic_demo_session()` and carry `source="synthetic_demo"`, triggering amber warning banners on every dashboard page. Missing historical fields (such as OpenF1 `stop_duration` when unreported) remain `None`/`NaN`.
5. **UI Memoization:** `cached_optimize_strategies()` uses `@st.cache_data` keyed on immutable dataclasses so unrelated UI toggles do not trigger redundant DP solves.
