# PitWall — Formula 1 Race Strategy Simulator

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-E10600?logo=streamlit&logoColor=white)](https://pitwall-f1-strategy.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12%2B%20%7C%203.14-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?logo=plotly&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-22%20Passing%20(84%25%20cov)-22C55E?logo=pytest&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**[Launch Live PitWall App →](https://pitwall-f1-strategy.streamlit.app/)**

> **Independent Educational & Analytical Tool:** PitWall does not reproduce proprietary Formula 1 team strategy software and is not affiliated with Formula 1, the FIA, or any constructor. Historical race data loaded from FastF1/OpenF1 is strictly separated from simulated outcomes, estimated parameters, and offline synthetic fixtures.

---

## Project Overview

**PitWall** is a modular Formula 1 race strategy simulator and decision-support application designed to evaluate pit-stop strategies under realistic motorsport constraints. It addresses the core race-strategy optimization problem: **given compound pace offsets, tire degradation, fuel burn, pit-lane loss, track conditions, and uncertainty, which feasible sequence of stints and pit laps minimizes expected race time—and how robust is it to disruption?**

### Key Features

- **Dual Historical Data Integration (`FastF1` + `OpenF1`):**
  - Supports Season, Grand Prix, Session (`R` / `S`), Team filter, and Driver selection with persistent local caching (`data/cache/fastf1/`, `data/cache/openf1/`).
  - Automatic zero-auth **OpenF1 API** fallback when FastF1 v3.10+ live timing requires F1 account credentials.
  - Circuit-keyword matching disambiguates multi-race countries (Imola vs. Monza; Miami vs. Austin vs. Las Vegas).
  - Chronological state-machine parser accurately extracts multi-lap Safety Car, VSC, and Red Flag periods.
  - Distinct pit metrics separate **Net Pit Loss** (used in simulation), **Pit-Lane Transit Time**, and **Stationary Stop Duration**.
  - Explicitly labeled offline **Synthetic Demo Mode** is isolated from historical records.
- **Physics-Based Lap-by-Lap Simulation Engine:**
  - Models baseline pace, compound offset, linear + quadratic + cliff tire degradation, track-temperature scaling, fuel burn, track evolution, post-pit dirty-air traffic, weather/compound mismatch penalties, and SC/VSC pace + reduced wear (`0.20×` SC, `0.35×` VSC).
  - Enforces contiguous lap coverage, pit-lap ordering, min stint lengths, FIA 2-compound dry-race rule, and tire set allocations.
- **Vectorized Exact Dynamic Programming Optimizer:**
  - Solves 1-, 2-, and 3-stop strategy optimization globally via Bellman optimality in $O(|C|\cdot N^2 + |S|\cdot M\cdot N^2)$ instead of $O(|S|\cdot N^M)$ brute force.
  - Includes Top 5 ranked strategies with rationale, optional **Observed Compounds Only** filter, 2-stop pit-window heatmap, 1-stop sweep, simplified two-car undercut/overcut analyzer, and CSV/JSON export.
- **Empirical Tire Degradation Modeling (Zero Leakage):**
  - Sequential disjoint cleaning audit removes Lap 1, pit-in/out, SC/VSC/Red, unknown compounds, inaccurate flags, and outliers.
  - Compares **Constant (No Deg)** baseline, **Linear OLS**, **Huber Robust**, and **Quadratic Polynomial** models using strict `StintGroup` (`Driver_Stint`) splits and cross-validation.
- **Monte Carlo Simulation & Sensitivity Analysis:**
  - Vectorized NumPy engine using **Common Random Numbers (CRN)**, configurable seed, deterministic-limit parity (`< 1e-9 s`), and trial-count convergence check.
  - Reports Mean, Median, Std Dev, P5/P25/P75/P95 percentiles, **Fastest-Strategy Share (%)**, Mean Regret, and Tornado sensitivity charts.
- **Historical Comparison & Multi-Driver Validation:**
  - Toggle between **Retrospective Replay** (with observed SC/VSC & pace calibration) and **Pre-Race Predictive Mode (Zero Future Leakage)**.
  - Leave-one-driver-out validation across full-distance finishers.
- **7-Page Motorsport Engineering Dashboard (`port 8502`):**
  1. **Overview** · 2. **Strategy Simulator** · 3. **Strategy Optimizer** · 4. **Tire Analytics** · 5. **Monte Carlo Analysis** · 6. **Historical Comparison** · 7. **Methodology**

---

## System Architecture

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for full module boundaries and data contracts.

```mermaid
flowchart TD
    A["FastF1 / OpenF1 APIs (+ Local Cache)"] --> B["src/data_loader.py"]
    D["Synthetic Demo Fixture (Offline)"] --> B
    B --> C["src/data_cleaning.py"]
    C --> E["src/tire_model.py"]
    E --> F["src/race_simulator.py"]
    F --> G["src/strategy_optimizer.py\n(Vectorized Exact DP)"]
    F --> H["src/monte_carlo.py\n(Vectorized CRN)"]
    F --> I["src/validation.py\n(Retrospective vs. Pre-Race)"]
    G --> J["src/visualizations.py (Plotly)"]
    H --> J
    I --> J
    E --> J
    J --> K["app.py + pages/ (Streamlit · Port 8502)"]
```

---

## Installation & Execution

```powershell
git clone <your-repo-url> f1-race-strategy-simulator
cd f1-race-strategy-simulator

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### Run locally (Port 8502)

```powershell
streamlit run app.py --server.port 8502
```

Open **`http://localhost:8502`** (use `--server.port 8502` locally so PitWall never conflicts with another Streamlit app on `8501`; `.streamlit/config.toml` leaves the port unset for cloud deployment compatibility).

### Run via Docker

```bash
docker build -t pitwall-strategy-sim .
docker run --rm -p 8502:8502 pitwall-strategy-sim
```

### Run tests & coverage

```powershell
pip install -r requirements-dev.txt
pytest --cov=src --cov-report=term -v
```

### Reproduce 4-race historical validation & benchmarks

```powershell
python scripts/run_validation_benchmark.py
```

---

## Verified Results Summary

Full details, equations, and convergence tables are documented in **[docs/VALIDATION.md](docs/VALIDATION.md)** and **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**.

- **Automated Tests:** **`22 passed in 10.23s`** (`84%` total `src/` line coverage; `strategy_optimizer.py` 97%, `monte_carlo.py` 96%, `race_simulator.py` 93%).
- **Exact Math & DP Parity:** Hand-calculated 6-lap total (`560.75 s`), vectorized DP vs. brute-force (`< 1e-9 s`), and Monte Carlo deterministic limit (`< 1e-9 s`) all pass.
- **Performance Benchmarks:**
  - Vectorized DP (2024 Bahrain GP, 714,592 combinations): **`98.4–104.4 ms`** (improved from `210.0 ms`, ~2× speedup).
  - Vectorized DP (2024 Spanish GP, 1,323,094 combinations): **`186.2 ms`**.
  - Monte Carlo CRN: **`18.9 ms`** (1,000 trials) / **`90.4 ms`** (5,000 trials).
- **4-Race 2024 F1 Historical Validation (Leave-One-Driver-Out, Top 5 Finishers):**

| Grand Prix | Detected SC Laps | Mean Clean Lap MAE | Mean `\|Total Error\|` |
| :--- | :---: | :---: | :---: |
| **Bahrain GP** (high-deg dry) | `[]` | **`0.266 s`** | **`3.36 s`** (`0.06%`) |
| **Saudi Arabian GP** (low-deg street, SC) | `[7, 8, 9]` | **`0.319 s`** | **`13.93 s`** (`0.29%`) |
| **Spanish GP** (multi-compound S/M/H) | `[]` | **`0.340 s`** | **`3.88 s`** (`0.07%`) |
| **Canadian GP** (wet/changeable, 2 SCs) | `[25..29, 54..58]` | *Dry LODO skipped (wet race)* | — |

---

## Application Screenshot

![PitWall Historical Comparison — 2024 Bahrain Grand Prix](docs/screenshots/historical_comparison.png)

*Live capture from `http://localhost:8502` showing historical OpenF1 2024 Bahrain GP data (`S-H-S` vs. retrospective simulation replay).*

---

## Known Limitations

- Single-car pace model (no dynamic multi-car overtaking, DRS trains, or reactive rival pit stops).
- Simplified two-car undercut/overcut uses clear-air pace approximations without dirty-air following loss or defensive track positioning.
- Empirical wear slopes remain confounded by residual fuel error, track evolution, wind, and driver management (e.g., negative raw slopes on low-deg Jeddah).
- Unrun compounds (e.g., Medium at 2024 Bahrain) fall back to physical prior defaults unless restricted via the **Observed Compounds Only** option.
- Historical "what-if" time deltas do not prove a driver would have gained finishing positions.
- FastF1 live timing requires F1 account credentials in v3.10+; without credentials, PitWall falls back to OpenF1 (2023+ seasons).

---

## Future Improvements

- Multi-car discrete-event race simulator with gap-dependent overtaking thresholds.
- Hierarchical Bayesian tire degradation priors pooled across historical seasons and circuits.
- Lap-dependent Safety Car / VSC hazard-rate modeling.
- Optional live timing adapter for rolling in-race strategy updates.

---

## Data Sources, Attribution & Licensing

- **Historical Data:** [FastF1](https://docs.fastf1.dev/) and [OpenF1](https://openf1.org/) (community open-access Formula 1 timing APIs). Downloaded race caches are excluded from version control and are **not** redistributed inside this repository.
- **Development Disclosure:** This project was built and audited with AI-assisted software engineering tools; all mathematical tests, historical validation metrics, and benchmarks were verified directly by execution.
- **License:** MIT License — see [LICENSE](LICENSE).

---

## Documentation Index

- **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** — Mathematical equations, DP formulation, pit-metric definitions, and leakage prevention
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Module design, data contracts, caching, and data-integrity boundaries
- **[docs/VALIDATION.md](docs/VALIDATION.md)** — Automated test coverage, 4-race historical validation, convergence, and benchmarks
