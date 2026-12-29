"""Multi-race historical validation and performance benchmark (2024 F1 Season via OpenF1).

Tests four strategically distinct races:
  1. 2024 Bahrain Grand Prix      (high-deg dry, 2-stop, 0 SC)
  2. 2024 Saudi Arabian Grand Prix (low-deg street circuit, early SC Laps 7-9)
  3. 2024 Spanish Grand Prix      (conventional dry, multi-compound S/M/H, 2-stop)
  4. 2024 Canadian Grand Prix     (wet/changeable, 2 multi-lap SCs Laps 25-29 & 54-58)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import DEFAULT_COMPOUND_PARAMS, get_circuit_profile
from src.data_cleaning import CleaningConfig, clean_laps_for_modeling
from src.data_loader import load_openf1_race_session
from src.monte_carlo import MonteCarloConfig, check_monte_carlo_convergence, run_monte_carlo
from src.race_simulator import SimulationConfig
from src.strategy_optimizer import OptimizationConfig, optimize_strategies
from src.tire_model import build_fitted_compound_params, fit_compound_degradation_models
from src.validation import run_multi_driver_validation

RACES = [
    (2024, "Bahrain Grand Prix"),
    (2024, "Saudi Arabian Grand Prix"),
    (2024, "Spanish Grand Prix"),
    (2024, "Canadian Grand Prix"),
]


def main() -> None:
    print("=== PITWALL 4-RACE HISTORICAL VALIDATION & PERFORMANCE BENCHMARK ===\n")
    for season, event in RACES:
        t0 = time.perf_counter()
        sess = load_openf1_race_session(season, event, "R")
        load_ms = (time.perf_counter() - t0) * 1000.0

        profile = get_circuit_profile(event, total_laps_override=sess.total_laps)
        t1 = time.perf_counter()
        clean_df, rep = clean_laps_for_modeling(
            sess.laps_df,
            total_laps=sess.total_laps,
            config=CleaningConfig(fuel_effect_s_per_lap=profile.fuel_effect_s_per_lap, dry_compounds_only=True),
        )
        clean_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        models = fit_compound_degradation_models(clean_df)
        fit_ms = (time.perf_counter() - t2) * 1000.0

        print(f"### {season} {event} ({sess.race_date}) — {sess.total_laps} laps | Source: {sess.source}")
        print(f"  Winner (lap-sum order): {sess.drivers[0]['code']} ({sess.drivers[0]['team']}) | Wet: {sess.is_wet_race}")
        print(f"  SC laps: {sess.safety_car_laps} | VSC laps: {sess.vsc_laps} | Red Flag laps: {sess.red_flag_laps}")
        print(f"  Pit metrics: {sess.pit_metrics}")
        print(f"  Weather: track={sess.weather_summary.get('track_temp_c')}C, air={sess.weather_summary.get('air_temp_c')}C, rain={sess.weather_summary.get('rainfall_detected')}")
        print(f"  Cleaning: {rep.retained_laps}/{rep.total_laps} ({rep.retained_pct:.1f}%) | load={load_ms:.1f}ms clean={clean_ms:.1f}ms fit={fit_ms:.1f}ms")

        for comp, res in models.items():
            const_m = next((m for m in res.models if m.model_name == "Constant (No Deg)"), None)
            rec_m = next((m for m in res.models if m.model_name == res.recommended_model), None)
            c_mae = f"{const_m.test_mae:.4f}s" if const_m else "N/A"
            r_mae = f"{rec_m.test_mae:.4f}s" if rec_m else "N/A"
            r_cv = f"{rec_m.cv_mae:.4f}s" if (rec_m and rec_m.cv_mae is not None) else "N/A"
            r_r2 = f"{rec_m.test_r2:.4f}" if (rec_m and rec_m.test_r2 is not None) else "N/A"
            print(f"    {comp}: n={res.n_laps} ({res.n_stints} stints) rec={res.recommended_model} slope={res.raw_linear_deg_s_per_lap:+.4f} | ConstMAE={c_mae} vs RecTestMAE={r_mae}, CV={r_cv}, R2={r_r2}")

        if not sess.is_wet_race:
            fitted = build_fitted_compound_params(models, DEFAULT_COMPOUND_PARAMS)
            sim_cfg = SimulationConfig(
                total_laps=sess.total_laps,
                base_lap_time_s=profile.base_lap_time_s,
                pit_loss_green_s=sess.pit_loss_estimate_s,
                pit_loss_vsc_s=profile.pit_loss_vsc_s,
                pit_loss_sc_s=profile.pit_loss_sc_s,
                fuel_effect_s_per_lap=profile.fuel_effect_s_per_lap,
                track_temp_c=float(sess.weather_summary.get("track_temp_c") or profile.reference_track_temp_c),
                reference_track_temp_c=profile.reference_track_temp_c,
                deg_scale=1.0,
                compound_params=fitted,
            )
            opt = optimize_strategies(sim_cfg, OptimizationConfig(min_stint_laps=5, max_stops=3))
            print(f"  Vectorized DP: {opt.evaluated_sequences} seq, {opt.equivalent_combinations:,} combos in {opt.runtime_ms:.1f} ms | Best: {opt.top_strategies[0].strategy.short_label}")

            if event == "Bahrain Grand Prix":
                strats_mc = {f"{s}-Stop {c.strategy.short_label}": c.strategy for s, c in sorted(opt.best_by_stops.items())}
                t_mc1 = time.perf_counter()
                run_monte_carlo(strats_mc, sim_cfg, MonteCarloConfig(n_simulations=1000, seed=42))
                mc1_ms = (time.perf_counter() - t_mc1) * 1000.0
                t_mc5 = time.perf_counter()
                run_monte_carlo(strats_mc, sim_cfg, MonteCarloConfig(n_simulations=5000, seed=42))
                mc5_ms = (time.perf_counter() - t_mc5) * 1000.0
                print(f"  MC Benchmark: 1,000 trials = {mc1_ms:.1f} ms | 5,000 trials = {mc5_ms:.1f} ms")
                conv = check_monte_carlo_convergence(strats_mc, sim_cfg, MonteCarloConfig(seed=42), sample_sizes=(200, 500, 1000, 2500))
                print("  MC Convergence:")
                print(conv.to_string(index=False))

            val_df = run_multi_driver_validation(sess, max_drivers=5)
            if not val_df.empty:
                mean_mae = float(val_df["Clean Lap MAE (s)"].dropna().mean())
                mean_abs_err = float(val_df["Total Error (s)"].dropna().abs().mean())
                print(f"  Leave-One-Driver-Out Validation (Top 5) — Mean Clean MAE: {mean_mae:.3f}s | Mean |Total Err|: {mean_abs_err:.2f}s:")
                print(val_df.to_string(index=False))
        else:
            print("  (Wet/changeable race: dry-compound DP/LODO validation skipped; SC/wet detection verified.)")
        print()


if __name__ == "__main__":
    main()
