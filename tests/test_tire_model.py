"""Unit tests for tire degradation modeling and leakage-free splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.tire_model import build_fitted_compound_params, fit_compound_degradation_models


def test_recovers_true_slope_without_stint_leakage():
    """Verify Linear OLS recovers exact injected slopes and keeps train/test stints disjoint."""
    rng = np.random.default_rng(123)
    rows = []
    true_slopes = {"SOFT": 0.12, "MEDIUM": 0.06}

    for comp, slope in true_slopes.items():
        for stint_idx in range(6):
            for age in range(1, 14):
                noise = float(rng.normal(0.0, 0.01))
                rows.append(
                    {
                        "Driver": f"D{stint_idx}",
                        "Compound": comp,
                        "StintGroup": f"D{stint_idx}_S1",
                        "TyreLife": float(age),
                        "AgeFromBaseline": float(age - 1),
                        "StintRelativeDelta": slope * (age - 1) + noise,
                        "FuelCorrectedLapTime": 90.0 + (0.0 if comp == "MEDIUM" else -0.6) + slope * (age - 1),
                    }
                )
    df = pd.DataFrame(rows)
    results = fit_compound_degradation_models(df, compounds=("SOFT", "MEDIUM"))

    for comp, true_slope in true_slopes.items():
        res = results[comp]
        assert res.n_stints == 6
        # Strict zero leakage check
        assert set(res.train_stints).isdisjoint(set(res.test_stints))
        model_names = [m.model_name for m in res.models]
        assert "Constant (No Deg)" in model_names
        const_model = next(m for m in res.models if m.model_name == "Constant (No Deg)")
        lin_model = next(m for m in res.models if m.model_name == "Linear OLS")
        assert lin_model.test_mae < const_model.test_mae
        assert lin_model.slope_linear == pytest.approx(true_slope, abs=0.01)
        assert lin_model.test_r2 is not None and lin_model.test_r2 > 0.99

    fitted = build_fitted_compound_params(results)
    assert fitted["SOFT"].linear_deg_s_per_lap > fitted["MEDIUM"].linear_deg_s_per_lap


def test_single_stint_fallback_and_warning():
    rows = [
        {"Driver": "D1", "Compound": "SOFT", "StintGroup": "D1_S1", "TyreLife": float(a), "AgeFromBaseline": float(a - 1), "StintRelativeDelta": 0.08 * (a - 1), "FuelCorrectedLapTime": 90.0 + 0.08 * (a - 1)}
        for a in range(1, 10)
    ]
    results = fit_compound_degradation_models(pd.DataFrame(rows), compounds=("SOFT",))
    assert "SOFT" in results
    assert results["SOFT"].low_sample_warning is not None
    assert "fallback" in results["SOFT"].split_method
