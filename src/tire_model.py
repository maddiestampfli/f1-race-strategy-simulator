"""Interpretable tire degradation modeling with strict stint-grouped validation.

Compares three models per compound on fuel-corrected, stint-relative lap deltas:
  1. Linear OLS baseline: delta(a) = b0 + b1 * a
  2. Huber Robust Linear: resistant to traffic/mistake outliers
  3. Quadratic Polynomial: captures accelerating wear / onset of cliff

To eliminate data leakage, train/test splits and cross-validation group laps by
`StintGroup` (Driver + Stint) whenever >= 2 stints exist, ensuring no stint is ever
split across training and evaluation folds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from src.config import DEFAULT_COMPOUND_PARAMS, DRY_COMPOUNDS, CompoundParams


@dataclass
class ModelMetrics:
    """Performance metrics for a single degradation regression model."""

    model_name: str
    train_mae: float
    test_mae: float
    test_rmse: float
    test_r2: Optional[float]
    cv_mae: Optional[float]
    slope_linear: float
    coef_quad: float
    intercept: float


@dataclass
class DegradationModelResult:
    """Complete modeling result for a single tire compound."""

    compound: str
    n_laps: int
    n_stints: int
    max_tire_age: int
    split_method: str
    low_sample_warning: Optional[str]
    models: List[ModelMetrics]
    recommended_model: str
    raw_linear_deg_s_per_lap: float
    raw_quad_deg_s_per_lap2: float
    estimated_pace_offset_s: Optional[float]
    curve_df: pd.DataFrame
    observed_df: pd.DataFrame
    train_stints: List[str] = field(default_factory=list)
    test_stints: List[str] = field(default_factory=list)

    def metrics_dataframe(self) -> pd.DataFrame:
        rows = []
        for m in self.models:
            rows.append(
                {
                    "Model": m.model_name,
                    "Train MAE (s)": round(m.train_mae, 4),
                    "Test MAE (s)": round(m.test_mae, 4),
                    "Test RMSE (s)": round(m.test_rmse, 4),
                    "Test R²": round(m.test_r2, 4) if m.test_r2 is not None and np.isfinite(m.test_r2) else None,
                    "CV MAE (s)": round(m.cv_mae, 4) if m.cv_mae is not None and np.isfinite(m.cv_mae) else None,
                    "Linear Slope (s/lap)": round(m.slope_linear, 5),
                    "Quad Term (s/lap²)": round(m.coef_quad, 6),
                    "Recommended": "Yes" if m.model_name == self.recommended_model else "",
                }
            )
        return pd.DataFrame(rows)


def _make_estimator(name: str):
    if name == "Constant (No Deg)":
        return DummyRegressor(strategy="mean")
    if name == "Linear OLS":
        return LinearRegression()
    if name == "Huber Robust":
        return HuberRegressor(epsilon=1.35, max_iter=500)
    if name == "Quadratic Poly":
        return make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
    raise ValueError(f"Unknown model name: {name}")


def _extract_coeffs(name: str, estimator) -> tuple[float, float, float]:
    if name == "Constant (No Deg)":
        return 0.0, 0.0, float(estimator.constant_[0][0])
    if name == "Linear OLS":
        return float(estimator.coef_[0]), 0.0, float(estimator.intercept_)
    if name == "Huber Robust":
        return float(estimator.coef_[0]), 0.0, float(estimator.intercept_)
    lin = estimator.named_steps["linearregression"]
    return float(lin.coef_[0]), float(lin.coef_[1]), float(lin.intercept_)


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if len(y_true) < 3 or float(np.var(y_true)) < 1e-10:
        return None
    return float(r2_score(y_true, y_pred))


def fit_compound_degradation_models(
    clean_laps_df: pd.DataFrame,
    compounds: tuple[str, ...] = DRY_COMPOUNDS,
    random_state: int = 42,
    use_stint_relative: bool = True,
) -> Dict[str, DegradationModelResult]:
    """Fit and compare degradation models for each compound present in `clean_laps_df`."""
    results: Dict[str, DegradationModelResult] = {}
    if clean_laps_df is None or clean_laps_df.empty:
        return results

    target_col = "StintRelativeDelta" if (use_stint_relative and "StintRelativeDelta" in clean_laps_df.columns) else "FuelCorrectedLapTime"
    age_col = "AgeFromBaseline" if (use_stint_relative and "AgeFromBaseline" in clean_laps_df.columns) else "TyreLife"

    # Estimate relative compound pace offset from median fuel-corrected clean lap times
    pace_medians: Dict[str, float] = {}
    if "FuelCorrectedLapTime" in clean_laps_df.columns:
        for comp in compounds:
            sub_p = clean_laps_df.loc[clean_laps_df["Compound"] == comp, "FuelCorrectedLapTime"].dropna()
            if len(sub_p) >= 3:
                pace_medians[comp] = float(sub_p.median())
    ref_median = pace_medians.get("MEDIUM")
    if ref_median is None and pace_medians:
        ref_median = float(np.median(list(pace_medians.values())))

    for comp in compounds:
        sub = clean_laps_df.loc[clean_laps_df["Compound"] == comp].copy()
        sub = sub.dropna(subset=[age_col, target_col])
        if len(sub) < 6:
            continue

        if "StintGroup" not in sub.columns:
            sub["StintGroup"] = "ALL_S1"

        X = sub[[age_col]].to_numpy(dtype=float)
        y = sub[target_col].to_numpy(dtype=float)
        groups = sub["StintGroup"].astype(str).to_numpy()
        unique_stints = np.unique(groups)
        n_stints = len(unique_stints)
        low_sample_warning: Optional[str] = None

        # Leakage-free train/test split
        if n_stints >= 4:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state)
            train_idx, test_idx = next(gss.split(X, y, groups))
            split_method = f"stint_group_split ({len(np.unique(groups[train_idx]))} train / {len(np.unique(groups[test_idx]))} test stints)"
        elif n_stints >= 2:
            # Leave last stint for test
            test_group = unique_stints[-1]
            test_mask = groups == test_group
            train_idx = np.where(~test_mask)[0]
            test_idx = np.where(test_mask)[0]
            split_method = f"leave_one_stint_out ({n_stints - 1} train / 1 test stint)"
            low_sample_warning = f"Only {n_stints} stints observed for {comp}; model uncertainty is elevated."
        else:
            # Chronological 70/30 fallback within single stint
            order = np.argsort(X[:, 0])
            cut = max(3, int(0.70 * len(order)))
            train_idx = order[:cut]
            test_idx = order[cut:]
            if len(test_idx) < 2:
                test_idx = train_idx
            split_method = "chronological_single_stint_fallback"
            low_sample_warning = (
                f"Only 1 stint observed for {comp}; cannot perform stint-grouped validation. Treat slope as indicative only."
            )

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        train_stints = sorted(set(groups[train_idx].tolist()))
        test_stints = sorted(set(groups[test_idx].tolist()))

        # Cross-validation splitter (strictly by stint group when possible)
        cv_splits = []
        if n_stints >= 5:
            cv_splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        elif n_stints >= 2:
            cv_splits = list(LeaveOneGroupOut().split(X, y, groups))

        model_names = ["Constant (No Deg)", "Linear OLS", "Huber Robust", "Quadratic Poly"]
        metrics_list: List[ModelMetrics] = []
        full_fit_models: Dict[str, object] = {}

        for name in model_names:
            try:
                est = _make_estimator(name)
                est.fit(X_train, y_train)
                pred_train = est.predict(X_train)
                pred_test = est.predict(X_test)
                train_mae = float(mean_absolute_error(y_train, pred_train))
                test_mae = float(mean_absolute_error(y_test, pred_test))
                test_rmse = float(np.sqrt(mean_squared_error(y_test, pred_test)))
                test_r2 = _safe_r2(y_test, pred_test)

                cv_maes: List[float] = []
                for tr, va in cv_splits:
                    if len(tr) < 4 or len(va) < 1:
                        continue
                    try:
                        cv_est = _make_estimator(name)
                        cv_est.fit(X[tr], y[tr])
                        cv_maes.append(float(mean_absolute_error(y[va], cv_est.predict(X[va]))))
                    except Exception:
                        continue
                cv_mae = float(np.mean(cv_maes)) if cv_maes else None

                # Fit final model on all clean laps of the compound for smooth simulator curve export
                full_est = _make_estimator(name)
                full_est.fit(X, y)
                slope_lin, coef_quad, intercept = _extract_coeffs(name, full_est)
                full_fit_models[name] = full_est

                metrics_list.append(
                    ModelMetrics(
                        model_name=name,
                        train_mae=train_mae,
                        test_mae=test_mae,
                        test_rmse=test_rmse,
                        test_r2=test_r2,
                        cv_mae=cv_mae,
                        slope_linear=slope_lin,
                        coef_quad=coef_quad,
                        intercept=intercept,
                    )
                )
            except Exception:
                continue

        if not metrics_list:
            continue

        # Select recommended degradation model among slope-estimating models (exclude constant dummy baseline)
        # so the table transparently benchmarks every regression model against the no-degradation baseline.
        def _score(m: ModelMetrics) -> float:
            base = m.cv_mae if (m.cv_mae is not None and np.isfinite(m.cv_mae)) else m.test_mae
            # Prefer interpretable linear/huber unless quadratic improves by > 0.005s
            if m.model_name == "Quadratic Poly":
                base += 0.005
            return base

        wear_models = [m for m in metrics_list if m.model_name != "Constant (No Deg)"]
        recommended = min(wear_models if wear_models else metrics_list, key=_score)
        max_age = int(np.nanmax(X[:, 0]))
        age_grid = np.linspace(0, max(max_age, 15), 40).reshape(-1, 1)
        curve_data: Dict[str, np.ndarray] = {"AgeFromBaseline": age_grid[:, 0]}
        for name, est in full_fit_models.items():
            curve_data[name] = est.predict(age_grid)
        curve_df = pd.DataFrame(curve_data)

        pace_offset = None
        if comp in pace_medians and ref_median is not None:
            pace_offset = round(pace_medians[comp] - ref_median, 3)

        obs_cols = [c for c in ["Driver", "LapNumber", "TyreLife", "AgeFromBaseline", "StintRelativeDelta", "FuelCorrectedLapTime", "StintGroup"] if c in sub.columns]
        results[comp] = DegradationModelResult(
            compound=comp,
            n_laps=len(sub),
            n_stints=n_stints,
            max_tire_age=max_age,
            split_method=split_method,
            low_sample_warning=low_sample_warning,
            models=metrics_list,
            recommended_model=recommended.model_name,
            raw_linear_deg_s_per_lap=recommended.slope_linear,
            raw_quad_deg_s_per_lap2=recommended.coef_quad,
            estimated_pace_offset_s=pace_offset,
            curve_df=curve_df,
            observed_df=sub[obs_cols].copy(),
            train_stints=train_stints,
            test_stints=test_stints,
        )

    return results


def build_fitted_compound_params(
    model_results: Mapping[str, DegradationModelResult],
    base_defaults: Mapping[str, CompoundParams] = DEFAULT_COMPOUND_PARAMS,
    min_positive_deg: float = 0.005,
    max_linear_deg: float = 0.35,
) -> Dict[str, CompoundParams]:
    """Convert fitted degradation models into simulator-ready `CompoundParams`.

    Clamps non-physical negative wear rates (which can occur when track evolution or
    fuel-correction error dominates a short stint) to `min_positive_deg` while preserving
    raw fitted values in `DegradationModelResult` for full transparency.
    """
    params = dict(base_defaults)
    for comp, res in model_results.items():
        if comp not in params:
            continue
        base = params[comp]
        lin = float(np.clip(res.raw_linear_deg_s_per_lap, min_positive_deg, max_linear_deg))
        quad = float(np.clip(res.raw_quad_deg_s_per_lap2, 0.0, 0.015))
        pace = base.pace_offset_s if res.estimated_pace_offset_s is None else float(np.clip(res.estimated_pace_offset_s, -2.5, 3.0))
        params[comp] = CompoundParams(
            name=base.name,
            pace_offset_s=round(pace, 3),
            linear_deg_s_per_lap=round(lin, 4),
            quad_deg_s_per_lap2=round(quad, 5),
            cliff_lap=base.cliff_lap,
            cliff_penalty_s=base.cliff_penalty_s,
            max_recommended_stint=base.max_recommended_stint,
        )
    return params
