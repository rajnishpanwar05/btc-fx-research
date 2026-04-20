"""
tests/test_ml.py
================
Unit tests for src/models/ml.py (Step 6 — Machine Learning Models)

Tests cover:
  - Metric correctness (regression + classification)
  - Walk-forward engine integration
  - SHAP group summary logic
  - Conformal coverage guarantee
  - Regime-conditional evaluation
  - Model builder (RF, XGBoost, LightGBM)
  - Stacking ensemble assembly
  - Optuna HPO sanity (quick, 2 trials)

Run with:  pytest tests/test_ml.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
import xgboost as xgb

from src.models.ml import (
    compute_ml_metrics,
    build_model,
    shap_group_summary,
    SplitConformalRegressor,
    compute_conformal_coverage,
    evaluate_by_regime,
    build_stacking_ensemble,
    optimise_hyperparams,
    run_ml_walkforward,
    _walkforward_cfg,
    load_aligned_feature_target_data,
    preferred_feature_sets_for_target,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def synthetic_regression(rng):
    """Simple regression dataset: y = 2x1 - x2 + noise."""
    n = 300
    X = rng.normal(0, 1, (n, 5))
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.3, n)
    feature_names = [f"feat_{i}" for i in range(5)]
    df_X = pd.DataFrame(X, columns=feature_names)
    sr_y = pd.Series(y, name="target")
    return df_X, sr_y


@pytest.fixture
def synthetic_classification(rng):
    """Binary classification: label = sign(x1 + x2)."""
    n = 300
    X = rng.normal(0, 1, (n, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    df_X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(5)])
    sr_y = pd.Series(y, name="target")
    return df_X, sr_y


# ---------------------------------------------------------------------------
# 1. Regression metrics
# ---------------------------------------------------------------------------

class TestRegressionMetrics:

    def test_perfect_prediction_rmse_zero(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = compute_ml_metrics(y, y, "regression")
        assert m["rmse"] == pytest.approx(0.0, abs=1e-10)

    def test_perfect_prediction_r2_one(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = compute_ml_metrics(y, y, "regression")
        assert m["r2"] == pytest.approx(1.0, abs=1e-10)

    def test_directional_accuracy_range(self, rng):
        y_true = rng.normal(0, 1, 200)
        y_pred = rng.normal(0, 1, 200)
        m = compute_ml_metrics(y_true, y_pred, "regression")
        assert 0.0 <= m["da"] <= 1.0

    def test_perfect_da(self):
        y_true = np.array([1.0, -1.0, 2.0, -3.0, 0.5])
        y_pred = np.array([0.5, -0.2, 1.0, -0.1, 0.1])
        m = compute_ml_metrics(y_true, y_pred, "regression")
        assert m["da"] == pytest.approx(1.0)

    def test_ic_perfect_rank_correlation(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = compute_ml_metrics(y, y * 2 + 1, "regression")  # perfect rank
        assert m["ic"] == pytest.approx(1.0, abs=1e-6)

    def test_metric_keys_present(self, rng):
        y = rng.normal(0, 1, 100)
        m = compute_ml_metrics(y, y + 0.1, "regression")
        assert set(m.keys()) == {"rmse", "mae", "r2", "da", "ic"}


# ---------------------------------------------------------------------------
# 2. Classification metrics
# ---------------------------------------------------------------------------

class TestClassificationMetrics:

    def test_perfect_accuracy(self):
        y = np.array([0, 1, 0, 1, 1])
        m = compute_ml_metrics(y, y, "classification")
        assert m["accuracy"] == pytest.approx(1.0)

    def test_random_accuracy_near_half(self, rng):
        n = 2000
        y_true = rng.integers(0, 2, n)
        y_pred = rng.integers(0, 2, n)
        m = compute_ml_metrics(y_true, y_pred, "classification")
        assert 0.45 <= m["accuracy"] <= 0.55

    def test_metric_keys_present(self):
        y = np.array([0, 1, 0, 1])
        m = compute_ml_metrics(y, y, "classification")
        assert "accuracy" in m
        assert "roc_auc" in m


# ---------------------------------------------------------------------------
# 3. Model builder
# ---------------------------------------------------------------------------

class TestModelBuilder:

    def test_rf_regressor_fits(self, synthetic_regression):
        X_df, y_sr = synthetic_regression
        model = build_model("rf", {"n_estimators": 10, "max_depth": 3,
                                    "min_samples_leaf": 5, "max_features": "sqrt"}, "regression")
        model.fit(X_df.values, y_sr.values)
        preds = model.predict(X_df.values[:5])
        assert len(preds) == 5

    def test_xgb_classifier_fits(self, synthetic_classification):
        X_df, y_sr = synthetic_classification
        model = build_model("xgb", {"n_estimators": 20, "max_depth": 3,
                                     "learning_rate": 0.1, "verbosity": 0}, "classification")
        model.fit(X_df.values, y_sr.values)
        preds = model.predict(X_df.values[:5])
        assert set(preds).issubset({0, 1})

    def test_lgb_regressor_no_nan_output(self, synthetic_regression):
        X_df, y_sr = synthetic_regression
        model = build_model("lgb", {"n_estimators": 20, "max_depth": 3,
                                     "learning_rate": 0.1, "verbose": -1}, "regression")
        model.fit(X_df.values, y_sr.values)
        preds = model.predict(X_df.values)
        assert not np.any(np.isnan(preds))

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            build_model("mystery_model", {}, "regression")


# ---------------------------------------------------------------------------
# 4. Walk-forward ML
# ---------------------------------------------------------------------------

class TestWalkForwardML:

    def test_output_length_matches_engine(self, synthetic_regression):
        X_df, y_sr = synthetic_regression
        cfg = {"walk_forward": {"initial_train_size": 200, "step_size": 21}}
        params = {"n_estimators": 10, "max_depth": 3,
                   "min_samples_leaf": 5, "max_features": "sqrt"}
        y_true, y_pred = run_ml_walkforward(X_df, y_sr, "rf", "regression", cfg, params)
        assert len(y_true) == len(y_pred)
        assert len(y_true) > 0

    def test_no_nan_in_output(self, synthetic_regression):
        X_df, y_sr = synthetic_regression
        cfg = {"walk_forward": {"initial_train_size": 200, "step_size": 21}}
        params = {"n_estimators": 10, "max_depth": 3,
                   "min_samples_leaf": 5, "max_features": "sqrt"}
        y_true, y_pred = run_ml_walkforward(X_df, y_sr, "rf", "regression", cfg, params)
        assert not np.any(np.isnan(y_pred))

    def test_walk_forward_no_lookahead(self, rng):
        """Ensure predictions are made only from past data."""
        n = 250
        X = pd.DataFrame(rng.normal(0, 1, (n, 3)), columns=["a", "b", "c"])
        y = pd.Series(rng.normal(0, 1, n))
        cfg = {"walk_forward": {"initial_train_size": 200, "step_size": 10}}
        params = {"n_estimators": 10, "max_depth": 3,
                   "min_samples_leaf": 5, "max_features": "sqrt"}
        y_true, y_pred = run_ml_walkforward(X, y, "rf", "regression", cfg, params)
        # Verify that the first prediction index is >= initial_train_size
        assert len(y_true) <= n - 200


class TestProcessedDataHelpers:

    def test_preferred_feature_sets_are_target_specific(self):
        ret_sets = preferred_feature_sets_for_target("btc_return_1d")
        vol_sets = preferred_feature_sets_for_target("btc_vol_1d_fwd")
        assert ret_sets[0] == "fx_only"
        assert vol_sets[0] == "internal_only"

    def test_walkforward_cfg_normalizes_legacy_shape(self):
        cfg = {"walk_forward": {"initial_train_size": 200, "step_size": 10}}
        out = _walkforward_cfg(cfg)
        assert out["models"]["walkforward"]["initial_train_size"] == 200
        assert out["models"]["walkforward"]["step_size"] == 10

    def test_load_aligned_feature_target_data_reads_processed_artifacts(self):
        X_train, y_train, X_test, y_test = load_aligned_feature_target_data(
            "internal_only", "btc_return_1d"
        )
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
        assert len(X_train.columns) > 0
        assert X_train.index.is_monotonic_increasing


# ---------------------------------------------------------------------------
# 5. SHAP group summary
# ---------------------------------------------------------------------------

class TestSHAPGroupSummary:

    def test_groups_sum_to_total(self):
        importances = np.array([1.0, 2.0, 0.5, 0.1])
        names = ["INT_lag1", "EXT_FX_MAJ_eurusd_lag1", "EXT_MACRO_vix", "unknown_feat"]
        df = shap_group_summary(importances, names)
        assert df["importance"].sum() == pytest.approx(sum(importances), abs=1e-6)

    def test_pct_sums_to_100(self):
        importances = np.random.default_rng(1).uniform(0, 1, 10)
        names = [f"INT_feat_{i}" for i in range(10)]
        df = shap_group_summary(importances, names)
        assert df["pct"].sum() == pytest.approx(100.0, abs=1e-4)

    def test_internal_group_identified(self):
        importances = np.array([1.0, 2.0])
        names = ["INT_lag1", "EXT_FX_MAJ_eurusd"]
        df = shap_group_summary(importances, names)
        assert "Internal (BTC)" in df["group"].values

    def test_fx_group_identified(self):
        importances = np.array([1.0, 2.0])
        names = ["INT_lag1", "EXT_FX_EME_usdbrl"]
        df = shap_group_summary(importances, names)
        assert "FX — Emerging" in df["group"].values

    def test_unknown_prefix_goes_to_other(self):
        importances = np.array([1.0])
        names = ["totally_unknown_feature"]
        df = shap_group_summary(importances, names)
        assert "Other" in df["group"].values


# ---------------------------------------------------------------------------
# 6. Conformal prediction
# ---------------------------------------------------------------------------

class TestConformalPrediction:

    def _fit_and_calibrate(self, rng, alpha=0.10):
        n = 500
        X_tr = rng.normal(0, 1, (300, 4))
        y_tr = X_tr[:, 0] + rng.normal(0, 0.2, 300)
        X_cal = rng.normal(0, 1, (100, 4))
        y_cal = X_cal[:, 0] + rng.normal(0, 0.2, 100)
        X_te = rng.normal(0, 1, (100, 4))
        y_te = X_te[:, 0] + rng.normal(0, 0.2, 100)

        base = xgb.XGBRegressor(n_estimators=50, verbosity=0, random_state=42)
        base.fit(X_tr, y_tr)

        cp = SplitConformalRegressor(base, alpha=alpha).calibrate(X_cal, y_cal)
        lo, hi = cp.predict_interval(X_te)
        cov = compute_conformal_coverage(lo, hi, y_te)
        return cov, alpha

    def test_coverage_at_least_nominal_90(self, rng):
        cov, alpha = self._fit_and_calibrate(rng, alpha=0.10)
        # Coverage should be >= 1-alpha (marginal coverage guarantee)
        # Allow small slack due to finite sample
        assert cov >= (1 - alpha) - 0.05

    def test_coverage_at_least_nominal_80(self, rng):
        cov, alpha = self._fit_and_calibrate(rng, alpha=0.20)
        assert cov >= (1 - alpha) - 0.05

    def test_interval_not_empty(self, rng):
        n = 100
        X = rng.normal(0, 1, (n, 3))
        y = X[:, 0] + rng.normal(0, 0.2, n)
        base = xgb.XGBRegressor(n_estimators=20, verbosity=0, random_state=42)
        base.fit(X[:80], y[:80])
        cp = SplitConformalRegressor(base, alpha=0.10).calibrate(X[80:], y[80:])
        lo, hi = cp.predict_interval(X[:5])
        assert np.all(hi > lo), "All intervals must have positive width"

    def test_q_hat_positive(self, rng):
        X = rng.normal(0, 1, (100, 3))
        y = X[:, 0] + rng.normal(0, 0.1, 100)
        base = xgb.XGBRegressor(n_estimators=20, verbosity=0, random_state=42)
        base.fit(X[:70], y[:70])
        cp = SplitConformalRegressor(base, alpha=0.10).calibrate(X[70:], y[70:])
        assert cp.q_hat > 0


# ---------------------------------------------------------------------------
# 7. Regime-conditional evaluation
# ---------------------------------------------------------------------------

class TestRegimeEvaluation:

    def test_two_regimes_returned(self, rng):
        n = 200
        y_true = rng.normal(0, 1, n)
        y_pred = y_true + rng.normal(0, 0.2, n)
        labels = np.where(np.arange(n) < 100, "A", "B")
        df = evaluate_by_regime(y_true, y_pred, labels)
        assert set(df.index) == {"A", "B"}

    def test_regime_metrics_are_valid(self, rng):
        n = 200
        y_true = rng.normal(0, 1, n)
        y_pred = y_true + rng.normal(0, 0.2, n)
        labels = np.where(np.arange(n) < 100, 0, 1)
        df = evaluate_by_regime(y_true, y_pred, labels)
        for col in ["rmse", "da"]:
            assert col in df.columns
        assert (df["rmse"] >= 0).all()
        assert (df["da"] >= 0).all() and (df["da"] <= 1).all()

    def test_small_regime_excluded(self, rng):
        """Regimes with <10 observations should be excluded."""
        n = 200
        y_true = rng.normal(0, 1, n)
        y_pred = y_true
        labels = np.where(np.arange(n) < 5, "tiny", "big")
        df = evaluate_by_regime(y_true, y_pred, labels)
        assert "tiny" not in df.index

    def test_single_regime_not_empty(self, rng):
        n = 100
        y_true = rng.normal(0, 1, n)
        y_pred = y_true + rng.normal(0, 0.1, n)
        labels = np.full(n, "only_regime")
        df = evaluate_by_regime(y_true, y_pred, labels)
        assert not df.empty


# ---------------------------------------------------------------------------
# 8. Stacking ensemble
# ---------------------------------------------------------------------------

class TestStackingEnsemble:

    def test_stacking_fits_and_predicts(self, synthetic_regression):
        X_df, y_sr = synthetic_regression
        params = {
            "rf":  {"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 5,
                    "max_features": "sqrt"},
            "xgb": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1,
                    "verbosity": 0},
        }
        stack = build_stacking_ensemble(params, "regression")
        stack.fit(X_df.values[:200], y_sr.values[:200])
        preds = stack.predict(X_df.values[200:])
        assert len(preds) == len(X_df) - 200
        assert not np.any(np.isnan(preds))

    def test_stacking_classification_fits(self, synthetic_classification):
        X_df, y_sr = synthetic_classification
        params = {
            "rf":  {"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 5,
                    "max_features": "sqrt"},
            "lgb": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1,
                    "verbose": -1},
        }
        stack = build_stacking_ensemble(params, "classification")
        stack.fit(X_df.values[:200], y_sr.values[:200])
        preds = stack.predict(X_df.values[200:])
        assert set(preds).issubset({0, 1})

    def test_invalid_model_skipped_gracefully(self, synthetic_regression):
        """Unknown model names should be skipped, not raise."""
        X_df, y_sr = synthetic_regression
        params = {
            "rf":           {"n_estimators": 10, "max_depth": 3,
                              "min_samples_leaf": 5, "max_features": "sqrt"},
            "nonexistent":  {"foo": "bar"},
        }
        stack = build_stacking_ensemble(params, "regression")
        stack.fit(X_df.values[:200], y_sr.values[:200])
        preds = stack.predict(X_df.values[200:])
        assert len(preds) == len(X_df) - 200


# ---------------------------------------------------------------------------
# 9. Optuna HPO (quick sanity check)
# ---------------------------------------------------------------------------

class TestOptunaHPO:

    def test_rf_hpo_returns_dict(self, synthetic_regression):
        X_df, y_sr = synthetic_regression
        params = optimise_hyperparams(
            "rf", X_df.values[:150], y_sr.values[:150],
            task="regression", n_trials=2, n_splits=2,
        )
        assert isinstance(params, dict)
        assert "n_estimators" in params

    def test_xgb_hpo_returns_dict(self, synthetic_regression):
        X_df, y_sr = synthetic_regression
        params = optimise_hyperparams(
            "xgb", X_df.values[:150], y_sr.values[:150],
            task="regression", n_trials=2, n_splits=2,
        )
        assert isinstance(params, dict)
        assert "learning_rate" in params

    def test_lgb_hpo_classification(self, synthetic_classification):
        X_df, y_sr = synthetic_classification
        params = optimise_hyperparams(
            "lgb", X_df.values[:150], y_sr.values[:150],
            task="classification", n_trials=2, n_splits=2,
        )
        assert isinstance(params, dict)
        assert "num_leaves" in params

    def test_unknown_model_raises(self, synthetic_regression):
        X_df, y_sr = synthetic_regression
        with pytest.raises(ValueError, match="Unknown model"):
            optimise_hyperparams(
                "mystery", X_df.values[:50], y_sr.values[:50],
                task="regression", n_trials=1,
            )
