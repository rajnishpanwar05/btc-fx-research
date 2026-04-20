"""
tests/test_metrics.py
=====================
Unit tests for src/evaluation/metrics.py (Step 8 — Statistical Evaluation)

Tests cover:
  - compute_all_metrics: correctness of all scalars
  - dm_test: statistic direction and p-value validity
  - dm_test_matrix: shape and diagonal NaN
  - bonferroni_correction: values bounded, monotone
  - bh_correction: FDR control, ordering
  - model_confidence_set: trivial and multi-model cases
  - bootstrap_ci: point estimate consistency, CI ordering
  - mincer_zarnowitz: alpha/beta/r2 for perfect forecast
  - chow_test: confirmed break on injected shift, no break on stationary
  - cusum_test: shape and critical value

Run with:  pytest tests/test_metrics.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    compute_all_metrics,
    dm_test,
    dm_test_matrix,
    bonferroni_correction,
    bh_correction,
    model_confidence_set,
    bootstrap_ci,
    bootstrap_metrics_table,
    mincer_zarnowitz,
    chow_test,
    cusum_test,
    _filter_eval_metric_table,
    _prediction_display_key,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rng():
    return np.random.default_rng(99)


@pytest.fixture
def perfect_forecast():
    y = np.random.default_rng(0).normal(0, 1, 500)
    return y, y.copy()


@pytest.fixture
def random_forecast(rng):
    y_true = rng.normal(0, 1, 500)
    y_pred = rng.normal(0, 1, 500)
    return y_true, y_pred


@pytest.fixture
def good_forecast(rng):
    y_true = rng.normal(0, 1, 500)
    y_pred = y_true + rng.normal(0, 0.3, 500)
    return y_true, y_pred


# ---------------------------------------------------------------------------
# 1. compute_all_metrics
# ---------------------------------------------------------------------------

class TestComputeAllMetrics:

    def test_perfect_rmse_zero(self, perfect_forecast):
        yt, yp = perfect_forecast
        assert compute_all_metrics(yt, yp)["rmse"] == pytest.approx(0.0, abs=1e-10)

    def test_perfect_da_one(self, perfect_forecast):
        yt, yp = perfect_forecast
        assert compute_all_metrics(yt, yp)["da"] == pytest.approx(1.0)

    def test_perfect_bias_zero(self, perfect_forecast):
        yt, yp = perfect_forecast
        assert compute_all_metrics(yt, yp)["bias"] == pytest.approx(0.0, abs=1e-10)

    def test_perfect_ic_one(self, perfect_forecast):
        yt, yp = perfect_forecast
        assert compute_all_metrics(yt, yp)["ic"] == pytest.approx(1.0, abs=1e-6)

    def test_perfect_mz_r2_one(self, perfect_forecast):
        yt, yp = perfect_forecast
        assert compute_all_metrics(yt, yp)["mz_r2"] == pytest.approx(1.0, abs=1e-4)

    def test_nmse_positive(self, random_forecast):
        yt, yp = random_forecast
        assert compute_all_metrics(yt, yp)["nmse"] > 0

    def test_required_keys_present(self, random_forecast):
        yt, yp = random_forecast
        m = compute_all_metrics(yt, yp)
        for key in ["rmse", "mae", "mape", "nmse", "da", "ic", "mz_r2", "bias"]:
            assert key in m

    def test_da_in_unit_interval(self, random_forecast):
        yt, yp = random_forecast
        m = compute_all_metrics(yt, yp)
        assert 0.0 <= m["da"] <= 1.0

    def test_model_name_stored(self, random_forecast):
        yt, yp = random_forecast
        m = compute_all_metrics(yt, yp, model_name="my_model")
        assert m["model"] == "my_model"


# ---------------------------------------------------------------------------
# 2. Diebold-Mariano test
# ---------------------------------------------------------------------------

class TestDMTest:

    def test_identical_gives_nan_or_zero(self, rng):
        y = rng.normal(0, 1, 200)
        stat, p = dm_test(y, y.copy(), y.copy())
        assert np.isnan(stat) or stat == pytest.approx(0.0, abs=1e-6)

    def test_better_model_gives_negative_stat(self, rng):
        """DM stat < 0 means model A has lower loss than B."""
        n = 500
        y_true = rng.normal(0, 1, n)
        y_good = y_true + rng.normal(0, 0.1, n)
        y_bad  = rng.normal(0, 1, n)
        stat, _ = dm_test(y_true, y_good, y_bad, loss="squared")
        assert stat < 0

    def test_p_value_in_unit_interval(self, rng):
        y = rng.normal(0, 1, 300)
        ya = y + rng.normal(0, 0.5, 300)
        yb = rng.normal(0, 1, 300)
        _, p = dm_test(y, ya, yb)
        assert 0.0 <= p <= 1.0

    def test_absolute_loss_works(self, rng):
        n = 300
        y = rng.normal(0, 1, n)
        ya = y + rng.normal(0, 0.2, n)
        yb = rng.normal(0, 1, n)
        stat, p = dm_test(y, ya, yb, loss="absolute")
        assert np.isfinite(stat)
        assert 0.0 <= p <= 1.0

    def test_unknown_loss_raises(self, rng):
        y = rng.normal(0, 1, 100)
        with pytest.raises(ValueError, match="Unknown loss"):
            dm_test(y, y, y, loss="huber")


class TestDMTestMatrix:

    def test_shape(self, rng):
        n = 200
        y = rng.normal(0, 1, n)
        preds = {
            "A": y + rng.normal(0, 0.1, n),
            "B": y + rng.normal(0, 0.3, n),
            "C": rng.normal(0, 1, n),
        }
        stat_df, pval_df = dm_test_matrix(y, preds)
        assert stat_df.shape == (3, 3)
        assert pval_df.shape == (3, 3)

    def test_diagonal_is_nan(self, rng):
        n = 200
        y = rng.normal(0, 1, n)
        preds = {"A": y + rng.normal(0, 0.2, n), "B": rng.normal(0, 1, n)}
        stat_df, _ = dm_test_matrix(y, preds)
        assert np.isnan(stat_df.loc["A", "A"])
        assert np.isnan(stat_df.loc["B", "B"])


# ---------------------------------------------------------------------------
# 3. Multiple testing corrections
# ---------------------------------------------------------------------------

class TestBonferroniCorrection:

    def test_single_p_unchanged(self):
        p = np.array([0.03])
        assert bonferroni_correction(p)[0] == pytest.approx(0.03)

    def test_values_bounded_by_one(self):
        p = np.array([0.1, 0.2, 0.3, 0.4])
        assert np.all(bonferroni_correction(p) <= 1.0)

    def test_ordering_preserved(self):
        p = np.array([0.01, 0.03, 0.05, 0.10])
        p_adj = bonferroni_correction(p)
        assert np.all(np.diff(p_adj) >= 0)

    def test_multiplied_by_n(self):
        n = 10
        p = np.full(n, 0.02)
        p_adj = bonferroni_correction(p)
        expected = min(0.02 * n, 1.0)
        assert np.all(p_adj == pytest.approx(expected))


class TestBHCorrection:

    def test_very_small_p_rejected(self):
        p = np.array([0.0001])
        _, rejected = bh_correction(p, alpha=0.05)
        assert rejected[0]

    def test_large_p_not_rejected(self):
        p = np.array([0.5, 0.6, 0.7])
        _, rejected = bh_correction(p, alpha=0.05)
        assert not rejected.any()

    def test_adjusted_bounded(self):
        p = np.random.default_rng(1).uniform(0, 1, 20)
        p_adj, _ = bh_correction(p)
        assert np.all(p_adj >= 0) and np.all(p_adj <= 1)

    def test_bh_at_least_as_many_rejections_as_bonferroni(self):
        rng = np.random.default_rng(42)
        p = np.concatenate([rng.uniform(0, 0.01, 5), rng.uniform(0.5, 1.0, 15)])
        _, bh_rej = bh_correction(p, alpha=0.05)
        bon_rej   = bonferroni_correction(p) < 0.05
        assert bh_rej.sum() >= bon_rej.sum()


# ---------------------------------------------------------------------------
# 4. Model Confidence Set
# ---------------------------------------------------------------------------

class TestModelConfidenceSet:

    def test_single_model_returns_itself(self, rng):
        losses = {"A": rng.uniform(0, 1, 200)}
        mcs = model_confidence_set(losses, alpha=0.10, n_bootstrap=50)
        assert mcs == ["A"]

    def test_best_model_in_mcs(self, rng):
        n = 300
        y = rng.normal(0, 1, n)
        losses = {
            "good":   (y + rng.normal(0, 0.1, n)) ** 2,
            "medium": (y + rng.normal(0, 0.5, n)) ** 2,
            "bad":    rng.uniform(0, 4, n),
        }
        mcs = model_confidence_set(losses, alpha=0.10, n_bootstrap=100)
        assert "good" in mcs

    def test_mcs_subset_of_all_models(self, rng):
        n = 200
        losses = {m: rng.uniform(0, 1, n) for m in ["A", "B", "C"]}
        mcs = model_confidence_set(losses, alpha=0.10, n_bootstrap=50)
        assert set(mcs).issubset({"A", "B", "C"})


# ---------------------------------------------------------------------------
# 5. Bootstrap CI
# ---------------------------------------------------------------------------

class TestBootstrapCI:

    def _rmse(self, a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def _da(self, a, b):
        return float(np.mean(np.sign(a) == np.sign(b)))

    def test_point_estimate_matches_direct(self, good_forecast):
        yt, yp = good_forecast
        pt, _, _ = bootstrap_ci(yt, yp, self._rmse, n_bootstrap=200)
        assert pt == pytest.approx(self._rmse(yt, yp), rel=1e-6)

    def test_lower_less_than_upper(self, good_forecast):
        yt, yp = good_forecast
        _, lo, hi = bootstrap_ci(yt, yp, self._da, n_bootstrap=200)
        assert lo < hi

    def test_ci_contains_point_estimate(self, good_forecast):
        yt, yp = good_forecast
        pt, lo, hi = bootstrap_ci(yt, yp, self._rmse, n_bootstrap=200)
        assert lo <= pt <= hi

    def test_bootstrap_table_columns(self, rng):
        n = 300
        y = rng.normal(0, 1, n)
        preds = {"A": y + rng.normal(0, 0.2, n), "B": rng.normal(0, 1, n)}
        df = bootstrap_metrics_table(preds, y, n_bootstrap=100)
        assert len(df) == 2
        for col in ["model", "rmse", "rmse_lo", "rmse_hi", "da", "da_lo", "da_hi"]:
            assert col in df.columns


# ---------------------------------------------------------------------------
# 6. Mincer-Zarnowitz
# ---------------------------------------------------------------------------

class TestMincerZarnowitz:

    def test_perfect_alpha_near_zero(self, perfect_forecast):
        yt, yp = perfect_forecast
        m = mincer_zarnowitz(yt, yp)
        assert abs(m["alpha"]) < 0.05

    def test_perfect_beta_near_one(self, perfect_forecast):
        yt, yp = perfect_forecast
        m = mincer_zarnowitz(yt, yp)
        assert m["beta"] == pytest.approx(1.0, abs=0.05)

    def test_perfect_is_efficient(self, perfect_forecast):
        yt, yp = perfect_forecast
        m = mincer_zarnowitz(yt, yp)
        assert m["is_efficient"] is True

    def test_biased_forecast_not_efficient(self, rng):
        n = 500
        y_true = rng.normal(0, 1, n)
        y_pred = y_true + 0.8   # large constant bias
        m = mincer_zarnowitz(y_true, y_pred)
        assert abs(m["alpha"]) > 0.2

    def test_required_keys(self, good_forecast):
        yt, yp = good_forecast
        m = mincer_zarnowitz(yt, yp)
        for key in ["alpha", "beta", "r2", "f_stat", "f_pval", "dw_stat", "is_efficient"]:
            assert key in m


# ---------------------------------------------------------------------------
# 7. Chow test
# ---------------------------------------------------------------------------

class TestChowTest:

    def test_stationary_errors_no_break(self, rng):
        n = 400
        y_true = rng.normal(0, 1, n)
        y_pred = y_true + rng.normal(0, 0.1, n)
        result = chow_test(y_true, y_pred, break_idx=200)
        # p-value should be large (no real break)
        assert result["p_value"] > 0.01 or not result["break_confirmed"]

    def test_level_shift_confirmed(self, rng):
        """Inject large mean shift in errors — Chow should detect."""
        n = 400
        y_true = rng.normal(0, 1, n)
        errors = np.concatenate([
            rng.normal(0, 0.1, 200),
            rng.normal(3.0, 0.1, 200),   # major level shift
        ])
        y_pred = y_true - errors
        result = chow_test(y_true, y_pred, break_idx=200)
        assert result["break_confirmed"]

    def test_insufficient_data_returns_nan(self):
        y = np.array([1.0, 2.0, 3.0])
        result = chow_test(y, y, break_idx=1)
        assert np.isnan(result["f_stat"]) or result["break_confirmed"] is None

    def test_output_keys(self, rng):
        n = 200
        yt = rng.normal(0, 1, n)
        yp = yt + rng.normal(0, 0.1, n)
        result = chow_test(yt, yp, break_idx=100)
        for key in ["f_stat", "p_value", "n1", "n2", "break_confirmed"]:
            assert key in result


# ---------------------------------------------------------------------------
# 8. CUSUM test
# ---------------------------------------------------------------------------

class TestCUSUMTest:

    def test_output_shape(self, rng):
        res = rng.normal(0, 1, 200)
        cusum, cv, _ = cusum_test(res)
        assert len(cusum) == 200

    def test_max_abs_non_negative(self, rng):
        _, _, max_abs = cusum_test(rng.normal(0, 1, 200))
        assert max_abs >= 0

    def test_critical_value_positive(self, rng):
        _, cv, _ = cusum_test(rng.normal(0, 1, 200))
        assert cv > 0

    def test_trending_residuals_large_cusum(self):
        """Monotone trend should produce large CUSUM."""
        res = np.linspace(0, 10, 500)
        _, cv, max_abs = cusum_test(res)
        # Drifting process → CUSUM >> critical value band
        assert max_abs > cv


class TestEvaluationHelpers:

    def test_filter_eval_metric_table_keeps_return_aliases(self):
        df = pd.DataFrame(
            {
                "target": ["btc_return_1d", "Return (1d)", "btc_vol_1d_fwd"],
                "feature_set": ["fx_only", "internal_only", "internal_only"],
                "rmse": [1.0, 2.0, 3.0],
            }
        )
        out = _filter_eval_metric_table(df)
        assert set(out["target"]) == {"btc_return_1d", "Return (1d)"}

    def test_prediction_display_key_includes_feature_set(self):
        key = _prediction_display_key("Ridge", "internal_fx")
        assert key == "Ridge | internal_fx"
