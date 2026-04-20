import pandas as pd
import pytest

from src.models.econometric import evaluate_on_holdout, select_compact_exog_columns


def test_evaluate_on_holdout_uses_only_eval_window():
    idx = pd.date_range("2024-01-01", periods=8, freq="D")
    y_true = pd.Series([1.0, 2.0, 3.0, 9.0, 10.0, 11.0, 12.0, 13.0], index=idx)
    y_pred = pd.Series([100.0, 200.0, 300.0, 9.0, 10.0, 11.0, 12.0, 13.0], index=idx)

    metrics = evaluate_on_holdout(y_true, y_pred, idx[-5:], target_type="return")

    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["n"] == 5


def test_select_compact_exog_columns_prioritises_lagged_macro_and_fx():
    feat_names = [
        "INT_btc_ret_lag1",
        "INT_btc_ret_lag5",
        "EXT_MACRO_dxy_lag1",
        "EXT_MACRO_sp500_lag1",
        "EXT_FX_EURUSD_lag1",
        "EXT_FX_USDJPY_lag1",
        "REGIME_etf_era",
        "EXT_SENT_fear_greed_lag1",
        "EXT_ONCHAIN_hash_rate_lag1",
    ]

    selected = select_compact_exog_columns(feat_names, limit=5)

    assert selected[:4] == [
        "EXT_MACRO_dxy_lag1",
        "EXT_MACRO_sp500_lag1",
        "EXT_FX_EURUSD_lag1",
        "EXT_FX_USDJPY_lag1",
    ]
    assert len(selected) == 5
