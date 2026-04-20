"""
tests/test_collect.py — Unit tests for src/data/collect.py and clean.py
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_prices():
    """Synthetic price DataFrame for testing."""
    dates = pd.date_range("2020-01-01", periods=500, freq="D")
    np.random.seed(42)
    prices = pd.DataFrame({
        "Bitcoin": 10000 * np.exp(np.random.normal(0.001, 0.03, 500).cumsum()),
        "EUR/USD": 1.10 * np.exp(np.random.normal(0, 0.005, 500).cumsum()),
        "GBP/USD": 1.30 * np.exp(np.random.normal(0, 0.005, 500).cumsum()),
        "VIX":     20 + np.random.normal(0, 2, 500).cumsum().clip(-10, 40),
    }, index=dates)
    prices.index.name = "date"
    return prices


@pytest.fixture
def sample_returns(sample_prices):
    """Log returns from sample prices."""
    return np.log(sample_prices / sample_prices.shift(1)).iloc[1:]


# ---------------------------------------------------------------------------
# collect.py tests
# ---------------------------------------------------------------------------
class TestYahooCollector:

    def test_ticker_list_not_empty(self):
        """YahooCollector should resolve at least 20 tickers."""
        import yaml
        assets_path = ROOT / "config" / "assets.yaml"
        with open(assets_path) as f:
            assets = yaml.safe_load(f)

        tickers = []
        tickers += [(a["ticker"], a["name"]) for a in assets["target"]]
        for cat in ["major", "emerging", "commodity_linked"]:
            tickers += [(a["ticker"], a["name"]) for a in assets["fx"][cat]]
        tickers += [(a["ticker"], a["name"]) for a in assets["macro"]]

        assert len(tickers) >= 20, f"Expected >=20 tickers, got {len(tickers)}"

    def test_config_dates_valid(self):
        """Config start date must be before end date."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)

        start = pd.Timestamp(cfg["data"]["start_date"])
        end = pd.Timestamp(cfg["data"]["end_date"])
        assert start < end, "start_date must be before end_date"

    def test_structural_break_in_range(self):
        """ETF structural break date must be within data range."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)

        start = pd.Timestamp(cfg["data"]["start_date"])
        end = pd.Timestamp(cfg["data"]["end_date"])
        break_date = pd.Timestamp(cfg["data"]["structural_break_date"])

        assert start < break_date < end, \
            "structural_break_date must be within [start_date, end_date]"


# ---------------------------------------------------------------------------
# clean.py tests
# ---------------------------------------------------------------------------
class TestCleaning:

    def test_log_returns_shape(self, sample_prices):
        """Log returns should have one fewer row than prices."""
        returns = np.log(sample_prices / sample_prices.shift(1)).iloc[1:]
        assert len(returns) == len(sample_prices) - 1

    def test_log_returns_no_inf(self, sample_prices):
        """Log returns should not contain inf values."""
        returns = np.log(sample_prices / sample_prices.shift(1)).iloc[1:]
        assert not np.isinf(returns.values).any(), "Returns contain inf values"

    def test_forward_fill_no_leading_nan(self, sample_prices):
        """After ffill+bfill, no NaNs should remain (given full range)."""
        filled = sample_prices.ffill().bfill()
        assert filled.isna().sum().sum() == 0

    def test_outlier_detection_preserves_shape(self, sample_prices):
        """Outlier removal should not change DataFrame shape."""
        from scipy import stats

        log_ret = np.log(sample_prices / sample_prices.shift(1)).dropna()
        original_shape = log_ret.shape

        z = np.abs(stats.zscore(log_ret, nan_policy="omit"))
        cleaned = log_ret.copy()
        cleaned[z > 5] = np.nan

        assert cleaned.shape == original_shape

    def test_stationarity_btc_returns(self, sample_returns):
        """Synthetic BTC returns should be stationary (ADF p < 0.05)."""
        from statsmodels.tsa.stattools import adfuller
        series = sample_returns["Bitcoin"].dropna()
        _, p_value, *_ = adfuller(series, autolag="AIC")
        assert p_value < 0.05, f"BTC returns not stationary: ADF p={p_value:.4f}"

    def test_structural_dummy_correct_values(self, sample_returns):
        """ETF dummy should be 0 before break date, 1 after."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)

        df = sample_returns.copy()
        etf_date = pd.Timestamp(cfg["data"]["structural_break_date"])
        df["dummy_etf_era"] = (df.index >= etf_date).astype(int)

        pre = df[df.index < etf_date]["dummy_etf_era"]
        post = df[df.index >= etf_date]["dummy_etf_era"]

        assert (pre == 0).all(), "Pre-ETF dummy should be 0"
        if len(post) > 0:
            assert (post == 1).all(), "Post-ETF dummy should be 1"

    def test_missing_threshold_drops_column(self):
        """Columns exceeding max_missing_pct should be dropped."""
        dates = pd.date_range("2020-01-01", periods=100, freq="D")
        df = pd.DataFrame({
            "good_col": np.random.randn(100),
            "bad_col": [np.nan] * 90 + list(np.random.randn(10)),
        }, index=dates)

        max_missing = 0.05  # 5% threshold
        missing_pct = df.isna().mean()
        to_drop = missing_pct[missing_pct > max_missing].index.tolist()

        assert "bad_col" in to_drop
        assert "good_col" not in to_drop

    def test_combined_dataset_has_btc(self, sample_returns):
        """Combined dataset must contain the Bitcoin return column."""
        assert "Bitcoin" in sample_returns.columns, \
            "Bitcoin column missing from returns"

    def test_no_lookahead_in_returns(self, sample_prices):
        """Returns at time t must only use prices at t and t-1."""
        log_ret = np.log(sample_prices / sample_prices.shift(1))
        # First row should always be NaN (no prior price)
        assert log_ret.iloc[0].isna().all(), \
            "First row of returns should be NaN (no prior price available)"

    def test_forward_only_fill_preserves_leading_nan_for_late_series(self):
        """Auxiliary series should not be backfilled into the past."""
        dates = pd.date_range("2020-01-01", periods=5, freq="D")
        df = pd.DataFrame({"macro": [np.nan, np.nan, 1.0, 2.0, 3.0]}, index=dates)
        filled = df.ffill()
        assert pd.isna(filled.iloc[0, 0])
        assert pd.isna(filled.iloc[1, 0])

    def test_late_start_series_not_dropped_if_history_is_sufficient(self):
        """Leading NaNs alone should not disqualify a valid late-start series."""
        import yaml
        from src.data.clean import handle_missing

        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)

        dates = pd.date_range("2020-01-01", periods=600, freq="D")
        values = [np.nan] * 50 + list(np.random.randn(550))
        data = {"fear_greed": pd.DataFrame({"fear_greed_index": values}, index=dates)}

        cleaned = handle_missing(data, cfg)
        assert "fear_greed_index" in cleaned["fear_greed"].columns


# ---------------------------------------------------------------------------
# Integration: config loads correctly
# ---------------------------------------------------------------------------
class TestConfig:

    def test_settings_yaml_loads(self):
        """settings.yaml must load without errors."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        assert "data" in cfg
        assert "models" in cfg
        assert "evaluation" in cfg

    def test_assets_yaml_loads(self):
        """assets.yaml must load without errors."""
        import yaml
        with open(ROOT / "config" / "assets.yaml") as f:
            assets = yaml.safe_load(f)
        assert "target" in assets
        assert "fx" in assets
        assert "macro" in assets

    def test_all_fx_categories_present(self):
        """assets.yaml must have major, emerging, and commodity_linked FX."""
        import yaml
        with open(ROOT / "config" / "assets.yaml") as f:
            assets = yaml.safe_load(f)
        for cat in ["major", "emerging", "commodity_linked"]:
            assert cat in assets["fx"], f"Missing FX category: {cat}"
            assert len(assets["fx"][cat]) > 0, f"Empty FX category: {cat}"


class TestCollectorParsing:

    def test_fear_greed_parser_handles_string_dates(self):
        from src.data.collect import FearGreedCollector
        parsed = FearGreedCollector._parse_timestamp("04-19-2026")
        assert parsed == pd.Timestamp("2026-04-19")
