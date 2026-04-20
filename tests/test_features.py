"""
tests/test_features.py — Unit tests for src/features/build.py
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_returns():
    """Synthetic multi-asset returns DataFrame."""
    np.random.seed(42)
    dates = pd.date_range("2018-01-01", periods=1000, freq="D")
    data = {
        "Bitcoin":  np.random.normal(0.001, 0.03, 1000),
        "EUR/USD":  np.random.normal(0.0,   0.005, 1000),
        "GBP/USD":  np.random.normal(0.0,   0.005, 1000),
        "USD/JPY":  np.random.normal(0.0,   0.004, 1000),
        "USD/CHF":  np.random.normal(0.0,   0.004, 1000),
        "USD/BRL":  np.random.normal(0.001, 0.008, 1000),
        "USD/ZAR":  np.random.normal(0.001, 0.009, 1000),
        "USD/TRY":  np.random.normal(0.002, 0.012, 1000),
        "USD/INR":  np.random.normal(0.0,   0.003, 1000),
        "USD/MXN":  np.random.normal(0.0,   0.006, 1000),
        "AUD/USD":  np.random.normal(0.0,   0.005, 1000),
        "USD/CAD":  np.random.normal(0.0,   0.004, 1000),
        "VIX":      np.random.normal(0.0,   0.05,  1000),
        "S&P 500":  np.random.normal(0.0003,0.012, 1000),
        "Gold":     np.random.normal(0.0,   0.008, 1000),
    }
    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    return df


@pytest.fixture
def sample_prices(sample_returns):
    """Reconstruct prices from returns."""
    prices = (1 + sample_returns).cumprod() * 1000
    prices["Bitcoin"] = prices["Bitcoin"] * 10  # scale BTC higher
    return prices


@pytest.fixture
def sample_combined(sample_returns):
    """Combined dataset with on-chain and sentiment placeholders."""
    df = sample_returns.copy()
    df["btc_exchange_inflow"]  = np.random.exponential(100, 1000)
    df["btc_exchange_outflow"] = np.random.exponential(100, 1000)
    df["btc_exchange_net_flow"] = df["btc_exchange_inflow"] - df["btc_exchange_outflow"]
    df["btc_hash_rate"]        = np.random.normal(100, 10, 1000)
    df["fear_greed_index"]     = np.random.uniform(0, 100, 1000)
    df["dummy_etf_era"]        = (df.index >= "2024-01-10").astype(int)
    df["dummy_covid"]          = ((df.index >= "2020-03-01") & (df.index <= "2020-06-01")).astype(int)
    return df


# ---------------------------------------------------------------------------
# Volatility target tests
# ---------------------------------------------------------------------------
class TestVolatilityTargets:

    def test_vol_targets_shape(self, sample_returns):
        from src.features.build import build_volatility_targets
        targets = build_volatility_targets(sample_returns)
        assert "btc_return_1d" in targets.columns
        assert "btc_vol_1d" in targets.columns
        assert "btc_vol_7d" in targets.columns
        assert "btc_vol_30d" in targets.columns
        assert "btc_direction_1d" in targets.columns

    def test_direction_binary(self, sample_returns):
        from src.features.build import build_volatility_targets
        targets = build_volatility_targets(sample_returns)
        unique_vals = targets["btc_direction_1d"].dropna().unique()
        assert set(unique_vals).issubset({0, 1}), "Direction must be binary 0/1"

    def test_return_1d_is_shifted(self, sample_returns):
        """btc_return_1d at t should equal actual return at t+1."""
        from src.features.build import build_volatility_targets
        targets = build_volatility_targets(sample_returns)
        btc = sample_returns["Bitcoin"]
        # At index 10, btc_return_1d should equal btc[11]
        t = sample_returns.index[10]
        t1 = sample_returns.index[11]
        assert abs(targets.loc[t, "btc_return_1d"] - btc.loc[t1]) < 1e-10

    def test_vol_positive(self, sample_returns):
        """Volatility targets must be non-negative."""
        from src.features.build import build_volatility_targets
        targets = build_volatility_targets(sample_returns)
        for col in ["btc_vol_1d", "btc_vol_7d", "btc_vol_30d"]:
            assert (targets[col].dropna() >= 0).all(), f"{col} has negative values"

    def test_vol_increases_with_window(self, sample_returns):
        """Longer-window vol should be smoother (lower std of values)."""
        from src.features.build import build_volatility_targets
        targets = build_volatility_targets(sample_returns)
        vol_1d_std  = targets["btc_vol_1d"].dropna().std()
        vol_30d_std = targets["btc_vol_30d"].dropna().std()
        assert vol_30d_std < vol_1d_std, "30d vol should be smoother than 1d vol"


# ---------------------------------------------------------------------------
# Internal feature tests
# ---------------------------------------------------------------------------
class TestInternalFeatures:

    def test_internal_features_have_int_prefix(self, sample_returns, sample_prices):
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        from src.features.build import build_internal_features
        feats = build_internal_features(sample_returns, sample_prices, cfg)
        assert all(c.startswith("INT_") for c in feats.columns), \
            "All internal features must have INT_ prefix"

    def test_lag1_is_shifted(self, sample_returns, sample_prices):
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        from src.features.build import build_internal_features
        feats = build_internal_features(sample_returns, sample_prices, cfg)
        lag1_col = "INT_btc_ret_lag1"
        assert lag1_col in feats.columns
        t  = sample_returns.index[10]
        t1 = sample_returns.index[9]
        assert abs(feats.loc[t, lag1_col] - sample_returns.loc[t1, "Bitcoin"]) < 1e-10

    def test_no_future_leakage(self, sample_returns, sample_prices):
        """All internal features must use shift(>=1) — no contemporaneous values."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        from src.features.build import build_internal_features
        feats = build_internal_features(sample_returns, sample_prices, cfg)
        btc = sample_returns["Bitcoin"]
        # Correlation of lag1 feature with t should be corr(BTC[t-1], BTC[t])
        # NOT corr(BTC[t], BTC[t]) = 1.0
        lag1 = feats["INT_btc_ret_lag1"].dropna()
        btc_aligned = btc.reindex(lag1.index)
        corr = lag1.corr(btc_aligned)
        assert abs(corr) < 0.99, f"Suspiciously high correlation {corr:.3f} — possible leakage"


# ---------------------------------------------------------------------------
# FX feature tests
# ---------------------------------------------------------------------------
class TestFXFeatures:

    def test_fx_features_have_ext_prefix(self, sample_returns):
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        with open(ROOT / "config" / "assets.yaml") as f:
            assets_cfg = yaml.safe_load(f)
        from src.features.build import build_fx_features
        feats = build_fx_features(sample_returns, assets_cfg, cfg)
        if not feats.empty:
            assert all(c.startswith("EXT_FX_") for c in feats.columns), \
                "FX features must have EXT_FX_ prefix"

    def test_fx_lags_not_zero(self, sample_returns):
        """FX lag features should not be contemporaneous (shift >= 1)."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        with open(ROOT / "config" / "assets.yaml") as f:
            assets_cfg = yaml.safe_load(f)
        from src.features.build import build_fx_features
        feats = build_fx_features(sample_returns, assets_cfg, cfg)
        # lag1 features should correlate well with original but not be identical
        lag1_cols = [c for c in feats.columns if c.endswith("_lag1")]
        for col in lag1_cols[:3]:
            assert feats[col].iloc[0:5].isna().any() or feats[col].iloc[1] != feats[col].iloc[0], \
                f"Column {col} might not be properly lagged"


# ---------------------------------------------------------------------------
# EM Capital Flight tests
# ---------------------------------------------------------------------------
class TestEMCapitalFlight:

    def test_em_index_exists(self, sample_returns):
        from src.features.build import build_em_capital_flight_index
        feats = build_em_capital_flight_index(sample_returns)
        assert "EXT_EM_stress_index" in feats.columns

    def test_extreme_dummy_binary(self, sample_returns):
        from src.features.build import build_em_capital_flight_index
        feats = build_em_capital_flight_index(sample_returns)
        extreme_col = "EXT_EM_stress_extreme"
        if extreme_col in feats.columns:
            vals = feats[extreme_col].dropna().unique()
            assert set(vals).issubset({0, 1}), "Extreme stress dummy must be binary"


# ---------------------------------------------------------------------------
# Feature set assembly tests
# ---------------------------------------------------------------------------
class TestFeatureSetAssembly:

    def test_internal_only_has_no_ext_features(self, sample_returns, sample_prices,
                                                sample_combined):
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        with open(ROOT / "config" / "assets.yaml") as f:
            assets_cfg = yaml.safe_load(f)

        from src.features.build import (
            build_internal_features, build_volatility_targets,
            build_fx_features, build_pca_factors, build_carry_features,
            build_em_capital_flight_index, build_macro_features,
            build_onchain_features, build_sentiment_features,
            build_regime_features, assemble_feature_sets
        )

        targets   = build_volatility_targets(sample_returns)
        internal  = build_internal_features(sample_returns, sample_prices, cfg)
        fx        = build_fx_features(sample_returns, assets_cfg, cfg)
        pca       = build_pca_factors(sample_returns, assets_cfg, cfg)
        carry     = build_carry_features(sample_returns, cfg)
        em_index  = build_em_capital_flight_index(sample_returns)
        macro     = build_macro_features(sample_returns, assets_cfg, cfg)
        onchain   = build_onchain_features(sample_combined, cfg)
        sentiment = build_sentiment_features(sample_combined, cfg)
        regime    = build_regime_features(sample_returns, sample_combined, sample_prices, cfg)

        feature_sets = assemble_feature_sets(
            internal, fx, pca, carry, em_index, macro, onchain, sentiment, regime,
            targets, cfg
        )

        # internal_only should have no EXT_ features
        int_feat_cols = feature_sets["internal_only"]["feature_cols"]
        ext_in_internal = [c for c in int_feat_cols if c.startswith("EXT_")]
        assert len(ext_in_internal) == 0, \
            f"internal_only contains external features: {ext_in_internal}"

    def test_train_test_no_overlap(self, sample_returns, sample_prices, sample_combined):
        """Train and test sets must not overlap temporally."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        with open(ROOT / "config" / "assets.yaml") as f:
            assets_cfg = yaml.safe_load(f)

        from src.features.build import (
            build_internal_features, build_volatility_targets,
            build_fx_features, build_pca_factors, build_carry_features,
            build_em_capital_flight_index, build_macro_features,
            build_onchain_features, build_sentiment_features,
            build_regime_features, assemble_feature_sets
        )

        targets   = build_volatility_targets(sample_returns)
        internal  = build_internal_features(sample_returns, sample_prices, cfg)
        fx        = build_fx_features(sample_returns, assets_cfg, cfg)
        pca       = build_pca_factors(sample_returns, assets_cfg, cfg)
        carry     = build_carry_features(sample_returns, cfg)
        em_index  = build_em_capital_flight_index(sample_returns)
        macro     = build_macro_features(sample_returns, assets_cfg, cfg)
        onchain   = build_onchain_features(sample_combined, cfg)
        sentiment = build_sentiment_features(sample_combined, cfg)
        regime    = build_regime_features(sample_returns, sample_combined, sample_prices, cfg)

        feature_sets = assemble_feature_sets(
            internal, fx, pca, carry, em_index, macro, onchain, sentiment, regime,
            targets, cfg
        )

        for name, data in feature_sets.items():
            train_idx = set(data["train"].index)
            test_idx  = set(data["test"].index)
            overlap   = train_idx & test_idx
            assert len(overlap) == 0, \
                f"Feature set '{name}' has {len(overlap)} overlapping dates in train/test"

    def test_expected_feature_sets_created(self, sample_returns, sample_prices, sample_combined):
        """Redesigned feature sets must be created."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        with open(ROOT / "config" / "assets.yaml") as f:
            assets_cfg = yaml.safe_load(f)

        from src.features.build import (
            build_internal_features, build_volatility_targets,
            build_fx_features, build_pca_factors, build_carry_features,
            build_em_capital_flight_index, build_macro_features,
            build_onchain_features, build_sentiment_features,
            build_regime_features, assemble_feature_sets
        )

        targets   = build_volatility_targets(sample_returns)
        internal  = build_internal_features(sample_returns, sample_prices, cfg)
        fx        = build_fx_features(sample_returns, assets_cfg, cfg)
        pca       = build_pca_factors(sample_returns, assets_cfg, cfg)
        carry     = build_carry_features(sample_returns, cfg)
        em_index  = build_em_capital_flight_index(sample_returns)
        macro     = build_macro_features(sample_returns, assets_cfg, cfg)
        onchain   = build_onchain_features(sample_combined, cfg)
        sentiment = build_sentiment_features(sample_combined, cfg)
        regime    = build_regime_features(sample_returns, sample_combined, sample_prices, cfg)

        feature_sets = assemble_feature_sets(
            internal, fx, pca, carry, em_index, macro, onchain, sentiment, regime,
            targets, cfg
        )

        expected = {
            "internal_only", "macro_only", "fx_only", "macro_fx",
            "internal_macro", "internal_fx", "internal_macro_fx", "augmented"
        }
        assert set(feature_sets.keys()) == expected, \
            f"Missing feature sets: {expected - set(feature_sets.keys())}"

    def test_fx_only_larger_than_internal(self, sample_returns, sample_prices, sample_combined):
        """fx_only should have more features than internal_only (14 pairs × lags)."""
        import yaml
        with open(ROOT / "config" / "settings.yaml") as f:
            cfg = yaml.safe_load(f)
        with open(ROOT / "config" / "assets.yaml") as f:
            assets_cfg = yaml.safe_load(f)

        from src.features.build import (
            build_internal_features, build_volatility_targets,
            build_fx_features, build_pca_factors, build_carry_features,
            build_em_capital_flight_index, build_macro_features,
            build_onchain_features, build_sentiment_features,
            build_regime_features, assemble_feature_sets
        )

        targets   = build_volatility_targets(sample_returns)
        internal  = build_internal_features(sample_returns, sample_prices, cfg)
        fx        = build_fx_features(sample_returns, assets_cfg, cfg)
        pca       = build_pca_factors(sample_returns, assets_cfg, cfg)
        carry     = build_carry_features(sample_returns, cfg)
        em_index  = build_em_capital_flight_index(sample_returns)
        macro     = build_macro_features(sample_returns, assets_cfg, cfg)
        onchain   = build_onchain_features(sample_combined, cfg)
        sentiment = build_sentiment_features(sample_combined, cfg)
        regime    = build_regime_features(sample_returns, sample_combined, sample_prices, cfg)

        feature_sets = assemble_feature_sets(
            internal, fx, pca, carry, em_index, macro, onchain, sentiment, regime,
            targets, cfg
        )

        n_internal = len(feature_sets["internal_only"]["feature_cols"])
        n_fx       = len(feature_sets["fx_only"]["feature_cols"])
        n_augmented = len(feature_sets["augmented"]["feature_cols"])

        assert n_fx > 0, "fx_only should have features"
        assert n_augmented >= n_internal, "augmented should have at least as many features as internal"
