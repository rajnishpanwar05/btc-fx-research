"""
build.py — Feature Engineering Pipeline
=========================================
Builds the complete feature set from cleaned interim data.

Following Wang et al. (2023), features are split into two groups:
  INTERNAL determinants — derived from Bitcoin itself
  EXTERNAL determinants — FX rates, macro, on-chain, sentiment

This split is critical: the BoE question asks specifically whether
EXTERNAL (FX) determinants add predictive power BEYOND what internal
autoregressive features already capture.

Feature groups built:
  Internal:
    - Lagged BTC returns (1,2,3,5,10,21 days)
    - Lagged BTC volatility (realised, rolling)
    - BTC moving averages (5,10,21,63 days)
    - BTC momentum signals
    - BTC OHLCV-derived features (if available)

  External:
    - Lagged FX returns (14 pairs × lags)
    - FX momentum (1m, 3m, 12m)
    - PCA currency factors (Dollar, EM Risk, Commodity)
    - Carry trade differentials
    - Macro features (VIX, S&P500, Gold, Oil, DXY, Yield Curve)
    - On-chain metrics (hash rate, exchange flows, NVT, active addresses)
    - Sentiment (Fear & Greed Index, Google Trends)
    - EM Capital Flight Index (novel contribution)
    - Regime indicators (VIX-based, dummy variables)

Targets built:
    - btc_return_1d    : 1-day ahead log return (main prediction target)
    - btc_vol_1d       : 1-day realised volatility (VOL_1 per Wang et al.)
    - btc_vol_7d       : 7-day realised volatility (VOL_7)
    - btc_vol_30d      : 30-day realised volatility (VOL_30)
    - btc_direction_1d : Binary direction (1=up, 0=down)

Run:
    python -m src.features.build
    make features
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

ROOT        = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "settings.yaml"
ASSETS_PATH = ROOT / "config" / "assets.yaml"
INTERIM     = ROOT / "data" / "interim"
PROCESSED   = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config() -> tuple[dict, dict]:
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    with open(ASSETS_PATH) as f:
        assets = yaml.safe_load(f)
    return cfg, assets


# ---------------------------------------------------------------------------
# Helper: safe lag
# ---------------------------------------------------------------------------
def make_lags(df: pd.DataFrame, cols: list[str], lags: list[int],
              suffix: str = "") -> pd.DataFrame:
    """Create lagged features for a list of columns and lag periods."""
    frames = []
    for col in cols:
        if col not in df.columns:
            continue
        for lag in lags:
            frames.append(
                df[col].shift(lag).rename(f"{col}{suffix}_lag{lag}")
            )
    return pd.concat(frames, axis=1) if frames else pd.DataFrame(index=df.index)


def make_rolling(df: pd.DataFrame, cols: list[str],
                 windows: list[int], suffix: str = "") -> pd.DataFrame:
    """Create rolling mean and std features."""
    frames = []
    for col in cols:
        if col not in df.columns:
            continue
        for w in windows:
            frames.append(df[col].rolling(w).mean().rename(f"{col}{suffix}_rm{w}"))
            frames.append(df[col].rolling(w).std().rename(f"{col}{suffix}_rs{w}"))
    return pd.concat(frames, axis=1) if frames else pd.DataFrame(index=df.index)


# ---------------------------------------------------------------------------
# 1. Volatility targets (Wang et al. 2023 methodology)
# ---------------------------------------------------------------------------
def build_volatility_targets(returns: pd.DataFrame,
                              btc_col: str = "Bitcoin") -> pd.DataFrame:
    """
    Build realised volatility targets at three horizons.

    Per Wang et al. (2023):
      VOL_1  = std of log returns over 1 day window (daily vol)
      VOL_7  = std of log returns over 7 day window (weekly vol)
      VOL_30 = std of log returns over 30 day window (monthly vol)

    We annualise by multiplying by sqrt(horizon * 365).
    These become TARGET variables — NOT features.
    They are shifted back by horizon to avoid lookahead:
      target at t = vol computed from t to t+horizon
    """
    logger.info("Building volatility targets (VOL_1, VOL_7, VOL_30) ...")
    btc = returns[btc_col].dropna()

    targets = pd.DataFrame(index=returns.index)

    # 1-day ahead return
    targets["btc_return_1d"]    = btc.shift(-1)

    # 1-day direction (binary)
    targets["btc_direction_1d"] = (targets["btc_return_1d"] > 0).astype(int)

    # VOL_1: rolling 1-day realised vol (use 5-day window for stability)
    targets["btc_vol_1d"]  = btc.rolling(5).std()  * np.sqrt(365)

    # VOL_7: rolling 7-day realised vol
    targets["btc_vol_7d"]  = btc.rolling(7).std()  * np.sqrt(365)

    # VOL_30: rolling 30-day realised vol
    targets["btc_vol_30d"] = btc.rolling(30).std() * np.sqrt(365)

    # Shift targets forward so they represent FUTURE values
    # (target at t = what we want to predict on day t+1)
    targets["btc_vol_1d_fwd"]  = targets["btc_vol_1d"].shift(-1)
    targets["btc_vol_7d_fwd"]  = targets["btc_vol_7d"].shift(-7)
    targets["btc_vol_30d_fwd"] = targets["btc_vol_30d"].shift(-30)

    logger.info(f"  Volatility targets shape: {targets.shape}")
    return targets


# ---------------------------------------------------------------------------
# 2. Internal determinants (Bitcoin-specific features)
# ---------------------------------------------------------------------------
def build_internal_features(returns: pd.DataFrame,
                             prices: pd.DataFrame,
                             cfg: dict,
                             btc_col: str = "Bitcoin") -> pd.DataFrame:
    """
    Internal determinants — features derived from Bitcoin itself.
    These are the autoregressive baseline features.
    If external FX features add nothing beyond these, Bitcoin is efficient w.r.t. FX.
    """
    logger.info("Building internal (Bitcoin) features ...")
    btc_ret = returns[btc_col].dropna()
    lags    = cfg["features"]["return_lags"]
    windows = cfg["features"]["rolling_windows"]

    frames = []

    # 1. Lagged returns
    for lag in lags:
        frames.append(btc_ret.shift(lag).rename(f"btc_ret_lag{lag}"))

    # 2. Rolling mean & std of returns
    for w in windows:
        frames.append(btc_ret.rolling(w).mean().rename(f"btc_ret_rm{w}"))
        frames.append(btc_ret.rolling(w).std().rename(f"btc_ret_rs{w}"))

    # 3. Rolling skewness & kurtosis (fat tail features)
    for w in [21, 63]:
        frames.append(btc_ret.rolling(w).skew().rename(f"btc_ret_skew{w}"))
        frames.append(btc_ret.rolling(w).kurt().rename(f"btc_ret_kurt{w}"))

    # 4. Lagged realised volatility (key internal predictor per Wang et al.)
    vol_21 = btc_ret.rolling(21).std() * np.sqrt(365)
    for lag in [1, 2, 3, 5, 7, 14, 21]:
        frames.append(vol_21.shift(lag).rename(f"btc_vol21_lag{lag}"))

    # 5. Moving averages of price (trend signal)
    if btc_col in prices.columns:
        # Price history is typically one row longer than returns because
        # return calculation drops the first observation. Align all
        # price-derived features to the returns index before concatenation.
        btc_price = prices[btc_col].reindex(btc_ret.index)
        for w in [5, 10, 21, 63, 200]:
            ma = btc_price.rolling(w).mean()
            # Price relative to MA (normalised)
            frames.append(
                (btc_price / ma - 1).rename(f"btc_price_vs_ma{w}")
            )
        # Price momentum
        for w in cfg["features"]["momentum_windows"]:
            frames.append(
                btc_ret.rolling(w).sum().rename(f"btc_momentum_{w}d")
            )

    # 6. Volatility ratio (short-term vs long-term vol)
    vol_5  = btc_ret.rolling(5).std()
    vol_21 = btc_ret.rolling(21).std()
    vol_63 = btc_ret.rolling(63).std()
    frames.append((vol_5  / vol_21).rename("btc_vol_ratio_5_21"))
    frames.append((vol_21 / vol_63).rename("btc_vol_ratio_21_63"))

    # 7. High-low range (proxy for intraday vol, if price data available)
    if all(c in prices.columns for c in ["Bitcoin"]):
        # We only have close prices, so use rolling range of closes
        btc_price = prices[btc_col].reindex(btc_ret.index)
        roll_high = btc_price.rolling(5).max()
        roll_low  = btc_price.rolling(5).min()
        frames.append(
            ((roll_high - roll_low) / roll_low).rename("btc_range_5d")
        )

    internal_df = pd.concat(frames, axis=1)

    # Tag all columns as internal
    internal_df.columns = [
        f"INT_{c}" if not c.startswith("INT_") else c
        for c in internal_df.columns
    ]

    logger.info(f"  Internal features: {internal_df.shape[1]} columns")
    return internal_df


# ---------------------------------------------------------------------------
# 3. FX features (core external determinants — answers BoE question)
# ---------------------------------------------------------------------------
def build_fx_features(returns: pd.DataFrame,
                      assets_cfg: dict,
                      cfg: dict) -> pd.DataFrame:
    """
    FX external determinants — the central focus of the BoE question.

    Features:
      - Lagged returns for each FX pair
      - Rolling statistics (mean, std)
      - FX momentum (1m, 3m, 12m)
      - FX volatility (rolling std)
      - FX cross-rate features (e.g., EUR/JPY derived from EUR/USD + USD/JPY)
    """
    logger.info("Building FX features (external determinants) ...")

    # EDA showed the unconditional FX signal is weak and likely conditional.
    # We therefore prefer a smaller, more defensible set of FX features over
    # a maximal lag/window expansion.
    lags = [1, 3, 5, 10]
    vol_windows = [21, 63]
    mom_w = [21, 63]

    # Get all FX column names from assets config
    fx_cols = []
    fx_categories = {}
    for cat in ["major", "emerging", "commodity_linked"]:
        for a in assets_cfg["fx"][cat]:
            name = a["name"]
            if name in returns.columns:
                fx_cols.append(name)
                fx_categories[name] = cat

    logger.info(f"  FX pairs available: {len(fx_cols)}")
    frames = []

    for col in fx_cols:
        fx_ret = returns[col]
        cat    = fx_categories[col]
        prefix = f"EXT_FX_{cat[:3].upper()}_{col.replace('/', '_').replace(' ', '_')}"

        # Lagged returns
        for lag in lags:
            frames.append(fx_ret.shift(lag).rename(f"{prefix}_lag{lag}"))

        # Volatility and medium-horizon momentum are more stable than a large
        # collection of rolling means for noisy daily FX returns.
        for w in vol_windows:
            frames.append(fx_ret.rolling(w).std().rename(f"{prefix}_rs{w}"))

        # Momentum
        for w in mom_w:
            frames.append(fx_ret.rolling(w).sum().rename(f"{prefix}_mom{w}"))

        # Stress-style move flags can matter more than small daily changes.
        frames.append((fx_ret.abs() > fx_ret.abs().rolling(252).quantile(0.9))
                      .astype(int)
                      .rename(f"{prefix}_extreme_move"))

    fx_df = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=returns.index)
    logger.info(f"  FX features: {fx_df.shape[1]} columns")
    return fx_df


# ---------------------------------------------------------------------------
# 4. PCA Currency Factors
# ---------------------------------------------------------------------------
def build_pca_factors(returns: pd.DataFrame,
                      assets_cfg: dict,
                      cfg: dict) -> pd.DataFrame:
    """
    Reduce 14 FX pairs to orthogonal currency factors via PCA.
    Standard in FX research — removes multicollinearity.

    Factor 1 (Dollar Factor):     broad USD strength/weakness
    Factor 2 (EM Risk Factor):    emerging market risk appetite
    Factor 3 (Commodity Factor):  commodity currency co-movement
    Factor 4 (Residual):          remaining variation

    These become clean, uncorrelated FX features for ML models.
    """
    logger.info("Building PCA currency factors ...")

    fx_cols = []
    for cat in ["major", "emerging", "commodity_linked"]:
        for a in assets_cfg["fx"][cat]:
            if a["name"] in returns.columns:
                fx_cols.append(a["name"])

    if len(fx_cols) < 4:
        logger.warning("Not enough FX columns for PCA — skipping")
        return pd.DataFrame(index=returns.index)

    n_components = cfg["features"]["pca_n_components"]
    fx_returns   = returns[fx_cols].dropna()

    # Fit PCA on training data only (to avoid lookahead)
    train_end = pd.Timestamp(cfg["data"]["train_end_date"])
    train_idx = fx_returns.index[fx_returns.index <= train_end]

    pca = PCA(n_components=n_components, random_state=cfg["project"]["random_seed"])
    pca.fit(fx_returns.loc[train_idx])

    # Transform full dataset
    factors_array = pca.transform(fx_returns)
    factor_names  = [f"EXT_FX_FACTOR_{i+1}" for i in range(n_components)]
    factors_df    = pd.DataFrame(factors_array, index=fx_returns.index,
                                  columns=factor_names)

    # Explained variance
    exp_var = pca.explained_variance_ratio_
    logger.info(f"  PCA factors: {n_components} components explain "
                f"{exp_var.sum()*100:.1f}% of FX variance")
    for i, ev in enumerate(exp_var):
        logger.info(f"    Factor {i+1}: {ev*100:.1f}%")

    # Also add lagged factors
    lag_frames = [factors_df]
    for lag in [1, 2, 3, 5]:
        lagged = factors_df.shift(lag)
        lagged.columns = [f"{c}_lag{lag}" for c in factor_names]
        lag_frames.append(lagged)

    factors_full = pd.concat(lag_frames, axis=1)
    factors_full = factors_full.reindex(returns.index)

    # Save PCA model for reproducibility
    import joblib
    joblib.dump(pca, PROCESSED / "pca_fx_factors.pkl")
    logger.info(f"  PCA model saved to data/processed/pca_fx_factors.pkl")

    return factors_full


# ---------------------------------------------------------------------------
# 5. Carry Trade Features
# ---------------------------------------------------------------------------
def build_carry_features(returns: pd.DataFrame,
                          cfg: dict) -> pd.DataFrame:
    """
    Carry trade differential features.
    High-yield currency vs low-yield currency return differentials.
    Carry trade unwinding is a documented channel for capital flow into Bitcoin.

    Pairs (high yield vs low yield):
      USD/BRL - USD/JPY  (EM high yield vs safe haven)
      USD/TRY - USD/CHF  (EM high vol vs safe haven)
      USD/ZAR - EUR/USD  (EM yield vs major)
    """
    logger.info("Building carry trade features ...")
    frames = []
    carry_pairs = cfg["features"]["carry_trade_pairs"]
    available_lookup = {c.replace("/", ""): c for c in returns.columns}

    for pair in carry_pairs:
        hi, lo = pair
        hi = available_lookup.get(hi.replace("/", ""), hi)
        lo = available_lookup.get(lo.replace("/", ""), lo)
        if hi in returns.columns and lo in returns.columns:
            diff = returns[hi] - returns[lo]
            name_hi = hi.replace("/", "_")
            name_lo = lo.replace("/", "_")
            label   = f"EXT_CARRY_{name_hi}_minus_{name_lo}"

            frames.append(diff.rename(label))
            frames.append(diff.shift(1).rename(f"{label}_lag1"))
            frames.append(diff.rolling(21).sum().rename(f"{label}_mom21"))
            frames.append(diff.rolling(21).std().rename(f"{label}_rs21"))

    if not frames:
        logger.warning("No carry trade pairs found in data")
        return pd.DataFrame(index=returns.index)

    carry_df = pd.concat(frames, axis=1)
    logger.info(f"  Carry trade features: {carry_df.shape[1]} columns")
    return carry_df


# ---------------------------------------------------------------------------
# 6. EM Capital Flight Index (Novel Contribution)
# ---------------------------------------------------------------------------
def build_em_capital_flight_index(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Novel contribution: EM Capital Flight Index.

    Composite indicator of emerging market currency stress.
    When EM currencies collectively depreciate vs USD, capital may
    flow into Bitcoin as a store of value / alternative asset.

    Index = equal-weighted average of EM FX returns (USD appreciation = positive stress)

    This directly tests H2: FX-Bitcoin predictability is stronger
    during EM stress episodes.
    """
    logger.info("Building EM Capital Flight Index ...")

    em_candidates = ["USD/BRL", "USD/ZAR", "USD/TRY", "USD/INR", "USD/MXN", "USD/RUB"]
    em_available  = [c for c in em_candidates if c in returns.columns]

    if len(em_available) < 2:
        logger.warning("Not enough EM FX pairs for capital flight index")
        return pd.DataFrame(index=returns.index)

    frames = []

    # Simple average EM stress
    em_stress = returns[em_available].mean(axis=1)
    frames.append(em_stress.rename("EXT_EM_stress_index"))

    # Lagged stress
    for lag in [1, 2, 3, 5, 10]:
        frames.append(em_stress.shift(lag).rename(f"EXT_EM_stress_lag{lag}"))

    # Rolling stressed episodes (21-day smoothed)
    frames.append(em_stress.rolling(21).mean().rename("EXT_EM_stress_rm21"))
    frames.append(em_stress.rolling(21).std().rename("EXT_EM_stress_rs21"))

    # Cumulative stress (measures persistent EM weakness)
    cum_stress_21 = em_stress.rolling(21).sum()
    frames.append(cum_stress_21.rename("EXT_EM_stress_cum21"))

    # Extreme stress dummy (top 10th percentile of stress)
    stress_thresh = em_stress.quantile(0.90)
    frames.append((em_stress > stress_thresh).astype(int).rename("EXT_EM_stress_extreme"))

    # Individual EM currencies lagged
    for col in em_available:
        name = col.replace("/", "_")
        frames.append(returns[col].shift(1).rename(f"EXT_EM_{name}_lag1"))
        frames.append(returns[col].shift(2).rename(f"EXT_EM_{name}_lag2"))

    em_df = pd.concat(frames, axis=1)
    logger.info(f"  EM Capital Flight features: {em_df.shape[1]} columns "
                f"({len(em_available)} EM pairs used)")
    return em_df


# ---------------------------------------------------------------------------
# 7. Macro features
# ---------------------------------------------------------------------------
def build_macro_features(returns: pd.DataFrame,
                          assets_cfg: dict,
                          cfg: dict) -> pd.DataFrame:
    """
    Macro external determinants:
      VIX (fear gauge / volatility regime)
      S&P 500 (risk appetite / broad market)
      Gold (safe haven / store of value)
      WTI Oil (global growth / commodity)
      DXY (dollar index — broad USD strength)
      US 10Y Yield (risk-free rate / tightening signal)
      TED Spread, HY Spread (systemic risk — from FRED)
      Yield Curve (recession signal)
    """
    logger.info("Building macro features ...")

    macro_names = [a["name"] for a in assets_cfg["macro"]]
    macro_available = [c for c in macro_names if c in returns.columns]
    lags = [1, 3, 5, 10]
    windows = [21, 63]

    frames = []

    for col in macro_available:
        prefix = f"EXT_MACRO_{col.replace(' ', '_').replace('/', '_')}"
        s = returns[col]

        for lag in lags:
            frames.append(s.shift(lag).rename(f"{prefix}_lag{lag}"))
        for w in windows:
            frames.append(s.rolling(w).mean().rename(f"{prefix}_rm{w}"))
            frames.append(s.rolling(w).std().rename(f"{prefix}_rs{w}"))

    # VIX level (not return) as regime feature
    if "VIX" in returns.columns:
        # Reconstruct VIX level from returns is lossy; use the raw version if available
        vix_ret = returns["VIX"]
        frames.append(vix_ret.shift(1).rename("EXT_MACRO_vix_lag1"))
        frames.append(vix_ret.rolling(21).std().rename("EXT_MACRO_vix_rs21"))
        frames.append((vix_ret > 0).astype(int).rename("EXT_MACRO_vix_rising"))
        # VIX regime dummies (calm <20, normal 20-30, stress >30)
        # We use rolling changes as proxy for VIX levels
        vix_roll = vix_ret.rolling(5).mean()
        frames.append((vix_roll > vix_roll.quantile(0.67)).astype(int)
                       .rename("EXT_MACRO_vix_stress_regime"))
        frames.append((vix_roll < vix_roll.quantile(0.33)).astype(int)
                       .rename("EXT_MACRO_vix_calm_regime"))

    # Cross-asset features
    if "S&P 500" in returns.columns and "Gold" in returns.columns:
        # Risk-off signal: Gold up, S&P down
        risk_off = returns["Gold"] - returns["S&P 500"]
        frames.append(risk_off.rename("EXT_MACRO_risk_off_signal"))
        frames.append(risk_off.shift(1).rename("EXT_MACRO_risk_off_lag1"))

    if not frames:
        return pd.DataFrame(index=returns.index)

    macro_df = pd.concat(frames, axis=1)
    logger.info(f"  Macro features: {macro_df.shape[1]} columns")
    return macro_df


# ---------------------------------------------------------------------------
# 8. On-chain features
# ---------------------------------------------------------------------------
def build_onchain_features(combined: pd.DataFrame,
                            cfg: dict) -> pd.DataFrame:
    """
    On-chain Bitcoin features — tests H3 (orthogonal information).
    These capture network activity that FX markets don't reflect.

    Features:
      - Lagged hash rate (miner confidence / network security)
      - Lagged active addresses (adoption / demand signal)
      - Lagged exchange net flow (selling pressure indicator)
      - NVT ratio (valuation relative to network activity)
      - SOPR (profitability of moved coins)
    """
    logger.info("Building on-chain features ...")

    onchain_cols = [
        c for c in combined.columns
        if c.startswith("btc_") and c not in {"btc_market_cap"}
    ]
    if not onchain_cols:
        logger.warning("No on-chain features found — skipping")
        return pd.DataFrame(index=combined.index)

    lags = [1, 3, 5]
    frames = []

    for col in onchain_cols:
        s = combined[col].dropna()
        for lag in lags:
            frames.append(s.shift(lag).rename(f"EXT_ONCHAIN_{col}_lag{lag}"))
        frames.append(s.rolling(7).mean().rename(f"EXT_ONCHAIN_{col}_rm7"))
        frames.append(s.rolling(30).mean().rename(f"EXT_ONCHAIN_{col}_rm30"))

    # Special: exchange net flow direction (positive = selling pressure)
    if "btc_exchange_net_flow" in combined.columns:
        net = combined["btc_exchange_net_flow"]
        frames.append((net > 0).astype(int).rename("EXT_ONCHAIN_net_outflow_dummy"))
        frames.append(net.rolling(7).mean().rename("EXT_ONCHAIN_net_flow_rm7"))

    onchain_df = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=combined.index)
    onchain_df = onchain_df.reindex(combined.index)
    logger.info(f"  On-chain features: {onchain_df.shape[1]} columns")
    return onchain_df


# ---------------------------------------------------------------------------
# 9. Sentiment features
# ---------------------------------------------------------------------------
def build_sentiment_features(combined: pd.DataFrame,
                               cfg: dict) -> pd.DataFrame:
    """
    Sentiment external determinants:
      - Crypto Fear & Greed Index (level + change + regime)
      - Google Trends BTC search volume (attention proxy)
    """
    logger.info("Building sentiment features ...")

    frames = []
    lags = [1, 3, 5]

    # Fear & Greed Index
    if "fear_greed_index" in combined.columns:
        fg = combined["fear_greed_index"]
        for lag in lags:
            frames.append(fg.shift(lag).rename(f"EXT_SENT_fear_greed_lag{lag}"))
        # Change in fear/greed
        frames.append(fg.diff(1).rename("EXT_SENT_fear_greed_delta"))
        # Extreme fear dummy (<20) and extreme greed (>80)
        frames.append((fg < 20).astype(int).rename("EXT_SENT_extreme_fear"))
        frames.append((fg > 80).astype(int).rename("EXT_SENT_extreme_greed"))
        # Rolling mean
        frames.append(fg.rolling(7).mean().rename("EXT_SENT_fear_greed_rm7"))

    # Google Trends
    trends_cols = [c for c in combined.columns if c.startswith("trends_")]
    for col in trends_cols:
        s = combined[col]
        frames.append(s.shift(1).rename(f"EXT_SENT_{col}_lag1"))
        frames.append(s.diff(1).rename(f"EXT_SENT_{col}_delta"))
        frames.append(s.rolling(7).mean().rename(f"EXT_SENT_{col}_rm7"))

    if not frames:
        logger.warning("No sentiment features found — skipping")
        return pd.DataFrame(index=combined.index)

    sent_df = pd.concat(frames, axis=1)
    sent_df = sent_df.reindex(combined.index)
    logger.info(f"  Sentiment features: {sent_df.shape[1]} columns")
    return sent_df


# ---------------------------------------------------------------------------
# 10. Regime & structural break features
# ---------------------------------------------------------------------------
def build_regime_features(returns: pd.DataFrame,
                           combined: pd.DataFrame,
                           prices: pd.DataFrame,
                           cfg: dict) -> pd.DataFrame:
    """
    Regime indicator features:
      - VIX-based regime dummies (already in combined as dummy_*)
      - ETF structural break dummy
      - COVID window dummy
      - Ukraine war dummy
      - Bitcoin bull/bear/sideways regime
    """
    logger.info("Building regime features ...")
    frames = []

    # Copy existing dummies
    dummy_cols = [c for c in combined.columns if c.startswith("dummy_")]
    for col in dummy_cols:
        frames.append(combined[col].rename(f"REGIME_{col}"))

    btc_ret = returns["Bitcoin"]
    btc_price = prices["Bitcoin"].reindex(returns.index)
    ma_200 = btc_price.rolling(200).mean()
    price_vs_ma = (btc_price / ma_200 - 1)
    frames.append((price_vs_ma > 0.10).astype(int).rename("REGIME_btc_bull_trend"))
    frames.append((price_vs_ma < -0.10).astype(int).rename("REGIME_btc_bear_trend"))

    # Volatility regime (high vol = top 30%)
    vol_21   = btc_ret.rolling(21).std()
    high_vol = (vol_21 > vol_21.rolling(252).quantile(0.70)).astype(int)
    frames.append(high_vol.rename("REGIME_high_vol"))
    frames.append((vol_21 < vol_21.rolling(252).quantile(0.30)).astype(int)
                  .rename("REGIME_low_vol"))

    regime_df = pd.concat(frames, axis=1)
    regime_df = regime_df.reindex(returns.index)
    logger.info(f"  Regime features: {regime_df.shape[1]} columns")
    return regime_df


# ---------------------------------------------------------------------------
# 11. Assemble final feature sets
# ---------------------------------------------------------------------------
def assemble_feature_sets(
    internal: pd.DataFrame,
    fx: pd.DataFrame,
    pca: pd.DataFrame,
    carry: pd.DataFrame,
    em_index: pd.DataFrame,
    macro: pd.DataFrame,
    onchain: pd.DataFrame,
    sentiment: pd.DataFrame,
    regime: pd.DataFrame,
    targets: pd.DataFrame,
    cfg: dict,
) -> dict[str, pd.DataFrame]:
    """
    Assemble feature sets aligned to the EDA findings:
      - internal_only       : autoregressive BTC baseline
      - macro_only          : pure macro/risk benchmark
      - fx_only             : FX channel in isolation
      - macro_fx            : external market information only
      - internal_macro      : internal + macro benchmark
      - internal_fx         : internal + FX
      - internal_macro_fx   : internal + macro + FX
      - augmented           : internal_macro_fx + on-chain + sentiment
    """
    logger.info("Assembling feature sets ...")

    fx_block = pd.concat([fx, pca, carry, em_index], axis=1)
    macro_block = pd.concat([macro, regime], axis=1)
    aux_block = pd.concat([onchain, sentiment], axis=1)

    feature_sets = {
        "internal_only": internal,
        "macro_only": macro_block,
        "fx_only": fx_block,
        "macro_fx": pd.concat([macro_block, fx_block], axis=1),
        "internal_macro": pd.concat([internal, macro_block], axis=1),
        "internal_fx": pd.concat([internal, fx_block], axis=1),
        "internal_macro_fx": pd.concat([internal, macro_block, fx_block], axis=1),
        "augmented": pd.concat([internal, macro_block, fx_block, aux_block], axis=1),
    }

    train_end   = pd.Timestamp(cfg["data"]["train_end_date"])
    test_start  = pd.Timestamp(cfg["data"]["test_start_date"])

    results = {}
    summary_rows = []

    for name, features in feature_sets.items():
        # Align with targets
        combined_df = pd.concat([features, targets], axis=1)

        # Drop rows where ANY target is NaN
        target_cols = [c for c in targets.columns if c in combined_df.columns]
        combined_df = combined_df.dropna(subset=["btc_return_1d"])

        # Train / test split (temporal — no shuffle)
        train = combined_df[combined_df.index <= train_end]
        test  = combined_df[combined_df.index >= test_start]

        # Drop columns that are too sparse inside their usable training history,
        # but do not punish legitimate late-start series such as Fear & Greed.
        drop_cols = []
        for col in train.columns:
            if col in target_cols:
                continue
            series = train[col]
            non_na = series.dropna()
            if non_na.empty:
                drop_cols.append(col)
                continue
            first_valid = series.first_valid_index()
            last_valid = series.last_valid_index()
            usable = series.loc[first_valid:last_valid]
            if usable.isna().mean() > 0.05:
                drop_cols.append(col)
        # Never drop target columns
        if drop_cols:
            train = train.drop(columns=drop_cols)
            test  = test.drop(columns=drop_cols, errors="ignore")

        # Fill remaining interior NaNs without introducing future information
        train = train.ffill()
        test = test.ffill()

        feature_cols = [c for c in train.columns if c not in target_cols]

        results[name] = {
            "train": train,
            "test":  test,
            "feature_cols": feature_cols,
            "target_cols":  target_cols,
        }

        summary_rows.append({
            "feature_set":    name,
            "n_features":     len(feature_cols),
            "n_train":        len(train),
            "n_test":         len(test),
            "train_start":    str(train.index.min().date()),
            "train_end":      str(train.index.max().date()),
            "test_start":     str(test.index.min().date()),
            "test_end":       str(test.index.max().date()),
        })

        logger.info(f"  {name:20s} → {len(feature_cols):4d} features | "
                    f"train={len(train):,} | test={len(test):,}")

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(PROCESSED / "feature_set_summary.csv", index=False)

    return results


# ---------------------------------------------------------------------------
# 12. Scale features + save
# ---------------------------------------------------------------------------
def scale_and_save(feature_sets: dict, cfg: dict) -> None:
    """
    Apply RobustScaler (robust to outliers) to each feature set.
    Fitted on training data only. Saved for downstream use.
    """
    logger.info("Scaling features and saving to data/processed/ ...")
    import joblib

    target_keywords = ["btc_return", "btc_vol", "btc_direction"]

    for name, data in feature_sets.items():
        train = data["train"]
        test  = data["test"]
        fcols = data["feature_cols"]

        scaler = RobustScaler()
        train_scaled = train.copy()
        test_scaled  = test.copy()

        # Scale only feature columns (not targets)
        train_scaled[fcols] = scaler.fit_transform(train[fcols])
        test_scaled[fcols]  = scaler.transform(test[fcols])

        # Save
        train.to_csv(PROCESSED / f"{name}_train.csv")
        test.to_csv(PROCESSED  / f"{name}_test.csv")
        train_scaled.to_csv(PROCESSED / f"{name}_train_scaled.csv")
        test_scaled.to_csv(PROCESSED  / f"{name}_test_scaled.csv")
        joblib.dump(scaler, PROCESSED / f"{name}_scaler.pkl")

        # Save feature names list
        pd.Series(fcols).to_csv(
            PROCESSED / f"{name}_feature_names.csv", index=False, header=["feature"]
        )

    logger.success(f"All feature sets saved to {PROCESSED}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    logger.info("=" * 60)
    logger.info("BTC-FX Research — Step 4 & 5: Feature Engineering")
    logger.info("=" * 60)

    cfg, assets_cfg = load_config()

    # Load interim data
    logger.info("Loading interim data ...")
    returns  = pd.read_csv(INTERIM / "returns.csv",   index_col=0, parse_dates=True)
    prices   = pd.read_csv(INTERIM / "prices_clean.csv", index_col=0, parse_dates=True)
    combined = pd.read_csv(INTERIM / "combined.csv",  index_col=0, parse_dates=True)

    logger.info(f"Returns: {returns.shape} | Combined: {combined.shape}")

    # Build targets
    targets = build_volatility_targets(returns)

    # Build feature groups
    internal  = build_internal_features(returns, prices, cfg)
    fx        = build_fx_features(returns, assets_cfg, cfg)
    pca       = build_pca_factors(returns, assets_cfg, cfg)
    carry     = build_carry_features(returns, cfg)
    em_index  = build_em_capital_flight_index(returns)
    macro     = build_macro_features(returns, assets_cfg, cfg)
    onchain   = build_onchain_features(combined, cfg)
    sentiment = build_sentiment_features(combined, cfg)
    regime    = build_regime_features(returns, combined, prices, cfg)

    # Feature count summary
    logger.info("")
    logger.info("Feature Group Summary:")
    logger.info("-" * 45)
    for label, df in [
        ("Internal (BTC)",         internal),
        ("FX (External)",          fx),
        ("PCA FX Factors",         pca),
        ("Carry Trade",            carry),
        ("EM Capital Flight",      em_index),
        ("Macro",                  macro),
        ("On-Chain",               onchain),
        ("Sentiment",              sentiment),
        ("Regime",                 regime),
        ("TARGETS",                targets),
    ]:
        logger.info(f"  {label:25s}: {df.shape[1]:4d} columns")

    # Assemble feature sets
    feature_sets = assemble_feature_sets(
        internal, fx, pca, carry, em_index, macro, onchain, sentiment, regime,
        targets, cfg
    )

    # Scale and save
    scale_and_save(feature_sets, cfg)

    # Final summary
    logger.info("")
    logger.info("=" * 60)
    logger.success("Feature engineering complete.")
    logger.info("")
    logger.info("Feature sets saved to data/processed/:")
    logger.info("  internal_only      — BTC autoregressive baseline")
    logger.info("  macro_only         — macro/risk benchmark")
    logger.info("  fx_only            — FX in isolation")
    logger.info("  macro_fx           — external market information")
    logger.info("  internal_macro     — internal + macro")
    logger.info("  internal_fx        — internal + FX")
    logger.info("  internal_macro_fx  — internal + macro + FX")
    logger.info("  augmented          — internal_macro_fx + on-chain + sentiment")
    logger.info("")
    logger.info("Next: python -m src.models.econometric or make models")


if __name__ == "__main__":
    main()
