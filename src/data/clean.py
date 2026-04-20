"""
clean.py — Data cleaning pipeline
=====================================
Reads raw data from data/raw/, applies cleaning steps, and writes
to data/interim/. Key operations:

  1. Date alignment          — common calendar across all assets
  2. Missing value handling  — forward-fill, backward-fill, drop if >5%
  3. Outlier detection       — Z-score flagging (|z| > 5 = data error)
  4. Return calculation      — log returns (stationary series)
  5. Data quality report     — completeness, stationarity (ADF/KPSS)
  6. Structural break flag   — adds ETF dummy variable

All parameters from config/settings.yaml.

Run:
    python -m src.data.clean
    make data
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "settings.yaml"
RAW_PATH = ROOT / "data" / "raw"
INTERIM_PATH = ROOT / "data" / "interim"
INTERIM_PATH.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Step 1: Load all raw data
# ---------------------------------------------------------------------------
def load_raw_data(cfg: dict) -> dict[str, pd.DataFrame]:
    """Load all raw CSVs into a dictionary of DataFrames."""
    logger.info("Loading raw data ...")
    data = {}

    files = {
        "prices": RAW_PATH / "yahoo_close_prices.csv",
        "fred": RAW_PATH / "fred_macro.csv",
        "onchain": RAW_PATH / "coinmetrics_onchain.csv",
        "fear_greed": RAW_PATH / "fear_greed_index.csv",
        "google_trends": RAW_PATH / "google_trends.csv",
    }

    for key, path in files.items():
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
            df.index.name = "date"
            data[key] = df
            logger.info(f"  Loaded {key}: {df.shape}")
        else:
            logger.warning(f"  {key} not found at {path} — skipping")

    return data


# ---------------------------------------------------------------------------
# Step 2: Align all data to a common business-day calendar
# ---------------------------------------------------------------------------
def align_dates(data: dict[str, pd.DataFrame], cfg: dict) -> dict[str, pd.DataFrame]:
    """Align all datasets to a common daily date range."""
    logger.info("Aligning dates ...")

    start = pd.Timestamp(cfg["data"]["start_date"])
    end = pd.Timestamp(cfg["data"]["end_date"])

    # Use calendar days (crypto trades 7 days/week)
    full_index = pd.date_range(start=start, end=end, freq="D")

    aligned = {}
    for key, df in data.items():
        df = df[~df.index.duplicated(keep="first")]
        df = df.reindex(full_index)
        aligned[key] = df

    logger.info(f"  Common index: {full_index[0].date()} → {full_index[-1].date()} "
                f"({len(full_index)} days)")
    return aligned


# ---------------------------------------------------------------------------
# Step 3: Handle missing values
# ---------------------------------------------------------------------------
def handle_missing(data: dict[str, pd.DataFrame], cfg: dict) -> dict[str, pd.DataFrame]:
    """
    Handle missing values per asset:
      - FX / prices: forward-fill (markets closed = last known price)
      - On-chain / macro: forward-fill then back-fill
      - Drop columns with > max_missing_pct missing after filling
    """
    max_missing = cfg["data"]["max_missing_pct"]
    min_obs = cfg["data"]["min_observations"]
    logger.info(f"Handling missing values (threshold: {max_missing*100:.0f}%) ...")

    cleaned = {}
    for key, df in data.items():
        if key == "prices":
            df_filled = df.ffill()
        elif key in {"fred", "onchain", "fear_greed", "google_trends"}:
            # Forward-only fill avoids importing future information into the past.
            df_filled = df.ffill()
        else:
            df_filled = df.copy()

        # Drop columns that are too sparse in usable history or have too few observations.
        to_drop = []
        stats_rows = []
        for col in df_filled.columns:
            series = df_filled[col]
            non_na = series.dropna()
            if len(non_na) < min_obs:
                to_drop.append(col)
                continue

            first_valid = series.first_valid_index()
            last_valid = series.last_valid_index()
            if first_valid is None or last_valid is None:
                to_drop.append(col)
                continue

            in_sample = series.loc[first_valid:last_valid]
            interior_missing = in_sample.isna().mean()
            stats_rows.append((col, interior_missing, len(non_na)))
            if interior_missing > max_missing:
                to_drop.append(col)

        if to_drop:
            logger.warning(f"  {key}: dropping {len(to_drop)} columns "
                           f"(insufficient usable history): {to_drop}")
            df_filled = df_filled.drop(columns=to_drop)

        # Report remaining NaNs
        remaining_nan = df_filled.isna().sum().sum()
        if remaining_nan > 0:
            logger.warning(f"  {key}: {remaining_nan} NaNs remain after fill")

        cleaned[key] = df_filled
        avg_missing = np.mean([row[1] for row in stats_rows]) * 100 if stats_rows else 0.0
        logger.info(f"  {key}: {df_filled.shape}, "
                    f"{avg_missing:.2f}% avg interior missing after fill")

    return cleaned


# ---------------------------------------------------------------------------
# Step 4: Outlier detection and flagging
# ---------------------------------------------------------------------------
def detect_outliers(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Flag extreme price outliers using Z-score on log returns.
    |Z| > 5 is almost certainly a data error (not a real market move).
    Replaces outlier returns with NaN, then forward-fills.
    """
    logger.info("Detecting and handling outliers ...")

    log_ret = np.log(prices / prices.shift(1))
    valid_ret = log_ret.iloc[1:].copy()
    z_scores = (valid_ret - valid_ret.mean()) / valid_ret.std(ddof=0)
    mask = z_scores.abs() > 5

    outlier_counts = mask.sum(axis=0)
    total_outliers = outlier_counts.sum()

    if total_outliers > 0:
        logger.warning(f"  Found {total_outliers} extreme outliers (|Z|>5) "
                       f"across {(outlier_counts > 0).sum()} assets")

        log_ret_clean = log_ret.copy()
        log_ret_clean.iloc[1:] = log_ret_clean.iloc[1:].mask(mask)
        log_ret_clean = log_ret_clean.ffill()

        # Reconstruct price from first valid price + cleaned returns
        prices_clean = prices.copy()
        for col in prices.columns:
            if outlier_counts.get(col, 0) > 0:
                first_valid = prices[col].first_valid_index()
                if first_valid is None:
                    continue

                reconstructed = prices[col].copy()
                running = log_ret_clean.loc[first_valid:, col].fillna(0).cumsum()
                anchor = prices.loc[first_valid, col]
                reconstructed.loc[first_valid:] = np.exp(running) * anchor
                reconstructed.loc[:first_valid] = prices.loc[:first_valid, col]
                prices_clean[col] = reconstructed
    else:
        prices_clean = prices.copy()
        logger.info("  No extreme outliers detected")

    return prices_clean


# ---------------------------------------------------------------------------
# Step 5: Calculate returns
# ---------------------------------------------------------------------------
def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute log returns: r_t = ln(P_t / P_{t-1})
    Log returns are:
      - Additive over time (compounding)
      - More normally distributed than simple returns
      - Standard in financial econometrics
    """
    logger.info("Calculating log returns ...")
    log_returns = np.log(prices / prices.shift(1))

    # Drop the first row (NaN from shift)
    log_returns = log_returns.iloc[1:]

    logger.info(f"  Returns shape: {log_returns.shape}")
    return log_returns


def transform_auxiliary_data(df: pd.DataFrame, transformation: str) -> pd.DataFrame:
    """Transform non-price series with rules appropriate to their data type."""
    numeric = df.select_dtypes(include=np.number).copy()
    if numeric.empty:
        return numeric

    if transformation == "diff":
        return numeric.diff().iloc[1:]

    if transformation == "logdiff":
        out = pd.DataFrame(index=numeric.index[1:])
        for col in numeric.columns:
            series = numeric[col]
            if (series > 0).all():
                out[col] = np.log(series / series.shift(1)).iloc[1:]
            else:
                out[col] = series.diff().iloc[1:]
        return out

    raise ValueError(f"Unknown transformation: {transformation}")


# ---------------------------------------------------------------------------
# Step 6: Stationarity tests
# ---------------------------------------------------------------------------
def test_stationarity(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Run ADF and KPSS tests on all return series.
    Returns a summary DataFrame with test statistics and p-values.

    ADF null: series has unit root (non-stationary)
    KPSS null: series is stationary

    A series is considered stationary if:
      - ADF p-value < 0.05 (reject unit root)
      - KPSS p-value > 0.05 (fail to reject stationarity)
    """
    logger.info("Running stationarity tests (ADF + KPSS) ...")
    results = []

    for col in returns.columns:
        series = returns[col].dropna()
        if len(series) < 50:
            continue

        try:
            # ADF test
            adf_stat, adf_p, adf_lags, *_ = adfuller(series, autolag="AIC")

            # KPSS test
            kpss_stat, kpss_p, kpss_lags, _ = kpss(series, regression="c", nlags="auto")

            is_stationary = (adf_p < 0.05) and (kpss_p > 0.05)

            results.append({
                "asset": col,
                "adf_stat": round(adf_stat, 4),
                "adf_pval": round(adf_p, 4),
                "adf_lags": adf_lags,
                "kpss_stat": round(kpss_stat, 4),
                "kpss_pval": round(kpss_p, 4),
                "kpss_lags": kpss_lags,
                "is_stationary": is_stationary,
                "n_obs": len(series),
            })

        except Exception as e:
            logger.warning(f"  Stationarity test failed for {col}: {e}")

    results_df = pd.DataFrame(results)

    n_stationary = results_df["is_stationary"].sum()
    n_total = len(results_df)
    logger.info(f"  Stationarity: {n_stationary}/{n_total} series confirmed stationary")

    non_stationary = results_df[~results_df["is_stationary"]]["asset"].tolist()
    if non_stationary:
        logger.warning(f"  Non-stationary series: {non_stationary}")

    return results_df


# ---------------------------------------------------------------------------
# Step 7: Add structural break dummy variable
# ---------------------------------------------------------------------------
def add_structural_dummies(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Add dummy variables for key structural breaks:
      - etf_era      : 1 after Bitcoin ETF approval (2024-01-10)
      - covid_shock  : 1 during COVID crash window (2020-03-01 to 2020-06-01)
      - ukraine_war  : 1 after Russia invasion (2022-02-24 onwards)
    These will be used as regime features and for Chow break tests.
    """
    logger.info("Adding structural break dummy variables ...")

    etf_date = pd.Timestamp(cfg["data"]["structural_break_date"])
    df["dummy_etf_era"] = (df.index >= etf_date).astype(int)

    df["dummy_covid"] = (
        (df.index >= "2020-03-01") & (df.index <= "2020-06-01")
    ).astype(int)

    df["dummy_ukraine"] = (df.index >= "2022-02-24").astype(int)

    logger.info(f"  ETF era: {df['dummy_etf_era'].sum()} days post-2024-01-10")
    logger.info(f"  COVID window: {df['dummy_covid'].sum()} days")
    logger.info(f"  Ukraine war: {df['dummy_ukraine'].sum()} days post-2022-02-24")

    return df


# ---------------------------------------------------------------------------
# Step 8: Data quality report
# ---------------------------------------------------------------------------
def write_quality_report(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    stationarity: pd.DataFrame,
) -> None:
    """Write a plain-text data quality report to results/tables/."""
    report_path = ROOT / "results" / "tables"
    report_path.mkdir(parents=True, exist_ok=True)

    lines = [
        "=" * 60,
        "DATA QUALITY REPORT",
        f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "PRICE DATA SUMMARY",
        "-" * 40,
        f"  Assets: {prices.shape[1]}",
        f"  Date range: {prices.index.min().date()} → {prices.index.max().date()}",
        f"  Observations: {len(prices):,}",
        f"  Missing values: {prices.isna().sum().sum():,}",
        "",
        "RETURNS SUMMARY",
        "-" * 40,
        f"  Assets: {returns.shape[1]}",
        f"  Observations: {len(returns):,}",
    ]

    for col in returns.columns:
        s = returns[col].dropna()
        lines.append(
            f"  {col:30s}  mean={s.mean():.4f}  std={s.std():.4f}  "
            f"skew={s.skew():.2f}  kurt={s.kurtosis():.2f}"
        )

    lines += [
        "",
        "STATIONARITY TESTS (ADF + KPSS)",
        "-" * 40,
    ]

    if not stationarity.empty:
        for _, row in stationarity.iterrows():
            status = "✓ STATIONARY" if row["is_stationary"] else "✗ NON-STATIONARY"
            lines.append(
                f"  {row['asset']:30s}  ADF p={row['adf_pval']:.3f}  "
                f"KPSS p={row['kpss_pval']:.3f}  {status}"
            )

    lines += ["", "=" * 60]

    report_text = "\n".join(lines)
    out_path = report_path / "02_data_quality_report.txt"
    with open(out_path, "w") as f:
        f.write(report_text)

    logger.info(f"Quality report saved: {out_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    logger.info("=" * 60)
    logger.info("BTC-FX Research — Step 2: Data Cleaning")
    logger.info("=" * 60)

    cfg = load_config()

    # 1. Load raw
    data = load_raw_data(cfg)

    if "prices" not in data or data["prices"].empty:
        logger.error("Price data missing — run collect.py first")
        return

    # 2. Align dates
    data = align_dates(data, cfg)

    # 3. Handle missing values
    data = handle_missing(data, cfg)

    # 4. Outlier detection on prices
    prices_clean = detect_outliers(data["prices"])

    # 5. Calculate log returns
    returns = calculate_returns(prices_clean)

    # 6. Stationarity tests
    stationarity = test_stationarity(returns)

    # 7. Merge all data into a combined interim dataset
    logger.info("Assembling combined interim dataset ...")

    combined = returns.copy()

    # Add FRED macro
    if "fred" in data and not data["fred"].empty:
        fred_returns = transform_auxiliary_data(data["fred"], "diff")
        combined = combined.join(fred_returns, how="left", rsuffix="_fred")

    # Add on-chain (normalised differences, not prices)
    if "onchain" in data and not data["onchain"].empty:
        onchain = data["onchain"].select_dtypes(include=np.number)
        onchain_diff = transform_auxiliary_data(onchain, "logdiff")
        combined = combined.join(onchain_diff, how="left")

    # Add Fear & Greed (level, not return — it's already a score 0-100)
    if "fear_greed" in data and not data["fear_greed"].empty:
        fg = data["fear_greed"][["fear_greed_index"]].copy()
        combined = combined.join(fg, how="left")

    # Add Google Trends (normalised level)
    if "google_trends" in data and not data["google_trends"].empty:
        gt = data["google_trends"].copy()
        combined = combined.join(gt, how="left")

    # 8. Add structural break dummies
    combined = add_structural_dummies(combined, cfg)

    # 9. Drop rows where Bitcoin return is NaN (target variable)
    btc_col = "Bitcoin"
    if btc_col in combined.columns:
        before = len(combined)
        combined = combined.dropna(subset=[btc_col])
        logger.info(f"Dropped {before - len(combined)} rows with missing BTC returns")

    # 10. Save outputs
    logger.info("Saving interim data ...")

    prices_clean.to_csv(INTERIM_PATH / "prices_clean.csv")
    returns.to_csv(INTERIM_PATH / "returns.csv")
    combined.to_csv(INTERIM_PATH / "combined.csv")
    stationarity.to_csv(INTERIM_PATH / "stationarity_tests.csv", index=False)

    # 11. Quality report
    write_quality_report(prices_clean, returns, stationarity)

    # 12. Summary
    logger.info("")
    logger.info("Cleaning Summary:")
    logger.info("-" * 40)
    logger.success(f"  prices_clean.csv  : {prices_clean.shape}")
    logger.success(f"  returns.csv       : {returns.shape}")
    logger.success(f"  combined.csv      : {combined.shape}")
    logger.success(f"  stationarity.csv  : {stationarity.shape}")
    logger.info("")
    logger.success("Data cleaning complete. Interim data saved to data/interim/")
    logger.info("Next: run python -m src.features.build or make features")


if __name__ == "__main__":
    main()
