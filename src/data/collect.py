"""
collect.py — Data collection pipeline
=======================================
Fetches all asset data from multiple sources:
  - Yahoo Finance  : BTC, FX pairs, macro (prices)
  - FRED API       : macro series (TED spread, yield curve, credit spreads)
  - CoinMetrics    : on-chain Bitcoin metrics (free community API)
  - Alternative.me : Crypto Fear & Greed Index
  - pytrends       : Google Trends BTC search volume

All parameters from config/settings.yaml and config/assets.yaml.
Saves raw data to data/raw/ — never modified after this step.

Run:
    python -m src.data.collect
    make data
"""

import time
import json
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import yaml
import yfinance as yf
from loguru import logger

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "settings.yaml"
ASSETS_PATH = ROOT / "config" / "assets.yaml"
RAW_PATH = ROOT / "data" / "raw"
RAW_PATH.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------
def load_config() -> tuple[dict, dict]:
    with open(CONFIG_PATH) as f:
        settings = yaml.safe_load(f)
    with open(ASSETS_PATH) as f:
        assets = yaml.safe_load(f)
    return settings, assets


# ---------------------------------------------------------------------------
# Yahoo Finance collector
# ---------------------------------------------------------------------------
class YahooCollector:
    """Fetches OHLCV data from Yahoo Finance for all price-based assets."""

    def __init__(self, settings: dict, assets: dict):
        self.start = settings["data"]["start_date"]
        self.end = settings["data"]["end_date"]
        self.assets = assets

    def _get_tickers(self) -> list[tuple[str, str, str]]:
        """Return list of (ticker, name, category) tuples."""
        tickers = []

        # Target: Bitcoin
        for a in self.assets["target"]:
            tickers.append((a["ticker"], a["name"], a["category"]))

        # FX pairs
        for category in ["major", "emerging", "commodity_linked"]:
            for a in self.assets["fx"][category]:
                tickers.append((a["ticker"], a["name"], a["category"]))

        # Macro
        for a in self.assets["macro"]:
            tickers.append((a["ticker"], a["name"], a["category"]))

        return tickers

    def collect(self) -> pd.DataFrame:
        """Download all Yahoo Finance assets and save individually."""
        tickers = self._get_tickers()
        logger.info(f"Collecting {len(tickers)} assets from Yahoo Finance "
                    f"({self.start} → {self.end})")

        all_close = {}
        all_volume = {}
        failed = []

        for ticker, name, category in tickers:
            try:
                logger.info(f"  Fetching {name} ({ticker}) ...")
                raw = yf.download(
                    ticker,
                    start=self.start,
                    end=self.end,
                    progress=False,
                    auto_adjust=True,
                )

                if raw.empty:
                    logger.warning(f"  No data returned for {ticker}")
                    failed.append(ticker)
                    continue

                # Flatten MultiIndex columns if present
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)

                close = raw["Close"].rename(name)
                all_close[name] = close

                if "Volume" in raw.columns:
                    vol = raw["Volume"].rename(f"{name}_volume")
                    all_volume[name] = vol

                # Save individual raw file
                out_path = RAW_PATH / f"{ticker.replace('=', '_').replace('^', '')}.csv"
                raw.to_csv(out_path)

                time.sleep(0.3)  # be polite to Yahoo Finance

            except Exception as e:
                logger.error(f"  Failed {ticker}: {e}")
                failed.append(ticker)

        # Combine all close prices
        close_df = pd.DataFrame(all_close)
        close_df.index = pd.to_datetime(close_df.index)
        close_df.index.name = "date"

        volume_df = pd.DataFrame(all_volume)
        volume_df.index = pd.to_datetime(volume_df.index)
        volume_df.index.name = "date"

        # Save combined
        close_df.to_csv(RAW_PATH / "yahoo_close_prices.csv")
        volume_df.to_csv(RAW_PATH / "yahoo_volume.csv")

        logger.success(f"Yahoo Finance: collected {len(all_close)} assets, "
                       f"{len(failed)} failed: {failed}")
        return close_df


# ---------------------------------------------------------------------------
# FRED collector
# ---------------------------------------------------------------------------
class FREDCollector:
    """Fetches macro series from FRED (Federal Reserve Economic Data)."""

    BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    def __init__(self, settings: dict, assets: dict):
        self.start = settings["data"]["start_date"]
        self.end = settings["data"]["end_date"]
        self.series = assets.get("fred", [])

    def _fetch_series(self, series_id: str) -> pd.Series:
        """Fetch a single FRED series without API key (public CSV endpoint)."""
        url = f"{self.BASE_URL}?id={series_id}"
        params = {
            "vintage_date": self.end,
        }
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()

        from io import StringIO
        df = pd.read_csv(StringIO(resp.text), index_col=0, parse_dates=True)
        df.columns = [series_id]
        df = df[df.index >= self.start]
        df = df[df.index <= self.end]
        # FRED uses "." for missing values
        df = df.replace(".", np.nan)
        df = df.astype(float)
        return df[series_id]

    def collect(self) -> pd.DataFrame:
        """Download all FRED series."""
        logger.info(f"Collecting {len(self.series)} FRED series ...")
        results = {}
        failed = []

        for s in self.series:
            sid = s["series_id"]
            name = s["name"]
            try:
                logger.info(f"  Fetching {name} ({sid}) ...")
                series = self._fetch_series(sid)
                results[name] = series
                time.sleep(0.5)
            except Exception as e:
                logger.warning(f"  FRED {sid} failed: {e} — skipping")
                failed.append(sid)

        if not results:
            logger.warning("No FRED data collected — continuing without it")
            return pd.DataFrame()

        df = pd.DataFrame(results)
        df.index.name = "date"
        df.to_csv(RAW_PATH / "fred_macro.csv")

        logger.success(f"FRED: collected {len(results)} series, "
                       f"{len(failed)} failed: {failed}")
        return df


# ---------------------------------------------------------------------------
# CoinMetrics on-chain collector
# ---------------------------------------------------------------------------
class CoinMetricsCollector:
    """
    Fetches Bitcoin on-chain metrics from CoinMetrics Community API.
    Free tier — no API key required.
    Docs: https://docs.coinmetrics.io/api/v4
    """

    BASE_URL = "https://community-api.coinmetrics.io/v4"

    # Metrics available on free community tier
    FREE_METRICS = [
        "HashRate",           # Network hash rate
        "AdrActCnt",          # Active addresses
        "TxCnt",              # Transaction count
        "NVTAdj",             # NVT ratio (adjusted)
        "SplyAct1yr",         # Supply active in last year (HODLing proxy)
        "FlowInExNtv",        # Exchange inflow (native units)
        "FlowOutExNtv",       # Exchange outflow (native units)
        "CapMrktCurUSD",      # Market cap
        "VtyDayRet30d",       # 30-day realised volatility
    ]

    def __init__(self, settings: dict):
        self.start = settings["data"]["start_date"]
        self.end = settings["data"]["end_date"]

    def collect(self) -> pd.DataFrame:
        """Fetch on-chain metrics for Bitcoin."""
        logger.info("Collecting Bitcoin on-chain metrics from CoinMetrics ...")

        metrics_str = ",".join(self.FREE_METRICS)
        url = f"{self.BASE_URL}/timeseries/asset-metrics"
        params = {
            "assets": "btc",
            "metrics": metrics_str,
            "start_time": self.start,
            "end_time": self.end,
            "frequency": "1d",
            "page_size": 10000,
        }

        try:
            resp = requests.get(url, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()

            rows = data.get("data", [])
            if not rows:
                logger.warning("CoinMetrics returned no data")
                return pd.DataFrame()

            df = pd.DataFrame(rows)
            df["time"] = pd.to_datetime(df["time"])
            df = df.set_index("time")
            df.index.name = "date"

            # Drop asset column
            if "asset" in df.columns:
                df = df.drop(columns=["asset"])

            # Convert to numeric
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            # Rename for clarity
            rename_map = {
                "HashRate": "btc_hash_rate",
                "AdrActCnt": "btc_active_addresses",
                "TxCnt": "btc_tx_count",
                "NVTAdj": "btc_nvt_ratio",
                "SplyAct1yr": "btc_supply_active_1yr",
                "FlowInExNtv": "btc_exchange_inflow",
                "FlowOutExNtv": "btc_exchange_outflow",
                "CapMrktCurUSD": "btc_market_cap",
                "VtyDayRet30d": "btc_realized_vol_30d",
            }
            df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

            # Net exchange flow (inflow - outflow = selling pressure)
            if "btc_exchange_inflow" in df.columns and "btc_exchange_outflow" in df.columns:
                df["btc_exchange_net_flow"] = (
                    df["btc_exchange_inflow"] - df["btc_exchange_outflow"]
                )

            df.to_csv(RAW_PATH / "coinmetrics_onchain.csv")
            logger.success(f"CoinMetrics: {len(df)} observations, "
                           f"{len(df.columns)} metrics")
            return df

        except Exception as e:
            logger.warning(f"CoinMetrics failed: {e} — continuing without on-chain data")
            return pd.DataFrame()


# ---------------------------------------------------------------------------
# Fear & Greed Index collector
# ---------------------------------------------------------------------------
class FearGreedCollector:
    """
    Fetches Crypto Fear & Greed Index from alternative.me.
    Free API — no key required.
    """

    API_URL = "https://api.alternative.me/fng/"

    def __init__(self, settings: dict):
        self.start = pd.Timestamp(settings["data"]["start_date"])
        self.end = pd.Timestamp(settings["data"]["end_date"])

    def collect(self) -> pd.DataFrame:
        """Fetch full Fear & Greed history."""
        logger.info("Collecting Crypto Fear & Greed Index ...")

        try:
            # Request max history (2000 days at a time)
            params = {"limit": 0, "format": "json", "date_format": "us"}
            resp = requests.get(self.API_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            records = data.get("data", [])
            if not records:
                logger.warning("Fear & Greed API returned no data")
                return pd.DataFrame()

            df = pd.DataFrame(records)
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
            df = df.set_index("timestamp")
            df.index.name = "date"
            df = df.sort_index()

            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df[["value", "value_classification"]].rename(
                columns={
                    "value": "fear_greed_index",
                    "value_classification": "fear_greed_label",
                }
            )

            # Filter to date range
            df = df[(df.index >= self.start) & (df.index <= self.end)]

            df.to_csv(RAW_PATH / "fear_greed_index.csv")
            logger.success(f"Fear & Greed: {len(df)} observations "
                           f"({df.index.min().date()} → {df.index.max().date()})")
            return df

        except Exception as e:
            logger.warning(f"Fear & Greed API failed: {e} — continuing without it")
            return pd.DataFrame()


# ---------------------------------------------------------------------------
# Google Trends collector
# ---------------------------------------------------------------------------
class GoogleTrendsCollector:
    """
    Fetches Google Trends data for Bitcoin-related keywords.
    Uses pytrends — unofficial Google Trends API.
    """

    KEYWORDS = ["Bitcoin", "Bitcoin price", "buy bitcoin", "crypto crash"]

    def __init__(self, settings: dict):
        self.start = settings["data"]["start_date"]
        self.end = settings["data"]["end_date"]

    def collect(self) -> pd.DataFrame:
        """Fetch weekly Google Trends, resample to daily."""
        logger.info("Collecting Google Trends for Bitcoin keywords ...")

        try:
            from pytrends.request import TrendReq

            pytrends = TrendReq(hl="en-US", tz=0, timeout=(10, 25))
            all_trends = {}

            for keyword in self.KEYWORDS:
                try:
                    pytrends.build_payload(
                        [keyword],
                        cat=0,
                        timeframe=f"{self.start} {self.end}",
                        geo="",
                        gprop="",
                    )
                    df = pytrends.interest_over_time()

                    if df.empty:
                        continue

                    col_name = f"trends_{keyword.lower().replace(' ', '_')}"
                    all_trends[col_name] = df[keyword]
                    logger.info(f"  '{keyword}': {len(df)} data points")
                    time.sleep(2)  # avoid rate limiting

                except Exception as e:
                    logger.warning(f"  Trends '{keyword}' failed: {e}")

            if not all_trends:
                logger.warning("No Google Trends data — continuing without it")
                return pd.DataFrame()

            trends_df = pd.DataFrame(all_trends)
            trends_df.index = pd.to_datetime(trends_df.index)
            trends_df.index.name = "date"

            # Remove isPartial column if present
            if "isPartial" in trends_df.columns:
                trends_df = trends_df.drop(columns=["isPartial"])

            # Resample weekly → daily (forward fill)
            trends_df = trends_df.resample("D").interpolate(method="linear")

            trends_df.to_csv(RAW_PATH / "google_trends.csv")
            logger.success(f"Google Trends: {len(trends_df)} daily observations, "
                           f"{len(trends_df.columns)} keywords")
            return trends_df

        except Exception as e:
            logger.warning(f"Google Trends failed: {e} — continuing without it")
            return pd.DataFrame()


# ---------------------------------------------------------------------------
# Manifest writer
# ---------------------------------------------------------------------------
def write_manifest(results: dict) -> None:
    """Write a JSON manifest of what was collected and when."""
    manifest = {
        "collected_at": datetime.utcnow().isoformat(),
        "sources": {},
    }

    for source, df in results.items():
        if df is not None and not df.empty:
            manifest["sources"][source] = {
                "status": "success",
                "rows": len(df),
                "columns": list(df.columns) if hasattr(df, "columns") else [],
                "date_range": [
                    str(df.index.min().date()),
                    str(df.index.max().date()),
                ],
            }
        else:
            manifest["sources"][source] = {"status": "failed_or_empty"}

    manifest_path = RAW_PATH / "collection_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Manifest saved: {manifest_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    logger.info("=" * 60)
    logger.info("BTC-FX Research — Step 2: Data Collection")
    logger.info("=" * 60)

    settings, assets = load_config()

    results = {}

    # 1. Yahoo Finance (prices)
    yahoo = YahooCollector(settings, assets)
    results["yahoo"] = yahoo.collect()

    # 2. FRED (macro)
    fred = FREDCollector(settings, assets)
    results["fred"] = fred.collect()

    # 3. CoinMetrics (on-chain)
    cm = CoinMetricsCollector(settings)
    results["coinmetrics"] = cm.collect()

    # 4. Fear & Greed Index
    fg = FearGreedCollector(settings)
    results["fear_greed"] = fg.collect()

    # 5. Google Trends
    gt = GoogleTrendsCollector(settings)
    results["google_trends"] = gt.collect()

    # Write manifest
    write_manifest(results)

    # Summary
    logger.info("")
    logger.info("Collection Summary:")
    logger.info("-" * 40)
    for source, df in results.items():
        if df is not None and not df.empty:
            logger.success(f"  {source:20s} {len(df):5d} rows × {len(df.columns):3d} cols")
        else:
            logger.warning(f"  {source:20s} EMPTY / FAILED")

    logger.info("")
    logger.success("Data collection complete. Raw data saved to data/raw/")
    logger.info("Next: run make data (clean step) or python -m src.data.clean")


if __name__ == "__main__":
    main()
