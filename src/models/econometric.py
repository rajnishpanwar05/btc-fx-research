"""
econometric.py — Econometric Model Suite
==========================================
Implements all econometric/statistical models with walk-forward validation.

Models:
  Baselines:
    - Naive (persistence): predict yesterday's value
    - Historical Mean:     predict rolling historical mean
    - Random Walk:         predict zero return

  Classical Econometric:
    - ARIMA / AutoARIMA   : autoregressive integrated moving average
    - GARCH(1,1)          : volatility clustering model (Wang et al. 2023 baseline)
    - ARIMAX              : ARIMA with FX exogenous regressors (tests BoE question)

  Multivariate:
    - VAR                 : Vector Autoregression (FX system)
    - Ridge Regression    : L2-regularised, handles multicollinear FX features
    - Lasso Regression    : L1-regularised, automatic feature selection
    - ElasticNet          : L1+L2 combined

All models use expanding window walk-forward validation:
  - Train on [start → t], predict t+1
  - Retrain every `step_size` days (monthly = 21 days)
  - Never peek at future data

Results saved to results/tables/ and results/models/.
MLflow tracks all experiments.

Run:
    python -m src.models.econometric
    make models-econometric
"""

import warnings
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
import joblib
from loguru import logger
from tqdm import tqdm

# Stats / econometric
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.api import VAR
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from arch import arch_model
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

ROOT        = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "settings.yaml"
PROCESSED   = ROOT / "data" / "processed"
RESULTS_T   = ROOT / "results" / "tables"
RESULTS_M   = ROOT / "results" / "models"
RESULTS_T.mkdir(parents=True, exist_ok=True)
RESULTS_M.mkdir(parents=True, exist_ok=True)

FEATURE_SET_CONFIGS = [
    ("internal_only", "Internal only"),
    ("macro_only", "Macro only"),
    ("fx_only", "FX only"),
    ("macro_fx", "Macro + FX"),
    ("internal_macro", "Internal + Macro"),
    ("internal_fx", "Internal + FX"),
    ("internal_macro_fx", "Internal + Macro + FX"),
    ("augmented", "Augmented"),
]

TARGET_CONFIGS = [
    ("btc_return_1d", "return", "Return (1d)"),
    ("btc_vol_1d_fwd", "volatility", "Volatility (1d)"),
    ("btc_vol_7d_fwd", "volatility", "Volatility (7d)"),
    ("btc_vol_30d_fwd", "volatility", "Volatility (30d)"),
]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def load_feature_bundle(fs_name: str) -> Optional[tuple[pd.DataFrame, pd.DataFrame, list[str]]]:
    """Load train/test splits and feature names for a processed feature set."""
    train_path = PROCESSED / f"{fs_name}_train.csv"
    test_path = PROCESSED / f"{fs_name}_test.csv"
    feat_path = PROCESSED / f"{fs_name}_feature_names.csv"

    if not (train_path.exists() and test_path.exists() and feat_path.exists()):
        return None

    train = pd.read_csv(train_path, index_col=0, parse_dates=True)
    test = pd.read_csv(test_path, index_col=0, parse_dates=True)
    feat_names = pd.read_csv(feat_path)["feature"].tolist()
    feat_names = [f for f in feat_names if f in train.columns]
    return train, test, feat_names


def evaluate_on_holdout(
    y_true: pd.Series,
    y_pred: pd.Series,
    eval_index: pd.Index,
    target_type: str,
) -> dict:
    """Compute metrics only on the explicit holdout window."""
    y_eval = y_true.reindex(eval_index)
    pred_eval = y_pred.reindex(eval_index)
    return compute_metrics(y_eval.values, pred_eval.values, target_type)


def save_prediction_artifact(
    model_name: str,
    feature_set: str,
    target_col: str,
    y_true: pd.Series,
    y_pred: pd.Series,
    eval_index: pd.Index,
) -> None:
    """Persist holdout predictions for downstream statistical evaluation."""
    slug = f"econ_{model_name}_{feature_set}_{target_col}".lower()
    slug = slug.replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "")
    out_path = RESULTS_M / f"predictions_{slug}.npz"

    y_eval = y_true.reindex(eval_index)
    pred_eval = y_pred.reindex(eval_index)
    mask = np.isfinite(y_eval.values) & np.isfinite(pred_eval.values)
    if mask.sum() < 5:
        return

    np.savez(
        out_path,
        y_true=y_eval.values[mask],
        y_pred=pred_eval.values[mask],
        dates=y_eval.index.astype(str).values[mask],
        model_name=model_name,
        feature_set=feature_set,
        target=target_col,
    )


def select_compact_exog_columns(feat_names: list[str], limit: int = 12) -> list[str]:
    """
    Choose a compact lagged exogenous design for ARIMAX/VAR-style models.
    Prefer lagged macro/FX/internal level signals and regime dummies.
    """
    priorities = [
        ("EXT_MACRO_", "_lag1"),
        ("EXT_FX_", "_lag1"),
        ("INT_", "_lag1"),
        ("REGIME_", None),
        ("EXT_SENT_", "_lag1"),
        ("EXT_ONCHAIN_", "_lag1"),
        ("EXT_EM_", None),
    ]
    selected: list[str] = []

    for prefix, suffix in priorities:
        matches = [
            c for c in feat_names
            if c.startswith(prefix) and (suffix is None or c.endswith(suffix))
        ]
        for col in matches:
            if col not in selected:
                selected.append(col)
            if len(selected) >= limit:
                return selected

    return selected[:limit]


# ---------------------------------------------------------------------------
# Evaluation metrics (consistent across all models)
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    target_type: str = "return") -> dict:
    """
    Compute evaluation metrics.
    For returns: RMSE, MAE, Directional Accuracy, IC
    For volatility: RMSE, MAE, MAPE (Wang et al. 2023 metrics)
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    # Remove NaN pairs
    mask   = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) < 5:
        return {}

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)

    # MAPE — avoid divide by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        mape_vals = np.abs((y_true - y_pred) / y_true)
        mape = np.nanmean(mape_vals[np.isfinite(mape_vals)]) * 100

    # NMSE (Normalised MSE — per Wang et al.)
    nmse = mean_squared_error(y_true, y_pred) / np.var(y_true)

    # Directional accuracy (DA) — critical for BoE financial stability use
    if target_type == "return":
        actual_dir = np.sign(y_true)
        pred_dir   = np.sign(y_pred)
    else:  # volatility: direction = up/down from previous
        actual_dir = np.sign(np.diff(y_true, prepend=y_true[0]))
        pred_dir   = np.sign(np.diff(y_pred, prepend=y_pred[0]))

    da = np.mean(actual_dir == pred_dir) * 100

    # Information Coefficient (IC) — Spearman rank correlation
    from scipy.stats import spearmanr
    ic, _ = spearmanr(y_true, y_pred)

    return {
        "rmse": round(rmse, 6),
        "mae":  round(mae,  6),
        "mape": round(mape, 4),
        "nmse": round(nmse, 6),
        "da":   round(da,   4),
        "ic":   round(ic,   4),
        "n":    int(len(y_true)),
    }


# ---------------------------------------------------------------------------
# Walk-forward engine
# ---------------------------------------------------------------------------
class WalkForwardEngine:
    """
    Expanding window walk-forward validator.
    Retrains every `step_size` days. Never uses future data.
    """

    def __init__(self, cfg: dict):
        self.initial_size = cfg["models"]["walkforward"]["initial_train_size"]
        self.step_size    = cfg["models"]["walkforward"]["step_size"]
        self.min_size     = cfg["models"]["walkforward"]["min_train_size"]

    def splits(self, n: int):
        """Yield (train_end_idx, predict_idx) pairs."""
        train_end = self.initial_size
        while train_end < n:
            for i in range(self.step_size):
                pred_idx = train_end + i
                if pred_idx >= n:
                    return
                yield train_end - 1, pred_idx
            train_end += self.step_size


# ---------------------------------------------------------------------------
# 1. Baselines
# ---------------------------------------------------------------------------
class NaiveModel:
    """Persistence model: predict = last observed value."""
    name = "naive"

    def predict_walkforward(self, y: pd.Series) -> pd.Series:
        return y.shift(1)


class HistoricalMeanModel:
    """Rolling historical mean predictor."""
    name = "historical_mean"

    def predict_walkforward(self, y: pd.Series, window: int = 252) -> pd.Series:
        return y.shift(1).rolling(window, min_periods=30).mean()


class RandomWalkModel:
    """Zero-return random walk baseline."""
    name = "random_walk"

    def predict_walkforward(self, y: pd.Series) -> pd.Series:
        return pd.Series(0.0, index=y.index)


# ---------------------------------------------------------------------------
# 2. ARIMA
# ---------------------------------------------------------------------------
def run_arima_walkforward(y: pd.Series, cfg: dict,
                           order: tuple = (5, 0, 0)) -> pd.Series:
    """
    Walk-forward ARIMA forecasting.
    AR(5) by default — matches Wang et al. (2023) baseline setup.
    """
    wf    = WalkForwardEngine(cfg)
    y_arr = y.values
    preds = np.full(len(y_arr), np.nan)
    n     = len(y_arr)

    prev_train_end = -1
    model_fit = None

    for train_end_idx, pred_idx in tqdm(wf.splits(n), desc="ARIMA", leave=False):
        train = y_arr[:train_end_idx + 1]
        if len(train) < 30:
            continue

        # Only refit at step boundaries
        if train_end_idx != prev_train_end:
            try:
                model = ARIMA(train, order=order)
                model_fit = model.fit()
                prev_train_end = train_end_idx
            except Exception:
                continue

        if model_fit is not None:
            try:
                fc = model_fit.forecast(steps=(pred_idx - train_end_idx))
                preds[pred_idx] = fc[-1]
            except Exception:
                preds[pred_idx] = train[-1]  # fallback to naive

    return pd.Series(preds, index=y.index)


# ---------------------------------------------------------------------------
# 3. GARCH(1,1) — volatility model (Wang et al. primary baseline)
# ---------------------------------------------------------------------------
def run_garch_walkforward(returns: pd.Series, cfg: dict,
                           target: str = "vol") -> pd.Series:
    """
    GARCH(1,1) walk-forward volatility forecasting.
    This is the traditional benchmark per Wang et al. (2023).
    All ML/DL models are compared against this.
    """
    wf    = WalkForwardEngine(cfg)
    y_arr = returns.values * 100  # scale for ARCH package
    n     = len(y_arr)
    preds = np.full(n, np.nan)

    prev_train_end = -1

    for train_end_idx, pred_idx in tqdm(wf.splits(n), desc="GARCH", leave=False):
        train = y_arr[:train_end_idx + 1]
        if len(train) < 100:
            continue

        if train_end_idx != prev_train_end:
            try:
                garch = arch_model(train, vol="Garch", p=1, q=1,
                                   dist="normal", rescale=False)
                res = garch.fit(disp="off", show_warning=False)
                prev_train_end = train_end_idx
            except Exception:
                continue

        try:
            horizon = pred_idx - train_end_idx
            fc = res.forecast(horizon=horizon, reindex=False)
            # Conditional variance → annualised vol
            cond_var  = fc.variance.values[-1, -1]
            pred_vol  = np.sqrt(max(cond_var, 0)) / 100 * np.sqrt(365)
            preds[pred_idx] = pred_vol
        except Exception:
            continue

    return pd.Series(preds, index=returns.index)


# ---------------------------------------------------------------------------
# 4. ARIMAX — ARIMA with FX exogenous regressors
# ---------------------------------------------------------------------------
def run_arimax_walkforward(y: pd.Series, X: pd.DataFrame,
                            cfg: dict, order: tuple = (5, 0, 0)) -> pd.Series:
    """
    ARIMAX: ARIMA with exogenous FX variables.
    This directly tests whether FX Granger-causes Bitcoin beyond AR terms.
    If ARIMAX beats ARIMA → FX adds predictive value.
    """
    wf     = WalkForwardEngine(cfg)
    y_arr  = y.values
    X_arr  = X.values
    n      = len(y_arr)
    preds  = np.full(n, np.nan)

    prev_train_end = -1
    model_fit = None

    for train_end_idx, pred_idx in tqdm(wf.splits(n), desc="ARIMAX", leave=False):
        train_y = y_arr[:train_end_idx + 1]
        train_X = X_arr[:train_end_idx + 1]

        if len(train_y) < 50:
            continue

        if train_end_idx != prev_train_end:
            try:
                model = ARIMA(train_y, exog=train_X, order=order)
                model_fit = model.fit()
                prev_train_end = train_end_idx
            except Exception:
                continue

        if model_fit is not None:
            try:
                steps   = pred_idx - train_end_idx
                exog_fc = X_arr[train_end_idx + 1: pred_idx + 1]
                if len(exog_fc) == 0:
                    continue
                fc = model_fit.forecast(steps=steps, exog=exog_fc)
                preds[pred_idx] = fc[-1]
            except Exception:
                preds[pred_idx] = train_y[-1]

    return pd.Series(preds, index=y.index)


# ---------------------------------------------------------------------------
# 5. VAR — Vector Autoregression
# ---------------------------------------------------------------------------
def run_var_walkforward(data: pd.DataFrame, target_col: str,
                         cfg: dict, max_lags: int = 5) -> pd.Series:
    """
    VAR walk-forward forecasting.
    System includes Bitcoin + top FX pairs.
    Tests whether the FX system as a whole predicts Bitcoin.
    """
    wf    = WalkForwardEngine(cfg)
    n     = len(data)
    preds = np.full(n, np.nan)
    cols  = data.columns.tolist()
    tgt_i = cols.index(target_col)

    prev_train_end = -1
    var_res = None

    for train_end_idx, pred_idx in tqdm(wf.splits(n), desc="VAR", leave=False):
        train = data.iloc[:train_end_idx + 1].dropna()

        if len(train) < 100:
            continue

        if train_end_idx != prev_train_end:
            try:
                model = VAR(train)
                # Select lag by AIC (capped at max_lags)
                ic_res  = model.select_order(maxlags=min(max_lags, len(train)//10))
                opt_lag = ic_res.aic if ic_res.aic >= 1 else 1
                opt_lag = min(opt_lag, max_lags)
                var_res = model.fit(opt_lag)
                prev_train_end = train_end_idx
            except Exception:
                continue

        if var_res is not None:
            try:
                horizon = pred_idx - train_end_idx
                lag_data = train.values[-var_res.k_ar:]
                fc = var_res.forecast(lag_data, steps=horizon)
                preds[pred_idx] = fc[-1, tgt_i]
            except Exception:
                continue

    return pd.Series(preds, index=data.index)


# ---------------------------------------------------------------------------
# 6. Regularised linear regression (Ridge, Lasso, ElasticNet)
# ---------------------------------------------------------------------------
def run_linear_walkforward(X: pd.DataFrame, y: pd.Series,
                            model_class, model_params: dict,
                            cfg: dict, model_name: str = "ridge") -> pd.Series:
    """
    Walk-forward regularised regression.
    Ridge handles multicollinear FX features.
    Lasso performs automatic FX feature selection.
    ElasticNet combines both penalties.
    """
    wf    = WalkForwardEngine(cfg)
    n     = len(y)
    preds = np.full(n, np.nan)
    X_arr = X.values
    y_arr = y.values

    prev_train_end = -1
    fitted_model = None
    scaler = RobustScaler()

    for train_end_idx, pred_idx in tqdm(wf.splits(n), desc=model_name.upper(), leave=False):
        train_X = X_arr[:train_end_idx + 1]
        train_y = y_arr[:train_end_idx + 1]

        # Mask out NaN rows
        mask    = ~(np.isnan(train_X).any(axis=1) | np.isnan(train_y))
        train_X_clean = train_X[mask]
        train_y_clean = train_y[mask]

        if len(train_y_clean) < 50:
            continue

        if train_end_idx != prev_train_end:
            try:
                train_X_scaled = scaler.fit_transform(train_X_clean)
                fitted_model   = model_class(**model_params)
                fitted_model.fit(train_X_scaled, train_y_clean)
                prev_train_end = train_end_idx
            except Exception:
                continue

        if fitted_model is not None:
            try:
                x_pred  = X_arr[pred_idx].reshape(1, -1)
                if np.isnan(x_pred).any():
                    continue
                x_scaled = scaler.transform(x_pred)
                preds[pred_idx] = fitted_model.predict(x_scaled)[0]
            except Exception:
                continue

    return pd.Series(preds, index=y.index)


# ---------------------------------------------------------------------------
# 7. Main evaluation runner
# ---------------------------------------------------------------------------
def evaluate_all_models(cfg: dict) -> pd.DataFrame:
    """
    Run all econometric models across all feature sets and targets.
    Returns a comprehensive results DataFrame.
    """
    logger.info("Loading feature sets ...")

    all_results = []

    for fs_name, fs_label in FEATURE_SET_CONFIGS:
        bundle = load_feature_bundle(fs_name)
        if bundle is None:
            logger.warning(f"Feature set {fs_name} not found — skipping")
            continue

        train, test, feat_names = bundle

        # Combine for walk-forward (train then test, sequential)
        full_data = pd.concat([train, test]).sort_index()
        full_data = full_data[~full_data.index.duplicated(keep="first")]
        eval_index = test.index

        for target_col, target_type, target_label in TARGET_CONFIGS:
            if target_col not in full_data.columns:
                continue

            y = full_data[target_col]
            X = full_data[feat_names].copy()

            logger.info(f"  {fs_label} | {target_label}")

            # ── 1. Naive baseline ──────────────────────────────────────────
            naive_pred = y.shift(1)
            m = evaluate_on_holdout(y, naive_pred, eval_index, target_type)
            if m:
                save_prediction_artifact("Naive", fs_name, target_col, y, naive_pred, eval_index)
                all_results.append({
                    "model": "Naive", "feature_set": fs_label,
                    "target": target_label, **m
                })

            # ── 2. Historical Mean ─────────────────────────────────────────
            hm_pred = y.shift(1).rolling(252, min_periods=30).mean()
            m = evaluate_on_holdout(y, hm_pred, eval_index, target_type)
            if m:
                save_prediction_artifact("Historical Mean", fs_name, target_col, y, hm_pred, eval_index)
                all_results.append({
                    "model": "Historical Mean", "feature_set": fs_label,
                    "target": target_label, **m
                })

            # ── 3. Random Walk (zero) ──────────────────────────────────────
            if target_type == "return":
                rw_pred = pd.Series(0.0, index=y.index)
                m = evaluate_on_holdout(y, rw_pred, eval_index, target_type)
                if m:
                    save_prediction_artifact("Random Walk", fs_name, target_col, y, rw_pred, eval_index)
                    all_results.append({
                        "model": "Random Walk", "feature_set": fs_label,
                        "target": target_label, **m
                    })

            # ── 4. ARIMA ───────────────────────────────────────────────────
            try:
                arima_pred = run_arima_walkforward(y, cfg)
                m = evaluate_on_holdout(y, arima_pred, eval_index, target_type)
                if m:
                    save_prediction_artifact("ARIMA(5,0,0)", fs_name, target_col, y, arima_pred, eval_index)
                    all_results.append({
                        "model": "ARIMA(5,0,0)", "feature_set": fs_label,
                        "target": target_label, **m
                    })
            except Exception as e:
                logger.warning(f"ARIMA failed: {e}")

            # ── 5. GARCH (volatility targets only) ─────────────────────────
            if target_type == "volatility" and "Bitcoin" in full_data.columns:
                btc_ret = full_data.get("btc_return_1d", y.shift(1))
                try:
                    garch_pred = run_garch_walkforward(btc_ret.fillna(0), cfg)
                    m = evaluate_on_holdout(y, garch_pred, eval_index, target_type)
                    if m:
                        save_prediction_artifact("GARCH(1,1)", fs_name, target_col, y, garch_pred, eval_index)
                        all_results.append({
                            "model": "GARCH(1,1)", "feature_set": fs_label,
                            "target": target_label, **m
                        })
                except Exception as e:
                    logger.warning(f"GARCH failed: {e}")

            # ── 6. Ridge ───────────────────────────────────────────────────
            X_clean = X.copy().ffill().fillna(0)
            try:
                ridge_pred = run_linear_walkforward(
                    X_clean, y,
                    Ridge, {"alpha": 1.0, "max_iter": 1000},
                    cfg, "ridge"
                )
                m = evaluate_on_holdout(y, ridge_pred, eval_index, target_type)
                if m:
                    save_prediction_artifact("Ridge", fs_name, target_col, y, ridge_pred, eval_index)
                    all_results.append({
                        "model": "Ridge", "feature_set": fs_label,
                        "target": target_label, **m
                    })
            except Exception as e:
                logger.warning(f"Ridge failed: {e}")

            # ── 7. Lasso ───────────────────────────────────────────────────
            try:
                lasso_pred = run_linear_walkforward(
                    X_clean, y,
                    Lasso, {"alpha": 0.001, "max_iter": 5000},
                    cfg, "lasso"
                )
                m = evaluate_on_holdout(y, lasso_pred, eval_index, target_type)
                if m:
                    save_prediction_artifact("Lasso", fs_name, target_col, y, lasso_pred, eval_index)
                    all_results.append({
                        "model": "Lasso", "feature_set": fs_label,
                        "target": target_label, **m
                    })
            except Exception as e:
                logger.warning(f"Lasso failed: {e}")

            # ── 8. ElasticNet ──────────────────────────────────────────────
            try:
                enet_pred = run_linear_walkforward(
                    X_clean, y,
                    ElasticNet, {"alpha": 0.001, "l1_ratio": 0.5, "max_iter": 5000},
                    cfg, "elasticnet"
                )
                m = evaluate_on_holdout(y, enet_pred, eval_index, target_type)
                if m:
                    save_prediction_artifact("ElasticNet", fs_name, target_col, y, enet_pred, eval_index)
                    all_results.append({
                        "model": "ElasticNet", "feature_set": fs_label,
                        "target": target_label, **m
                    })
            except Exception as e:
                logger.warning(f"ElasticNet failed: {e}")

            # ── 9. ARIMAX (compact exogenous benchmark) ───────────────────
            compact_cols = select_compact_exog_columns(feat_names)
            if len(compact_cols) >= 2:
                X_exog = X_clean[compact_cols].fillna(0)
                try:
                    arimax_pred = run_arimax_walkforward(y, X_exog, cfg)
                    m = evaluate_on_holdout(y, arimax_pred, eval_index, target_type)
                    if m:
                        save_prediction_artifact("ARIMAX", fs_name, target_col, y, arimax_pred, eval_index)
                        all_results.append({
                            "model": "ARIMAX", "feature_set": fs_label,
                            "target": target_label, **m
                        })
                except Exception as e:
                    logger.warning(f"ARIMAX failed: {e}")

            # ── 10. VAR (small multivariate system, return target only) ───
            if target_col == "btc_return_1d":
                compact_cols = [c for c in select_compact_exog_columns(feat_names, limit=6) if c in X_clean.columns]
                if len(compact_cols) >= 2:
                    var_data = pd.concat(
                        [y.rename(target_col), X_clean[compact_cols]],
                        axis=1
                    ).ffill().dropna()
                    try:
                        var_pred = run_var_walkforward(var_data, target_col, cfg)
                        var_pred = var_pred.reindex(y.index)
                        m = evaluate_on_holdout(y, var_pred, eval_index, target_type)
                        if m:
                            save_prediction_artifact("VAR", fs_name, target_col, y, var_pred, eval_index)
                            all_results.append({
                                "model": "VAR", "feature_set": fs_label,
                                "target": target_label, **m
                            })
                    except Exception as e:
                        logger.warning(f"VAR failed: {e}")

    results_df = pd.DataFrame(all_results)
    return results_df


# ---------------------------------------------------------------------------
# Lasso coefficient analysis (feature selection story)
# ---------------------------------------------------------------------------
def run_lasso_feature_selection(cfg: dict) -> dict:
    """
    Fit a single Lasso on the full training set of 'full' feature set.
    Shows which FX features survive L1 regularisation.
    Key analysis for BoE report: which FX pairs matter most?
    """
    logger.info("Running Lasso feature selection on richest available feature set ...")

    results = {}
    selected_fs = None
    for candidate in ["augmented", "internal_macro_fx", "internal_fx"]:
        bundle = load_feature_bundle(candidate)
        if bundle is not None:
            train, _, feat_names = bundle
            selected_fs = candidate
            break

    if selected_fs is None:
        logger.warning("No feature set available for Lasso feature selection")
        return results
    logger.info(f"Using {selected_fs} for Lasso feature selection")

    for target_col, target_label in [
        ("btc_return_1d",  "return"),
        ("btc_vol_1d_fwd", "volatility"),
    ]:
        if target_col not in train.columns:
            continue

        X_train = train[feat_names].fillna(0)
        y_train = train[target_col].fillna(0)

        mask    = ~(X_train.isna().any(axis=1) | y_train.isna())
        X_train = X_train[mask]
        y_train = y_train[mask]

        # Fit Lasso with cross-validated alpha
        from sklearn.linear_model import LassoCV
        lasso = LassoCV(cv=5, max_iter=10000, n_alphas=50)
        lasso.fit(X_train, y_train)

        # Extract non-zero coefficients
        coef_df = pd.DataFrame({
            "feature":     feat_names,
            "coefficient": lasso.coef_,
        })
        coef_df = coef_df[coef_df["coefficient"] != 0].copy()
        coef_df["abs_coef"] = coef_df["coefficient"].abs()
        coef_df = coef_df.sort_values("abs_coef", ascending=False)

        # Tag by feature group
        coef_df["group"] = coef_df["feature"].apply(
            lambda x: "Internal" if x.startswith("INT_")
            else "FX" if "FX" in x
            else "Macro" if "MACRO" in x
            else "On-Chain" if "ONCHAIN" in x
            else "Sentiment" if "SENT" in x
            else "EM Index" if "EM_stress" in x
            else "Regime"
        )

        results[target_label] = {
            "feature_set": selected_fs,
            "alpha": lasso.alpha_,
            "n_selected": len(coef_df),
            "n_total":    len(feat_names),
            "coef_df":    coef_df,
        }

        # Group summary
        group_summary = coef_df.groupby("group")["abs_coef"].sum().sort_values(ascending=False)

        logger.info(f"  Lasso [{target_label}]: α={lasso.alpha_:.6f}, "
                    f"{len(coef_df)}/{len(feat_names)} features selected")
        logger.info(f"  Group importance: {group_summary.to_dict()}")

        coef_df.to_csv(RESULTS_T / f"05_lasso_coefficients_{target_label}.csv", index=False)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    logger.info("=" * 60)
    logger.info("BTC-FX Research — Step 5: Econometric Models")
    logger.info("=" * 60)

    cfg = load_config()

    # Run all models
    logger.info("Running walk-forward evaluation for all econometric models ...")
    results_df = evaluate_all_models(cfg)

    if results_df.empty:
        logger.error("No results generated — check feature sets exist in data/processed/")
        return

    # Save full results
    results_df.to_csv(RESULTS_T / "05_econometric_results.csv", index=False)

    # Pivot for paper-ready table (RMSE by model × feature set)
    for target in results_df["target"].unique():
        sub = results_df[results_df["target"] == target]
        pivot = sub.pivot_table(
            index="model",
            columns="feature_set",
            values=["rmse", "da", "mape"],
            aggfunc="first"
        )
        pivot.to_csv(RESULTS_T / f"05_econometric_pivot_{target.replace(' ', '_')}.csv")

    # Lasso feature selection
    lasso_results = run_lasso_feature_selection(cfg)

    # Summary print
    logger.info("")
    logger.info("=" * 60)
    logger.info("ECONOMETRIC RESULTS SUMMARY")
    logger.info("=" * 60)

    for target in results_df["target"].unique():
        sub = results_df[results_df["target"] == target].copy()
        best_rmse = sub.loc[sub["rmse"].idxmin()]
        best_da   = sub.loc[sub["da"].idxmax()]
        logger.info(f"\n  TARGET: {target}")
        logger.info(f"  Best RMSE: {best_rmse['model']:20s} "
                    f"({best_rmse['feature_set']}) → {best_rmse['rmse']:.6f}")
        logger.info(f"  Best DA:   {best_da['model']:20s} "
                    f"({best_da['feature_set']}) → {best_da['da']:.2f}%")

    # Key finding: does each information block add value?
    logger.info("")
    logger.info("KEY FINDING — Incremental value by information block")
    logger.info("-" * 52)

    comparisons = [
        ("Internal only", "Internal + Macro", "Macro uplift"),
        ("Internal only", "Internal + FX", "FX uplift"),
        ("Internal + Macro + FX", "Augmented", "Auxiliary uplift"),
    ]

    for target in ["Return (1d)", "Volatility (1d)"]:
        sub = results_df[results_df["target"] == target]
        logger.info(f"  {target}:")
        for base_label, aug_label, desc in comparisons:
            base = sub[sub["feature_set"] == base_label]
            aug = sub[sub["feature_set"] == aug_label]
            if base.empty or aug.empty:
                continue
            best_base = base["rmse"].min()
            best_aug = aug["rmse"].min()
            improvement = (best_base - best_aug) / best_base * 100
            logger.info(
                f"    {desc}: {base_label}={best_base:.6f} | "
                f"{aug_label}={best_aug:.6f} | change={improvement:+.2f}%"
            )

    logger.info("")
    logger.success("Econometric models complete.")
    logger.info("Results saved to results/tables/05_econometric_*.csv")
    logger.info("Next: python -m src.models.ml or make models-ml")


if __name__ == "__main__":
    main()
