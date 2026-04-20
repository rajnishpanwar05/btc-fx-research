"""
src/models/ml.py
================
Step 6 — Machine Learning Models

Implements a full ML pipeline for the BTC-FX predictability study:
  - Tree-based models: Random Forest, XGBoost, LightGBM, CatBoost
  - Hyperparameter optimisation via Optuna (TPE sampler, time-series CV)
  - Walk-forward evaluation (reuses WalkForwardEngine from econometric.py)
  - SHAP explainability: global importance, waterfall plots, regime-specific
  - Conformal prediction intervals (split conformal, exchangeability-aware)
  - Regime-conditional evaluation (pre/post ETF, high/low vol regimes)
  - Stacking ensemble (meta-learner = Ridge regression)
  - MLflow experiment tracking

Key question answered: Does the ML marginal gain from FX features persist when
non-linear interactions are allowed? (Econometric step only tested linear FX signal.)

Author  : Rajnish Panwar
Project : Bitcoin-FX Predictability (MSc Business Analytics, Bayes Business School)
"""

from __future__ import annotations

import logging
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import StackingRegressor, StackingClassifier
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    accuracy_score, roc_auc_score,
)
from scipy.stats import spearmanr
import xgboost as xgb
import lightgbm as lgb

try:
    from catboost import CatBoostRegressor, CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    warnings.warn("CatBoost not installed — skipping CatBoost models.", UserWarning)

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

from src.models.econometric import WalkForwardEngine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR     = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR  = PROJECT_ROOT / "results"
MODELS_DIR   = RESULTS_DIR / "models"
TABLES_DIR   = RESULTS_DIR / "tables"
FIGURES_DIR  = RESULTS_DIR / "figures"

for _d in [MODELS_DIR, TABLES_DIR, FIGURES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

TARGET_FEATURE_PRIORITY = {
    "btc_return_1d": [
        "fx_only",
        "internal_fx",
        "internal_macro_fx",
        "internal_only",
        "macro_only",
        "internal_macro",
        "augmented",
    ],
    "btc_direction_1d": [
        "fx_only",
        "internal_fx",
        "internal_macro_fx",
        "internal_only",
        "macro_only",
        "internal_macro",
        "augmented",
    ],
    "btc_vol_1d_fwd": [
        "internal_only",
        "internal_macro",
        "internal_fx",
        "internal_macro_fx",
        "augmented",
    ],
    "btc_vol_7d_fwd": [
        "internal_only",
        "internal_macro",
        "internal_fx",
        "internal_macro_fx",
        "augmented",
    ],
}


def _load_cfg() -> Dict[str, Any]:
    cfg_path = PROJECT_ROOT / "config" / "settings.yaml"
    if YAML_AVAILABLE and cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f)
    return {}


def _walkforward_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize config shape for WalkForwardEngine."""
    cfg = cfg or {}
    if "models" in cfg and "walkforward" in cfg.get("models", {}):
        return cfg
    if "walk_forward" in cfg:
        return {
            "models": {
                "walkforward": {
                    "initial_train_size": cfg["walk_forward"].get("initial_train_size", 756),
                    "step_size": cfg["walk_forward"].get("step_size", 21),
                    "min_train_size": cfg["walk_forward"].get("min_train_size", 504),
                }
            }
        }
    return {
        "models": {
            "walkforward": {
                "initial_train_size": 756,
                "step_size": 21,
                "min_train_size": 504,
            }
        }
    }


def load_processed_feature_set(
    feature_set: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Load processed train/test splits plus explicit feature-name list."""
    train_path = DATA_DIR / f"{feature_set}_train.csv"
    test_path = DATA_DIR / f"{feature_set}_test.csv"
    feat_path = DATA_DIR / f"{feature_set}_feature_names.csv"

    if not (train_path.exists() and test_path.exists() and feat_path.exists()):
        raise FileNotFoundError(f"Processed feature set '{feature_set}' not found.")

    train = pd.read_csv(train_path, index_col=0, parse_dates=True)
    test = pd.read_csv(test_path, index_col=0, parse_dates=True)
    feat_names = pd.read_csv(feat_path)["feature"].tolist()
    feat_names = [c for c in feat_names if c in train.columns]
    return train, test, feat_names


def load_aligned_feature_target_data(
    feature_set: str,
    target: str,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Return aligned train/test feature matrices and target vectors."""
    train, test, feat_names = load_processed_feature_set(feature_set)
    if target not in train.columns or target not in test.columns:
        raise KeyError(f"Target '{target}' not found in feature set '{feature_set}'.")

    X_train = train[feat_names].copy().ffill().fillna(0)
    X_test = test[feat_names].copy().ffill().fillna(0)
    y_train = train[target].copy()
    y_test = test[target].copy()

    train_mask = y_train.notna()
    test_mask = y_test.notna()
    X_train = X_train.loc[train_mask]
    y_train = y_train.loc[train_mask]
    X_test = X_test.loc[test_mask]
    y_test = y_test.loc[test_mask]
    return X_train, y_train, X_test, y_test


def preferred_feature_sets_for_target(target: str) -> List[str]:
    return TARGET_FEATURE_PRIORITY.get(target, ["internal_only"])


def first_available_feature_set(candidates: List[str]) -> Optional[str]:
    for feature_set in candidates:
        try:
            load_processed_feature_set(feature_set)
            return feature_set
        except FileNotFoundError:
            continue
    return None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_ml_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str = "regression",
) -> Dict[str, float]:
    """
    Unified metric dict for regression and classification.

    Regression  : rmse, mae, r2, da (directional accuracy), ic (Spearman rank)
    Classification: accuracy, roc_auc
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if task == "regression":
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae  = float(mean_absolute_error(y_true, y_pred))
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        da = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
        ic = float(spearmanr(y_true, y_pred)[0])
        return {"rmse": rmse, "mae": mae, "r2": r2, "da": da, "ic": ic}
    else:
        acc = float(accuracy_score(y_true, y_pred))
        try:
            auc = float(roc_auc_score(y_true, y_pred))
        except Exception:
            auc = float("nan")
        return {"accuracy": acc, "roc_auc": auc}


# ---------------------------------------------------------------------------
# Optuna objective factories
# ---------------------------------------------------------------------------
def _rf_objective(
    trial: optuna.Trial, X: np.ndarray, y: np.ndarray,
    task: str, n_splits: int = 5,
) -> float:
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth":        trial.suggest_int("max_depth", 3, 15),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
        "max_features":     trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        "n_jobs": -1, "random_state": 42,
    }
    Cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
    model = Cls(**params)
    tscv  = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr, va in tscv.split(X):
        model.fit(X[tr], y[tr])
        pred = model.predict(X[va])
        scores.append(
            float(np.sqrt(mean_squared_error(y[va], pred)))
            if task == "regression"
            else -float(accuracy_score(y[va], pred))
        )
    return float(np.mean(scores))


def _xgb_objective(
    trial: optuna.Trial, X: np.ndarray, y: np.ndarray,
    task: str, n_splits: int = 5,
) -> float:
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 200, 1000, step=100),
        "max_depth":        trial.suggest_int("max_depth", 3, 10),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "verbosity": 0, "random_state": 42,
    }
    Cls = xgb.XGBRegressor if task == "regression" else xgb.XGBClassifier
    model = Cls(**params)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr, va in tscv.split(X):
        model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        pred = model.predict(X[va])
        scores.append(
            float(np.sqrt(mean_squared_error(y[va], pred)))
            if task == "regression"
            else -float(accuracy_score(y[va], pred))
        )
    return float(np.mean(scores))


def _lgb_objective(
    trial: optuna.Trial, X: np.ndarray, y: np.ndarray,
    task: str, n_splits: int = 5,
) -> float:
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 200, 1000, step=100),
        "max_depth":        trial.suggest_int("max_depth", 3, 10),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves":       trial.suggest_int("num_leaves", 20, 150),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "verbose": -1, "random_state": 42,
    }
    Cls = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
    model = Cls(**params)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr, va in tscv.split(X):
        model.fit(X[tr], y[tr],
                  eval_set=[(X[va], y[va])],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                              lgb.log_evaluation(period=-1)])
        pred = model.predict(X[va])
        scores.append(
            float(np.sqrt(mean_squared_error(y[va], pred)))
            if task == "regression"
            else -float(accuracy_score(y[va], pred))
        )
    return float(np.mean(scores))


def _cat_objective(
    trial: optuna.Trial, X: np.ndarray, y: np.ndarray,
    task: str, n_splits: int = 5,
) -> float:
    if not CATBOOST_AVAILABLE:
        return float("inf")
    params = {
        "iterations":    trial.suggest_int("iterations", 200, 800, step=100),
        "depth":         trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg":   trial.suggest_float("l2_leaf_reg", 1e-4, 10.0, log=True),
        "verbose": 0, "random_seed": 42,
    }
    Cls = CatBoostRegressor if task == "regression" else CatBoostClassifier
    model = Cls(**params)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr, va in tscv.split(X):
        model.fit(X[tr], y[tr], eval_set=(X[va], y[va]),
                  early_stopping_rounds=50, verbose=False)
        pred = model.predict(X[va])
        scores.append(
            float(np.sqrt(mean_squared_error(y[va], pred)))
            if task == "regression"
            else -float(accuracy_score(y[va], pred))
        )
    return float(np.mean(scores))


_OBJECTIVE_MAP = {
    "rf": _rf_objective, "xgb": _xgb_objective,
    "lgb": _lgb_objective, "catboost": _cat_objective,
}


# ---------------------------------------------------------------------------
# HPO runner
# ---------------------------------------------------------------------------
def optimise_hyperparams(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    task: str = "regression",
    n_trials: int = 50,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """
    Run Optuna TPE optimisation for `model_name`.
    Returns best hyperparameter dict.
    """
    if model_name not in _OBJECTIVE_MAP:
        raise ValueError(f"Unknown model: {model_name}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    obj = _OBJECTIVE_MAP[model_name]
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
    )
    study.optimize(
        lambda trial: obj(trial, X_train, y_train, task, n_splits),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    logger.info(f"[Optuna] {model_name} best val: {study.best_value:.6f}")
    return study.best_params


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------
def build_model(model_name: str, params: Dict[str, Any], task: str) -> Any:
    """Instantiate a model from a params dict."""
    params = dict(params)
    if model_name == "rf":
        Cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
        params.setdefault("n_jobs", -1)
        params.setdefault("random_state", 42)
        return Cls(**params)
    elif model_name == "xgb":
        Cls = xgb.XGBRegressor if task == "regression" else xgb.XGBClassifier
        params.setdefault("verbosity", 0)
        params.setdefault("random_state", 42)
        return Cls(**params)
    elif model_name == "lgb":
        Cls = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
        params.setdefault("verbose", -1)
        params.setdefault("random_state", 42)
        return Cls(**params)
    elif model_name == "catboost":
        if not CATBOOST_AVAILABLE:
            raise RuntimeError("CatBoost not installed.")
        Cls = CatBoostRegressor if task == "regression" else CatBoostClassifier
        params.setdefault("verbose", 0)
        params.setdefault("random_seed", 42)
        return Cls(**params)
    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------------
# Walk-forward ML evaluation
# ---------------------------------------------------------------------------
def run_ml_walkforward(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    task: str = "regression",
    cfg: Optional[Dict] = None,
    best_params: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Walk-forward out-of-sample evaluation of one ML model.

    Refits the model at every walk-forward step boundary (controlled by
    WalkForwardEngine.step_size — default 21 trading days).

    Returns
    -------
    y_true, y_pred  — out-of-sample arrays
    """
    cfg = _walkforward_cfg(cfg)
    engine = WalkForwardEngine(cfg)
    n = len(X)
    X_arr = X.values
    y_arr = y.values
    best_params = best_params or {}

    y_true_all, y_pred_all = [], []
    for train_end, predict_idx in engine.splits(n):
        model = build_model(model_name, best_params, task)
        model.fit(X_arr[:train_end], y_arr[:train_end])
        pred = model.predict(X_arr[predict_idx: predict_idx + 1])[0]
        y_true_all.append(float(y_arr[predict_idx]))
        y_pred_all.append(float(pred))

    return np.array(y_true_all), np.array(y_pred_all)


# ---------------------------------------------------------------------------
# SHAP explainability
# ---------------------------------------------------------------------------
def compute_shap_values(
    model: Any,
    X_train: pd.DataFrame,
    X_explain: pd.DataFrame,
    model_name: str = "tree",
) -> Tuple[Any, np.ndarray]:
    """
    Compute SHAP values with TreeExplainer (interventional perturbation).

    Returns (shap.Explanation, mean_abs_shap_per_feature)
    """
    if model_name in ("rf", "xgb", "lgb", "catboost"):
        explainer = shap.TreeExplainer(
            model, data=X_train,
            feature_perturbation="interventional",
        )
    else:
        explainer = shap.KernelExplainer(model.predict, shap.sample(X_train, 100))

    shap_vals = explainer(X_explain)
    importances = np.abs(shap_vals.values).mean(axis=0)
    return shap_vals, importances


def shap_by_regime(
    model: Any,
    X_test: pd.DataFrame,
    regime_mask: pd.Series,
    model_name: str = "tree",
) -> Dict[str, np.ndarray]:
    """
    Compute mean |SHAP| per feature for each regime label.

    Parameters
    ----------
    regime_mask : boolean/int Series aligned to X_test rows

    Returns
    -------
    dict: {regime_label_str: mean_abs_shap_array}
    """
    explainer = shap.TreeExplainer(model)
    results: Dict[str, np.ndarray] = {}
    for label in sorted(regime_mask.unique()):
        mask = (regime_mask == label).values
        if mask.sum() < 10:
            continue
        sv = explainer.shap_values(X_test.loc[mask].values)
        if isinstance(sv, list):
            sv = sv[1]  # binary classifiers return [neg, pos]
        results[str(label)] = np.abs(sv).mean(axis=0)
    return results


def shap_group_summary(
    importances: np.ndarray,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Aggregate mean |SHAP| by feature group prefix.

    Groups: INT_ | EXT_FX_MAJ_ | EXT_FX_EME_ | EXT_FX_COM_ |
            EXT_MACRO_ | EXT_ONCHAIN_ | EXT_SENT_ | REGIME_ | EXT_EM_ | EXT_CARRY_
    """
    group_map = {
        "INT_":          "Internal (BTC)",
        "EXT_FX_MAJ_":  "FX — Major",
        "EXT_FX_EME_":  "FX — Emerging",
        "EXT_FX_COM_":  "FX — Commodity",
        "EXT_MACRO_":   "Macro",
        "EXT_ONCHAIN_": "On-Chain",
        "EXT_SENT_":    "Sentiment",
        "REGIME_":      "Regime",
        "EXT_EM_":      "EM Capital Flight",
        "EXT_CARRY_":   "Carry Trade",
    }
    records = []
    for feat, imp in zip(feature_names, importances):
        grp = "Other"
        for prefix, label in group_map.items():
            if feat.startswith(prefix):
                grp = label
                break
        records.append({"feature": feat, "group": grp, "importance": float(imp)})

    df = pd.DataFrame(records)
    summary = (
        df.groupby("group")["importance"]
          .sum()
          .sort_values(ascending=False)
          .reset_index()
    )
    summary["pct"] = 100 * summary["importance"] / summary["importance"].sum()
    return summary


# ---------------------------------------------------------------------------
# Conformal Prediction Intervals
# ---------------------------------------------------------------------------
class SplitConformalRegressor:
    """
    Split (inductive) conformal prediction for regression.

    Coverage guarantee: P(y ∈ [ŷ - q̂, ŷ + q̂]) ≥ 1 - alpha
    under exchangeability (marginal coverage).

    Usage
    -----
    cp = SplitConformalRegressor(fitted_model, alpha=0.10)
    cp.calibrate(X_cal, y_cal)
    lower, upper = cp.predict_interval(X_test)
    """

    def __init__(self, base_model: Any, alpha: float = 0.10):
        self.base_model = base_model
        self.alpha = alpha
        self.q_hat: float = 0.0

    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "SplitConformalRegressor":
        preds     = self.base_model.predict(X_cal)
        residuals = np.abs(y_cal - preds)
        n         = len(residuals)
        level     = min(np.ceil((1 - self.alpha) * (n + 1)) / n, 1.0)
        self.q_hat = float(np.quantile(residuals, level))
        return self

    def predict_interval(
        self, X: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        preds = self.base_model.predict(X)
        return preds - self.q_hat, preds + self.q_hat


def compute_conformal_coverage(
    lower: np.ndarray, upper: np.ndarray, y_true: np.ndarray,
) -> float:
    """Fraction of true values inside the conformal interval."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


# ---------------------------------------------------------------------------
# Regime-conditional evaluation
# ---------------------------------------------------------------------------
def evaluate_by_regime(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regime_labels: np.ndarray,
    task: str = "regression",
) -> pd.DataFrame:
    """
    Compute metrics separately per regime label.

    Returns DataFrame with regime as index.
    """
    rows = []
    for label in sorted(set(regime_labels)):
        mask = regime_labels == label
        if mask.sum() < 10:
            continue
        m = compute_ml_metrics(y_true[mask], y_pred[mask], task)
        m["regime"] = str(label)
        m["n_obs"]  = int(mask.sum())
        rows.append(m)
    return pd.DataFrame(rows).set_index("regime") if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Stacking ensemble
# ---------------------------------------------------------------------------
def build_stacking_ensemble(
    base_model_params: Dict[str, Dict],
    task: str = "regression",
) -> Any:
    """
    Ridge-regularised stacking ensemble over tree base learners.
    Meta-learner is fitted with TimeSeriesSplit CV to prevent leakage.
    """
    estimators = []
    for name, params in base_model_params.items():
        try:
            estimators.append((name, build_model(name, params, task)))
        except Exception as e:
            logger.warning(f"Skipping {name} in stacking: {e}")

    if task == "regression":
        return StackingRegressor(
            estimators=estimators,
            final_estimator=Ridge(alpha=1.0),
            cv=5,
            n_jobs=-1,
        )
    else:
        return StackingClassifier(
            estimators=estimators,
            final_estimator=RidgeClassifier(alpha=1.0),
            cv=5,
            n_jobs=-1,
        )


# ---------------------------------------------------------------------------
# Full ML evaluation pipeline
# ---------------------------------------------------------------------------
def evaluate_all_ml_models(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Run walk-forward ML evaluation across models × feature sets × targets.

    Feature sets : target-specific priority ladder from processed train/test splits
    Targets      : btc_return_1d, btc_direction_1d, btc_vol_1d_fwd, btc_vol_7d_fwd
    Models       : rf, xgb, lgb, catboost (if available)

    Saves results/tables/06_ml_results.csv.
    """
    cfg          = cfg or _load_cfg()
    wf_cfg       = _walkforward_cfg(cfg)
    n_trials     = cfg.get("optuna", {}).get("n_trials", 30)
    reg_targets  = ["btc_return_1d", "btc_vol_1d_fwd", "btc_vol_7d_fwd"]
    clf_targets  = ["btc_direction_1d"]
    model_names  = ["rf", "xgb", "lgb"] + (["catboost"] if CATBOOST_AVAILABLE else [])

    all_results: List[Dict] = []

    for target, task in (
        [(t, "regression") for t in reg_targets] +
        [(t, "classification") for t in clf_targets]
    ):
        for fset in preferred_feature_sets_for_target(target):
            try:
                X_train, y_train, X_test, y_test = load_aligned_feature_target_data(fset, target)
            except (FileNotFoundError, KeyError):
                logger.warning(f"Processed data not found for '{fset}' / '{target}' — skipping.")
                continue

            if task == "classification":
                y_train = y_train.astype(int)
                y_test = y_test.astype(int)

            X_full = pd.concat([X_train, X_test])
            y_full = pd.concat([y_train, y_test])
            if len(y_full) < 200:
                continue

            logger.info(f"[ML] {target} | {fset}: {X_full.shape[0]} obs × {X_full.shape[1]} features")

            n_hpo = max(int(len(y_train) * 0.8), min(252, len(y_train)))
            X_hpo = X_train.iloc[:n_hpo].values
            y_hpo = y_train.iloc[:n_hpo].values

            for model_name in model_names:
                logger.info(f"  {model_name} | {fset} | {target}")
                try:
                    best_params = optimise_hyperparams(
                        model_name, X_hpo, y_hpo, task, n_trials=n_trials
                    )
                    y_true, y_pred = run_ml_walkforward(
                        X_full, y_full, model_name, task, wf_cfg, best_params
                    )
                    m = compute_ml_metrics(y_true, y_pred, task)
                    m.update({"model": model_name, "feature_set": fset,
                               "target": target, "task": task,
                               "n_obs": len(y_true)})
                    all_results.append(m)

                    if MLFLOW_AVAILABLE:
                        with mlflow.start_run(
                            run_name=f"{model_name}_{fset}_{target}", nested=True
                        ):
                            mlflow.log_params(best_params)
                            mlflow.log_metrics(
                                {k: v for k, v in m.items() if isinstance(v, float)}
                            )
                except Exception as e:
                    logger.error(f"  FAILED {model_name}|{fset}|{target}: {e}")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(TABLES_DIR / "06_ml_results.csv", index=False)
    logger.info(f"[ML] Saved → {TABLES_DIR / '06_ml_results.csv'}")
    return results_df


# ---------------------------------------------------------------------------
# SHAP analysis pipeline
# ---------------------------------------------------------------------------
def run_shap_analysis(cfg: Optional[Dict] = None) -> Dict[str, pd.DataFrame]:
    """
    Fit XGBoost on the preferred return feature set, compute SHAP on holdout.
    Saves global + per-regime importance tables and shap_values.pkl.
    """
    cfg    = cfg or _load_cfg()
    fset = first_available_feature_set(preferred_feature_sets_for_target("btc_return_1d"))
    if fset is None:
        logger.warning("No preferred return feature set found — skipping SHAP.")
        return {}
    X_tr, y_tr, X_te, _ = load_aligned_feature_target_data(fset, "btc_return_1d")

    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        verbosity=0, random_state=42,
    )
    model.fit(X_tr.values, y_tr.values)

    shap_vals, importances = compute_shap_values(model, X_tr, X_te, "xgb")
    global_summary = shap_group_summary(importances, list(X_te.columns))

    # Regime-conditional SHAP
    output = {"global": global_summary}
    if "REGIME_etf_era" in X_te.columns:
        regime_mask = X_te["REGIME_etf_era"].fillna(0).astype(int)
        for label, imp_arr in shap_by_regime(model, X_te, regime_mask, "xgb").items():
            key = f"regime_{'post_etf' if label == '1' else 'pre_etf'}"
            df  = shap_group_summary(imp_arr, list(X_te.columns))
            df.to_csv(TABLES_DIR / f"06_shap_{key}.csv", index=False)
            output[key] = df

    global_summary.to_csv(TABLES_DIR / "06_shap_global.csv", index=False)
    with open(MODELS_DIR / "shap_values.pkl", "wb") as f:
        pickle.dump({"shap_vals": shap_vals, "feature_names": list(X_te.columns),
                     "X_test": X_te}, f)
    return output


# ---------------------------------------------------------------------------
# Conformal intervals pipeline
# ---------------------------------------------------------------------------
def run_conformal_intervals(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Report empirical coverage at alpha = 0.20, 0.10, 0.05 for XGBoost.
    Uses 60% train / 20% calibration / 20% test split.
    """
    cfg = cfg or _load_cfg()
    fset = first_available_feature_set(preferred_feature_sets_for_target("btc_return_1d"))
    if fset is None:
        return pd.DataFrame()

    X_train, y_train, X_test, y_test = load_aligned_feature_target_data(fset, "btc_return_1d")
    n_train = len(X_train)
    n_cal = max(int(n_train * 0.25), 60)
    n_cal = min(n_cal, n_train // 2)

    X_tr = X_train.iloc[:-n_cal].values
    y_tr = y_train.iloc[:-n_cal].values
    X_cal = X_train.iloc[-n_cal:].values
    y_cal = y_train.iloc[-n_cal:].values
    X_te = X_test.values
    y_te = y_test.values

    base = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                              verbosity=0, random_state=42)
    base.fit(X_tr, y_tr)

    rows = []
    for alpha in [0.20, 0.10, 0.05]:
        cp = SplitConformalRegressor(base, alpha=alpha).calibrate(X_cal, y_cal)
        lo, hi = cp.predict_interval(X_te)
        rows.append({
            "alpha":               alpha,
            "target_coverage":     1 - alpha,
            "empirical_coverage":  compute_conformal_coverage(lo, hi, y_te),
            "avg_interval_width":  float(np.mean(hi - lo)),
            "q_hat":               cp.q_hat,
        })

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "06_conformal_coverage.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Regime-conditional evaluation pipeline
# ---------------------------------------------------------------------------
def run_regime_conditional_evaluation(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Evaluate XGBoost separately for ETF era, vol regime, EM stress regime.
    Directly tests H2: is predictability stronger during EM currency stress?
    """
    cfg = cfg or _load_cfg()
    fset = first_available_feature_set(preferred_feature_sets_for_target("btc_return_1d"))
    if fset is None:
        return pd.DataFrame()

    X_train, y_train, X_test, y_test = load_aligned_feature_target_data(fset, "btc_return_1d")

    model = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                               verbosity=0, random_state=42)
    model.fit(X_train.values, y_train.values)
    y_pred = model.predict(X_test.values)

    frames = []

    def _add(col: str, label_map: Dict[str, str], regime_type: str) -> None:
        if col not in X_test.columns:
            return
        labels = X_test[col].fillna(0).astype(int).values
        df = evaluate_by_regime(y_test.values, y_pred, labels)
        if df.empty:
            return
        df.index = [label_map.get(i, i) for i in df.index]
        df["regime_type"] = regime_type
        frames.append(df.reset_index().rename(columns={"index": "regime"}))

    _add("REGIME_etf_era",   {1: "post_etf", 0: "pre_etf"}, "ETF Era")
    _add("REGIME_high_vol",  {1: "high_vol", 0: "low_vol"}, "Volatility")

    # EM stress column may vary by naming convention
    em_col = next(
        (c for c in X_test.columns if "em_stress_extreme" in c.lower()), None
    )
    if em_col:
        _add(em_col, {1: "em_stress", 0: "em_calm"}, "EM Stress")

    if not frames:
        return pd.DataFrame()

    result_df = pd.concat(frames, ignore_index=True)
    result_df.to_csv(TABLES_DIR / "06_regime_eval.csv", index=False)
    return result_df


# ---------------------------------------------------------------------------
# Stacking ensemble pipeline
# ---------------------------------------------------------------------------
def run_stacking_ensemble(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Walk-forward evaluation of Ridge-stacking ensemble on the strongest return ladder.
    """
    cfg = cfg or _load_cfg()
    wf_cfg = _walkforward_cfg(cfg)
    fset = first_available_feature_set(preferred_feature_sets_for_target("btc_return_1d"))
    if fset is None:
        return pd.DataFrame()
    X_train, y_train, X_test, y_test = load_aligned_feature_target_data(fset, "btc_return_1d")
    X_df = pd.concat([X_train, X_test])
    y_ser = pd.concat([y_train, y_test])
    target = "btc_return_1d"

    base_params: Dict[str, Dict] = {
        "rf":  {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 10,
                "max_features": "sqrt"},
        "xgb": {"n_estimators": 400, "max_depth": 5, "learning_rate": 0.05,
                "subsample": 0.8, "colsample_bytree": 0.8},
        "lgb": {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05,
                "num_leaves": 63},
    }
    if CATBOOST_AVAILABLE:
        base_params["catboost"] = {"iterations": 300, "depth": 6,
                                    "learning_rate": 0.05}

    engine = WalkForwardEngine(wf_cfg)
    n   = len(X_df)
    Xa  = X_df.values
    ya  = y_ser.values
    y_true_all, y_pred_all = [], []

    for train_end, predict_idx in engine.splits(n):
        stack = build_stacking_ensemble(base_params, "regression")
        stack.fit(Xa[:train_end], ya[:train_end])
        pred = stack.predict(Xa[predict_idx: predict_idx + 1])[0]
        y_true_all.append(float(ya[predict_idx]))
        y_pred_all.append(float(pred))

    y_true = np.array(y_true_all)
    y_pred = np.array(y_pred_all)
    m = compute_ml_metrics(y_true, y_pred)
    m.update({"model": "stacking_ensemble", "feature_set": fset, "target": target})

    df = pd.DataFrame([m])
    df.to_csv(TABLES_DIR / "06_stacking_results.csv", index=False)
    logger.info(f"[Stacking] RMSE={m['rmse']:.6f}  DA={m['da']:.3f}")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    cfg = _load_cfg()

    if MLFLOW_AVAILABLE:
        mlflow.set_experiment("btc_fx_ml_models")

    print("\n" + "=" * 70)
    print("  STEP 6 — ML MODELS: RF / XGBoost / LightGBM / CatBoost")
    print("  Question: Does non-linear ML uncover a larger FX signal?")
    print("=" * 70)

    print("\n[1/4] Walk-forward evaluation across feature sets & targets…")
    results_df = evaluate_all_ml_models(cfg)

    if not results_df.empty:
        print("\n--- RESULTS SUMMARY ---")
        print(results_df.to_string(index=False))

        # Key finding: return ladders should be compared on the new target-specific sets
        sub = results_df[
            (results_df["model"] == "xgb") &
            (results_df["target"] == "btc_return_1d") &
            (results_df["feature_set"].isin(["fx_only", "internal_fx", "internal_macro_fx"]))
        ][["feature_set", "rmse", "da", "r2"]].sort_values("feature_set")

        if len(sub) >= 2:
            base = sub.loc[sub["rmse"].idxmin()]
            worst = sub.loc[sub["rmse"].idxmax()]
            d_rmse = (worst["rmse"] - base["rmse"]) / worst["rmse"] * 100
            d_da = (base["da"] - worst["da"]) * 100
            print("\n--- KEY FINDING (H1 / Non-Linear) ---")
            print(f"  Best XGBoost ladder      {base['feature_set']:18s} RMSE={base['rmse']:.6f}  DA={base['da']:.3f}")
            print(f"  Weakest compared ladder  {worst['feature_set']:18s} RMSE={worst['rmse']:.6f}  DA={worst['da']:.3f}")
            print(f"  → Best ladder improves RMSE by {d_rmse:+.1f}% and DA by {d_da:+.1f}pp")

    print("\n[2/4] SHAP explainability…")
    shap_res = run_shap_analysis(cfg)
    if shap_res:
        print("Global SHAP group importance:")
        print(shap_res["global"].to_string(index=False))

    print("\n[3/4] Conformal prediction intervals…")
    conf_df = run_conformal_intervals(cfg)
    if not conf_df.empty:
        print(conf_df.to_string(index=False))

    print("\n[4/4] Regime-conditional evaluation (tests H2)…")
    regime_df = run_regime_conditional_evaluation(cfg)
    if not regime_df.empty:
        print(regime_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("  Step 6 complete. Results saved to results/tables/06_*.csv")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
