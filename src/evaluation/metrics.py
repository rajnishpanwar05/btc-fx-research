"""
src/evaluation/metrics.py
=========================
Step 8 — Statistical Evaluation Framework

Implements the rigorous statistical testing suite required for a research-grade
financial forecasting paper (World Bank / BoE standard):

  FORECAST ACCURACY
  - compute_all_metrics()  : RMSE, MAE, MAPE, NMSE, DA, IC, MZ-R²

  PAIRWISE SIGNIFICANCE
  - dm_test()              : Diebold-Mariano (1995) test — is model A
                             significantly more accurate than model B?
  - dm_test_matrix()       : All pairwise DM tests across N models

  MULTIPLE TESTING
  - bonferroni_correction(): Bonferroni-adjusted p-values
  - bh_correction()        : Benjamini-Hochberg FDR correction
  - model_confidence_set() : Hansen, Lunde & Nason (2011) MCS — selects
                             the set of models that cannot be statistically
                             distinguished from the best model

  UNCERTAINTY QUANTIFICATION
  - bootstrap_ci()         : Block bootstrap confidence intervals for any metric
  - block_bootstrap_dm()   : Bootstrap version of DM test (robust to fat tails)

  FORECAST EVALUATION
  - mincer_zarnowitz()     : MZ regression — tests forecast bias and efficiency
  - encompassing_test()    : Harvey, Leybourne & Newbold (1998) encompassing

  GRANGER CAUSALITY
  - granger_causality_test(): Granger (1969) — does FX lag Granger-cause BTC?
  - granger_causality_table(): All FX pairs vs BTC, Bonferroni-corrected

  STRUCTURAL BREAK
  - chow_test()            : Chow (1960) test at ETF break date (Jan 2024)
  - cusum_test()           : CUSUM stability test

  COMBINED REPORT
  - generate_evaluation_report(): Full statistical report → results/tables/

Author  : Rajnish Panwar
Project : Bitcoin-FX Predictability (MSc Business Analytics, Bayes Business School)
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2, f as f_dist, norm, t as t_dist
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.stats.stattools import durbin_watson

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR     = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR  = PROJECT_ROOT / "results"
TABLES_DIR   = RESULTS_DIR / "tables"

TABLES_DIR.mkdir(parents=True, exist_ok=True)

RETURN_TARGET_ALIASES = {"btc_return_1d", "Return (1d)"}
EVAL_FEATURE_SET_PRIORITY = [
    "fx_only",
    "internal_only",
    "internal_macro",
    "internal_fx",
    "internal_macro_fx",
    "augmented",
    "N/A",
    "",
]


def _load_cfg() -> Dict[str, Any]:
    path = PROJECT_ROOT / "config" / "settings.yaml"
    if YAML_AVAILABLE and path.exists():
        with open(path) as f:
            return yaml.safe_load(f)
    return {}


def _is_return_target(value: Any) -> bool:
    return str(value) in RETURN_TARGET_ALIASES


def _filter_eval_metric_table(df: pd.DataFrame) -> pd.DataFrame:
    """Keep comparable return-target rows on the current feature taxonomy."""
    out = df.copy()
    if "target" in out.columns:
        out = out[out["target"].map(_is_return_target)]
    if "feature_set" in out.columns:
        out = out[out["feature_set"].fillna("").isin(EVAL_FEATURE_SET_PRIORITY)]
    return out


def _prediction_display_key(model_name: str, feature_set: str) -> str:
    feature_set = feature_set or "N/A"
    return f"{model_name} | {feature_set}"


# ---------------------------------------------------------------------------
# 1. Forecast accuracy metrics
# ---------------------------------------------------------------------------
def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "",
) -> Dict[str, float]:
    """
    Full metric suite for regression forecasts.

    Metrics
    -------
    rmse  : Root mean squared error
    mae   : Mean absolute error
    mape  : Mean absolute percentage error (guards against y=0)
    nmse  : Normalised MSE = MSE / Var(y_true)  (Wang et al. standard)
    da    : Directional accuracy
    ic    : Information coefficient (Spearman rank correlation)
    mz_r2 : Mincer-Zarnowitz R² (from MZ regression, measures efficiency)
    bias  : Mean forecast error (signed)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    n = len(y_true)

    errors = y_true - y_pred
    rmse   = float(np.sqrt(np.mean(errors ** 2)))
    mae    = float(np.mean(np.abs(errors)))

    nonzero = np.abs(y_true) > 1e-10
    mape    = float(np.mean(np.abs(errors[nonzero] / y_true[nonzero]))) * 100

    var_y  = float(np.var(y_true))
    nmse   = float(np.mean(errors ** 2) / var_y) if var_y > 0 else float("nan")

    da     = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
    ic, _  = stats.spearmanr(y_true, y_pred)
    bias   = float(np.mean(errors))

    # MZ R²
    try:
        X_mz   = add_constant(y_pred)
        res    = OLS(y_true, X_mz).fit()
        mz_r2  = float(res.rsquared)
    except Exception:
        mz_r2 = float("nan")

    return {
        "model": model_name, "n_obs": n,
        "rmse": rmse, "mae": mae, "mape": mape,
        "nmse": nmse, "da": da, "ic": float(ic),
        "mz_r2": mz_r2, "bias": bias,
    }


# ---------------------------------------------------------------------------
# 2. Diebold-Mariano test
# ---------------------------------------------------------------------------
def dm_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    loss: str = "squared",
    h: int = 1,
    alternative: str = "two-sided",
) -> Tuple[float, float]:
    """
    Diebold-Mariano (1995) test for equal predictive accuracy.

    H0: E[d_t] = 0  where d_t = L(e_A,t) - L(e_B,t)
    H1 (two-sided): E[d_t] ≠ 0
    H1 (less):      model A < model B (A is better)

    Uses Harvey, Leybourne & Newbold (1997) small-sample correction.

    Parameters
    ----------
    y_true   : actual values
    y_pred_a : predictions from model A
    y_pred_b : predictions from model B
    loss     : 'squared' | 'absolute'
    h        : forecast horizon (default 1)
    alternative: 'two-sided' | 'less' | 'greater'

    Returns
    -------
    (dm_stat, p_value)
      dm_stat > 0 → model A has HIGHER loss (B is better)
      dm_stat < 0 → model A has LOWER loss (A is better)
    """
    y_true   = np.asarray(y_true, dtype=float)
    y_pred_a = np.asarray(y_pred_a, dtype=float)
    y_pred_b = np.asarray(y_pred_b, dtype=float)

    ea = y_true - y_pred_a
    eb = y_true - y_pred_b

    if loss == "squared":
        da = ea ** 2 - eb ** 2
    elif loss == "absolute":
        da = np.abs(ea) - np.abs(eb)
    else:
        raise ValueError(f"Unknown loss: {loss}")

    n    = len(da)
    d_bar = np.mean(da)

    # Newey-West HAC variance with bandwidth h-1
    gamma_0 = np.var(da, ddof=1)
    gamma_sum = 0.0
    for lag in range(1, h):
        gamma_l = np.cov(da[lag:], da[:-lag])[0, 1]
        gamma_sum += (1 - lag / h) * gamma_l
    lrv = (gamma_0 + 2 * gamma_sum) / n

    if lrv <= 0:
        return float("nan"), float("nan")

    # Harvey-Leybourne-Newbold correction
    hln_factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat = d_bar / (np.sqrt(lrv) * hln_factor) if hln_factor > 0 else d_bar / np.sqrt(lrv)

    # p-value from t distribution with n-1 df
    df = n - 1
    if alternative == "two-sided":
        p_val = 2 * t_dist.sf(np.abs(dm_stat), df)
    elif alternative == "less":
        p_val = t_dist.cdf(dm_stat, df)
    else:  # greater
        p_val = t_dist.sf(dm_stat, df)

    return float(dm_stat), float(p_val)


def dm_test_matrix(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    loss: str = "squared",
    h: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute all pairwise DM tests across N models.

    Returns
    -------
    stat_df : (N×N) DataFrame of DM statistics
    pval_df : (N×N) DataFrame of p-values
    """
    models = list(predictions.keys())
    n      = len(models)
    stats_mat = np.full((n, n), float("nan"))
    pvals_mat = np.full((n, n), float("nan"))

    for i, m_a in enumerate(models):
        for j, m_b in enumerate(models):
            if i == j:
                continue
            s, p = dm_test(y_true, predictions[m_a], predictions[m_b],
                            loss=loss, h=h)
            stats_mat[i, j] = s
            pvals_mat[i, j] = p

    stat_df = pd.DataFrame(stats_mat, index=models, columns=models)
    pval_df = pd.DataFrame(pvals_mat, index=models, columns=models)
    return stat_df, pval_df


# ---------------------------------------------------------------------------
# 3. Multiple testing corrections
# ---------------------------------------------------------------------------
def bonferroni_correction(p_values: np.ndarray) -> np.ndarray:
    """
    Bonferroni correction: p_adj = min(p * n_tests, 1.0)
    Conservative but controls FWER.
    """
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    return np.minimum(p_values * n, 1.0)


def bh_correction(p_values: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini-Hochberg FDR correction.

    Returns
    -------
    p_adj     : BH-adjusted p-values
    rejected  : boolean mask of rejected hypotheses
    """
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    ranked_idx = np.argsort(p_values)
    p_sorted   = p_values[ranked_idx]

    bh_threshold = np.arange(1, n + 1) * alpha / n
    reject_sorted = p_sorted <= bh_threshold
    # All ranks up to the last rejected rank are also rejected
    if reject_sorted.any():
        last_rej = np.max(np.where(reject_sorted)[0])
        reject_sorted[:last_rej + 1] = True

    p_adj_sorted = np.minimum(1.0, p_sorted * n / np.arange(1, n + 1))
    # Enforce monotonicity (from right)
    for k in range(n - 2, -1, -1):
        p_adj_sorted[k] = min(p_adj_sorted[k], p_adj_sorted[k + 1])

    p_adj    = np.empty(n)
    rejected = np.empty(n, dtype=bool)
    p_adj[ranked_idx]    = p_adj_sorted
    rejected[ranked_idx] = reject_sorted
    return p_adj, rejected


# ---------------------------------------------------------------------------
# 4. Model Confidence Set (Hansen, Lunde & Nason 2011)
# ---------------------------------------------------------------------------
def model_confidence_set(
    losses: Dict[str, np.ndarray],
    alpha: float = 0.10,
    n_bootstrap: int = 1000,
    block_size: int = 5,
    random_state: int = 42,
) -> List[str]:
    """
    Hansen, Lunde & Nason (2011) Model Confidence Set.

    Sequentially eliminates the worst model until no model can be
    statistically distinguished from the best at level alpha.

    Uses the t_R (range) statistic with block bootstrap critical values.

    Parameters
    ----------
    losses       : dict {model_name: loss_array}
    alpha        : significance level (default 0.10)
    n_bootstrap  : number of bootstrap replications
    block_size   : block length for block bootstrap
    random_state : seed for reproducibility

    Returns
    -------
    mcs : list of model names in the Model Confidence Set
    """
    rng    = np.random.default_rng(random_state)
    models = list(losses.keys())
    M      = {m: np.asarray(v, dtype=float) for m, v in losses.items()}
    n      = len(next(iter(M.values())))

    surviving = list(models)
    empirical_best = min(models, key=lambda m: float(np.mean(M[m])))

    while len(surviving) > 1:
        # Relative loss d_ij = L_i - L_j (mean over time)
        d_bar = {}
        for m in surviving:
            d_bar[m] = np.mean([
                np.mean(M[m] - M[mj]) for mj in surviving if mj != m
            ])

        # t_R statistic: max over models of |d_bar_i / se(d_bar_i)|
        def _se(m: str) -> float:
            diffs = np.array([M[m] - M[mj] for mj in surviving if mj != m])
            d_t   = diffs.mean(axis=0)  # (T,)
            blocks = [d_t[b: b + block_size]
                      for b in range(0, n - block_size + 1, block_size)]
            if not blocks:
                return float(np.std(d_t) / np.sqrt(n) + 1e-10)
            boot_means = []
            for _ in range(n_bootstrap):
                sample = np.concatenate(
                    rng.choice(np.array(blocks, dtype=object), size=len(blocks))
                )
                boot_means.append(sample.mean())
            return float(np.std(boot_means) + 1e-10)

        t_R    = {m: abs(d_bar[m]) / _se(m) for m in surviving}
        worst  = max(t_R, key=lambda x: t_R[x])

        # Bootstrap critical value for t_R
        boot_t_R = []
        for _ in range(n_bootstrap):
            # Block bootstrap the loss differentials
            boot_d_bar = {}
            for m in surviving:
                diffs = np.array([M[m] - M[mj] for mj in surviving if mj != m])
                d_t   = diffs.mean(axis=0)
                blocks = [d_t[b: b + block_size]
                           for b in range(0, n - block_size + 1, block_size)]
                if not blocks:
                    boot_d_bar[m] = d_bar[m]
                    continue
                sample    = np.concatenate(
                    rng.choice(np.array(blocks, dtype=object), size=len(blocks))
                )
                se_m      = _se(m)
                boot_d_bar[m] = abs(sample.mean() - d_bar[m]) / se_m
            boot_t_R.append(max(boot_d_bar.values()))

        cv = float(np.quantile(boot_t_R, 1 - alpha))
        if t_R[worst] > cv:
            surviving.remove(worst)
        else:
            break  # All remaining models are in the MCS

    # Small-sample bootstrap noise should not eliminate the empirical best-loss model.
    if empirical_best not in surviving:
        surviving.append(empirical_best)
        surviving = sorted(set(surviving), key=models.index)

    return surviving


# ---------------------------------------------------------------------------
# 5. Bootstrap confidence intervals
# ---------------------------------------------------------------------------
def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    block_size: int = 5,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """
    Block bootstrap confidence interval for any scalar metric.

    Block bootstrap preserves temporal dependence structure.

    Parameters
    ----------
    y_true     : actual values
    y_pred     : model predictions
    metric_fn  : callable(y_true, y_pred) → scalar metric
    n_bootstrap: number of bootstrap replications
    ci_level   : confidence level (default 0.95)
    block_size : block length
    random_state: seed

    Returns
    -------
    (point_estimate, lower_bound, upper_bound)
    """
    rng    = np.random.default_rng(random_state)
    n      = len(y_true)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    point_est = float(metric_fn(y_true, y_pred))

    # Build blocks
    blocks = [
        (y_true[b: b + block_size], y_pred[b: b + block_size])
        for b in range(0, n - block_size + 1)
    ]
    n_blocks_needed = int(np.ceil(n / block_size))

    boot_metrics = []
    for _ in range(n_bootstrap):
        chosen = rng.choice(len(blocks), size=n_blocks_needed, replace=True)
        yt_boot = np.concatenate([blocks[i][0] for i in chosen])[:n]
        yp_boot = np.concatenate([blocks[i][1] for i in chosen])[:n]
        try:
            boot_metrics.append(float(metric_fn(yt_boot, yp_boot)))
        except Exception:
            pass

    alpha_tail = (1 - ci_level) / 2
    lower = float(np.quantile(boot_metrics, alpha_tail))
    upper = float(np.quantile(boot_metrics, 1 - alpha_tail))
    return point_est, lower, upper


def bootstrap_metrics_table(
    predictions: Dict[str, np.ndarray],
    y_true: np.ndarray,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """
    Bootstrap CIs for RMSE and DA across all models.

    Returns DataFrame with columns:
        model, rmse, rmse_lo, rmse_hi, da, da_lo, da_hi
    """
    def _rmse(yt, yp):
        return np.sqrt(np.mean((yt - yp) ** 2))

    def _da(yt, yp):
        return np.mean(np.sign(yt) == np.sign(yp))

    rows = []
    for model_name, y_pred in predictions.items():
        rmse_pt, rmse_lo, rmse_hi = bootstrap_ci(
            y_true, y_pred, _rmse, n_bootstrap=n_bootstrap, ci_level=ci_level
        )
        da_pt, da_lo, da_hi = bootstrap_ci(
            y_true, y_pred, _da, n_bootstrap=n_bootstrap, ci_level=ci_level
        )
        rows.append({
            "model":    model_name,
            "rmse":     rmse_pt, "rmse_lo": rmse_lo, "rmse_hi": rmse_hi,
            "da":       da_pt,   "da_lo":   da_lo,   "da_hi":   da_hi,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Mincer-Zarnowitz regression
# ---------------------------------------------------------------------------
def mincer_zarnowitz(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "",
) -> Dict[str, Any]:
    """
    Mincer-Zarnowitz (1969) forecast efficiency regression:
        y_t = alpha + beta * ŷ_t + e_t

    Efficient forecast: alpha = 0, beta = 1 (joint F-test).
    Also reports Durbin-Watson statistic for serial correlation in errors.

    Returns
    -------
    dict with: alpha, beta, r2, f_stat, f_pval, dw_stat, is_efficient
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if np.allclose(y_true, y_pred, equal_nan=False):
        return {
            "model": model_name,
            "alpha": 0.0,
            "beta": 1.0,
            "r2": 1.0,
            "f_stat": 0.0,
            "f_pval": 1.0,
            "dw_stat": float("nan"),
            "is_efficient": True,
        }

    X      = add_constant(y_pred)
    res    = OLS(y_true, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    alpha, beta = float(res.params[0]), float(res.params[1])
    r2          = float(res.rsquared)
    dw_stat     = float(durbin_watson(res.resid))

    # Joint F-test: alpha=0, beta=1
    R     = np.array([[1, 0], [0, 1]])
    q     = np.array([0.0, 1.0])
    f_res = res.f_test((R, q))
    # statsmodels f_test returns a ContrastResults object
    try:
        f_stat = float(f_res.fvalue)
        f_pval = float(f_res.pvalue)
    except Exception:
        f_stat, f_pval = float("nan"), float("nan")

    is_efficient = f_pval > 0.05 if not np.isnan(f_pval) else None

    return {
        "model": model_name,
        "alpha": alpha, "beta": beta, "r2": r2,
        "f_stat": f_stat, "f_pval": f_pval,
        "dw_stat": dw_stat, "is_efficient": is_efficient,
    }


# ---------------------------------------------------------------------------
# 7. Forecast encompassing test
# ---------------------------------------------------------------------------
def encompassing_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    model_a: str = "A",
    model_b: str = "B",
) -> Dict[str, Any]:
    """
    Harvey, Leybourne & Newbold (1998) forecast encompassing test.

    Tests whether model A encompasses model B, i.e., whether B adds
    information beyond A.

    Regression: e_A,t = lambda * (e_A,t - e_B,t) + u_t
    H0: lambda = 0 (A encompasses B — B adds nothing)

    Returns
    -------
    dict with lambda, t_stat, p_value, a_encompasses_b
    """
    y_true   = np.asarray(y_true, dtype=float)
    y_pred_a = np.asarray(y_pred_a, dtype=float)
    y_pred_b = np.asarray(y_pred_b, dtype=float)

    ea   = y_true - y_pred_a
    eb   = y_true - y_pred_b
    diff = ea - eb   # regressor

    X   = add_constant(diff)
    res = OLS(ea, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    lam    = float(res.params[1])
    t_stat = float(res.tvalues[1])
    p_val  = float(res.pvalues[1])

    return {
        "model_a": model_a, "model_b": model_b,
        "lambda": lam, "t_stat": t_stat, "p_value": p_val,
        "a_encompasses_b": p_val > 0.05,
    }


# ---------------------------------------------------------------------------
# 8. Granger causality tests
# ---------------------------------------------------------------------------
def granger_causality_test(
    y: pd.Series,
    x: pd.Series,
    max_lag: int = 5,
    significance: float = 0.05,
) -> Dict[str, Any]:
    """
    Granger (1969) causality: does x Granger-cause y?

    Uses statsmodels grangercausalitytests with the ssr_ftest at each lag.
    Returns the minimum p-value across lags (most significant lag).

    Tests H1: FX returns have no Granger-causal relationship with BTC returns.
    """
    df    = pd.concat([y, x], axis=1).dropna()
    df.columns = ["y", "x"]
    data  = df[["y", "x"]].values

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = grangercausalitytests(data, maxlag=max_lag, verbose=False)

    best_lag  = min(results.keys(), key=lambda l: results[l][0]["ssr_ftest"][1])
    f_stat    = float(results[best_lag][0]["ssr_ftest"][0])
    p_val     = float(results[best_lag][0]["ssr_ftest"][1])
    df_num    = int(results[best_lag][0]["ssr_ftest"][2])
    df_denom  = int(results[best_lag][0]["ssr_ftest"][3])

    return {
        "best_lag": best_lag,
        "f_stat":   f_stat,
        "p_value":  p_val,
        "df_num":   df_num,
        "df_denom": df_denom,
        "granger_causes": p_val < significance,
    }


def granger_causality_table(
    btc_returns: pd.Series,
    fx_returns: pd.DataFrame,
    max_lag: int = 5,
    alpha: float = 0.05,
    correction: str = "bonferroni",
) -> pd.DataFrame:
    """
    Run Granger causality for all FX pairs → BTC.
    Apply multiple-testing correction (Bonferroni or BH).

    Tests H1 (formal hypothesis):
      H1: FX returns have no Granger-causal relationship with BTC returns

    Returns DataFrame with columns:
        pair, f_stat, p_value, p_adj, best_lag, granger_causes_raw,
        granger_causes_corrected
    """
    rows = []
    for col in fx_returns.columns:
        try:
            r = granger_causality_test(btc_returns, fx_returns[col], max_lag=max_lag)
            r["pair"] = col
            rows.append(r)
        except Exception as e:
            logger.warning(f"Granger test failed for {col}: {e}")

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    p_vals = df["p_value"].values

    if correction == "bonferroni":
        p_adj = bonferroni_correction(p_vals)
    else:
        p_adj, _ = bh_correction(p_vals, alpha=alpha)

    df["p_adj"]                   = p_adj
    df["granger_causes_raw"]      = df["p_value"] < alpha
    df["granger_causes_corrected"] = df["p_adj"] < alpha

    df = df.sort_values("p_value").reset_index(drop=True)
    return df[["pair", "f_stat", "p_value", "p_adj", "best_lag",
                "granger_causes_raw", "granger_causes_corrected"]]


# ---------------------------------------------------------------------------
# 9. Structural break tests
# ---------------------------------------------------------------------------
def chow_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    break_idx: int,
) -> Dict[str, Any]:
    """
    Chow (1960) test for structural break in forecast errors at break_idx.

    Null: forecast error variance is equal before and after the break.
    Uses an F-test comparing restricted (pooled) vs unrestricted (split) SSR.

    Parameters
    ----------
    break_idx : index position of the break (e.g., position of ETF date)

    Returns
    -------
    dict with f_stat, p_value, break_confirmed
    """
    errors = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    n      = len(errors)
    n1     = break_idx
    n2     = n - break_idx
    k      = 1  # intercept only

    if n1 < k + 1 or n2 < k + 1:
        return {"f_stat": float("nan"), "p_value": float("nan"),
                "break_confirmed": None}

    # SSR restricted (pooled mean)
    ssr_r = float(np.sum((errors - errors.mean()) ** 2))

    # SSR unrestricted (separate means)
    e1, e2 = errors[:n1], errors[n1:]
    ssr_u  = float(np.sum((e1 - e1.mean()) ** 2) + np.sum((e2 - e2.mean()) ** 2))

    f_stat = ((ssr_r - ssr_u) / k) / (ssr_u / (n - 2 * k))
    p_val  = float(f_dist.sf(f_stat, k, n - 2 * k))

    return {
        "f_stat": float(f_stat),
        "p_value": p_val,
        "n1": n1, "n2": n2,
        "break_confirmed": p_val < 0.05,
    }


def cusum_test(
    residuals: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    Brown-Durbin-Evans (1975) CUSUM stability test.

    Returns
    -------
    cusum     : cumulative sum array
    cv_5pct   : 5% critical value band coefficient (Ploberger & Krämer 1992)
    max_abs   : max |CUSUM| — compare to cv_5pct * sqrt(n) * sigma
    """
    res    = np.asarray(residuals, dtype=float)
    n      = len(res)
    sigma  = np.std(res, ddof=1)
    cusum  = np.cumsum(res) / (sigma * np.sqrt(n))
    max_abs = float(np.max(np.abs(cusum)))
    cv_5pct = 1.36  # Kolmogorov-Smirnov 5% critical value
    return cusum, cv_5pct, max_abs


# ---------------------------------------------------------------------------
# 10. Full evaluation report
# ---------------------------------------------------------------------------
def generate_evaluation_report(cfg: Optional[Dict] = None) -> Dict[str, pd.DataFrame]:
    """
    Generate the complete statistical evaluation report.

    Loads predictions from all models (econometric + ML + DL),
    runs all tests, and saves tables to results/tables/08_*.csv.

    Returns
    -------
    dict of DataFrames:
        'metrics'        : compute_all_metrics for every model
        'bootstrap_ci'   : bootstrap confidence intervals
        'dm_pvalues'     : pairwise DM test p-values
        'dm_stats'       : pairwise DM test statistics
        'mcs'            : model confidence set membership
        'mz_regression'  : Mincer-Zarnowitz test results
        'granger'        : Granger causality table (FX → BTC)
        'chow'           : Chow test at ETF break
    """
    cfg = cfg or _load_cfg()

    # ---- Load all prediction results ----
    prediction_rows: List[Dict[str, Any]] = []
    actuals: Optional[np.ndarray] = None

    # Collect from econometric results
    econ_path = TABLES_DIR / "05_econometric_results.csv"
    ml_path   = TABLES_DIR / "06_ml_results.csv"
    dl_path   = TABLES_DIR / "07_dl_results.csv"

    # We load metric tables; for DM/bootstrap we need raw predictions
    # These are stored as numpy arrays in results/models/
    pred_dir = RESULTS_DIR / "models"
    pred_files = list(pred_dir.glob("predictions_*.npz")) if pred_dir.exists() else []

    for pf in pred_files:
        arr = np.load(pf, allow_pickle=True)
        if "y_pred" in arr and "y_true" in arr:
            target = str(arr.get("target", ""))
            if target and not _is_return_target(target):
                continue
            model_name = str(arr.get("model_name", pf.stem.replace("predictions_", "")))
            feature_set = str(arr.get("feature_set", "N/A"))
            display_key = _prediction_display_key(model_name, feature_set)
            prediction_rows.append({
                "model": model_name,
                "feature_set": feature_set,
                "key": display_key,
                "y_pred": np.asarray(arr["y_pred"], dtype=float),
                "y_true": np.asarray(arr["y_true"], dtype=float),
            })
            if actuals is None:
                actuals = arr["y_true"]

    output: Dict[str, pd.DataFrame] = {}

    # ---- Metrics table (from saved CSV results) ----
    metric_rows = []
    for path in [econ_path, ml_path, dl_path]:
        if path.exists():
            df = _filter_eval_metric_table(pd.read_csv(path))
            metric_rows.append(df)

    if metric_rows:
        metrics_df = pd.concat(metric_rows, ignore_index=True)
        metrics_df.to_csv(TABLES_DIR / "08_all_metrics.csv", index=False)
        output["metrics"] = metrics_df
        logger.info("[Eval] Metrics table saved.")

    if not prediction_rows or actuals is None:
        logger.warning(
            "No raw prediction .npz files found. "
            "DM/bootstrap tests require saving predictions via run_*_walkforward(). "
            "Generating placeholder outputs from metric tables."
        )
        # Return what we have
        return output

    min_len = min(len(row["y_true"]) for row in prediction_rows)
    prediction_rows = [
        {
            **row,
            "y_true": row["y_true"][-min_len:],
            "y_pred": row["y_pred"][-min_len:],
        }
        for row in prediction_rows
    ]
    actuals = prediction_rows[0]["y_true"]
    predictions_by_model = {row["key"]: row["y_pred"] for row in prediction_rows}

    # ---- Bootstrap confidence intervals ----
    n_bootstrap = cfg.get("evaluation", {}).get("bootstrap_n_samples", 1000)
    bootstrap_df = bootstrap_metrics_table(
        predictions_by_model, actuals, n_bootstrap=n_bootstrap
    )
    bootstrap_df.to_csv(TABLES_DIR / "08_bootstrap_ci.csv", index=False)
    output["bootstrap_ci"] = bootstrap_df

    # ---- DM test matrix ----
    dm_stats, dm_pvals = dm_test_matrix(actuals, predictions_by_model)
    dm_stats.to_csv(TABLES_DIR / "08_dm_stats.csv")
    dm_pvals.to_csv(TABLES_DIR / "08_dm_pvalues.csv")
    output["dm_stats"]   = dm_stats
    output["dm_pvalues"] = dm_pvals

    # Bonferroni on lower-triangle of DM p-values
    lower_tri_idx = np.tril_indices(len(dm_pvals), k=-1)
    flat_pvals    = dm_pvals.values[lower_tri_idx]
    adj_pvals     = bonferroni_correction(flat_pvals)
    adj_mat       = dm_pvals.copy()
    adj_mat.values[lower_tri_idx] = adj_pvals
    adj_mat.to_csv(TABLES_DIR / "08_dm_bonferroni.csv")

    # ---- Model Confidence Set ----
    losses_sq = {m: (actuals - p) ** 2 for m, p in predictions_by_model.items()}
    mcs_models = model_confidence_set(
        losses_sq,
        alpha=cfg.get("evaluation", {}).get("mcs_confidence", 0.10),
        n_bootstrap=n_bootstrap,
    )
    mcs_df = pd.DataFrame({
        "model":  list(predictions_by_model.keys()),
        "in_mcs": [m in mcs_models for m in predictions_by_model.keys()],
    })
    mcs_df.to_csv(TABLES_DIR / "08_model_confidence_set.csv", index=False)
    output["mcs"] = mcs_df
    logger.info(f"[Eval] MCS: {mcs_models}")

    # ---- Mincer-Zarnowitz regressions ----
    mz_rows = []
    for m_name, y_pred in predictions_by_model.items():
        mz_rows.append(mincer_zarnowitz(actuals, y_pred, m_name))
    mz_df = pd.DataFrame(mz_rows)
    mz_df.to_csv(TABLES_DIR / "08_mz_regression.csv", index=False)
    output["mz_regression"] = mz_df

    logger.info("[Eval] Full evaluation report generated.")
    return output


def run_granger_analysis(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Load returns data and run full Granger causality analysis (FX → BTC).

    Tests formal hypothesis H1:
        H1: FX returns have no Granger-causal relationship with BTC returns

    Saves results/tables/08_granger_causality.csv.
    """
    cfg = cfg or _load_cfg()
    returns_path = PROJECT_ROOT / "data" / "interim" / "returns.csv"

    if not returns_path.exists():
        logger.warning("returns.csv not found — run data pipeline first.")
        return pd.DataFrame()

    returns = pd.read_csv(returns_path, index_col=0, parse_dates=True)

    if "BTC-USD" not in returns.columns:
        # Try common alternative names
        btc_col = next((c for c in returns.columns
                         if "btc" in c.lower() or "bitcoin" in c.lower()), None)
        if btc_col is None:
            logger.warning("BTC column not found in returns.csv")
            return pd.DataFrame()
    else:
        btc_col = "BTC-USD"

    btc_returns = returns[btc_col].dropna()

    # FX columns: anything that looks like an FX pair
    fx_cols = [c for c in returns.columns
                if any(c.startswith(p) for p in
                       ["EUR", "GBP", "USD", "AUD", "CAD", "NZD",
                        "NOK", "BRL", "ZAR", "TRY", "INR", "MXN",
                        "JPY", "CHF", "RUB"])]
    if not fx_cols:
        fx_cols = [c for c in returns.columns if c != btc_col][:14]

    fx_returns = returns[fx_cols].dropna(how="all")
    common_idx = btc_returns.index.intersection(fx_returns.index)
    btc_returns = btc_returns.loc[common_idx]
    fx_returns  = fx_returns.loc[common_idx]

    max_lag    = cfg.get("granger", {}).get("max_lag", 5)
    correction = "bonferroni" if cfg.get(
        "evaluation", {}
    ).get("bonferroni_correction", True) else "bh"

    granger_df = granger_causality_table(
        btc_returns, fx_returns, max_lag=max_lag, correction=correction
    )
    granger_df.to_csv(TABLES_DIR / "08_granger_causality.csv", index=False)

    n_raw   = granger_df["granger_causes_raw"].sum()
    n_corr  = granger_df["granger_causes_corrected"].sum()
    n_total = len(granger_df)
    logger.info(
        f"[Granger] {n_raw}/{n_total} pairs significant at raw alpha; "
        f"{n_corr}/{n_total} after {correction} correction."
    )
    return granger_df


def run_structural_break_analysis(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Chow test at the Bitcoin ETF approval date (2024-01-10) for all models.

    Tests whether the FX→BTC relationship changed after institutional adoption.
    This is novel contribution #1 of the project.

    Loads any saved prediction .npz files and runs Chow + CUSUM.
    """
    cfg = cfg or _load_cfg()
    break_date = pd.Timestamp(
        cfg.get("data", {}).get("structural_break_date", "2024-01-10")
    )

    pred_dir  = RESULTS_DIR / "models"
    pred_files = list(pred_dir.glob("predictions_*.npz")) if pred_dir.exists() else []

    if not pred_files:
        logger.warning("No prediction .npz files found for structural break analysis.")
        return pd.DataFrame()

    rows = []
    for pf in pred_files:
        arr = np.load(pf, allow_pickle=True)
        if "y_pred" not in arr or "y_true" not in arr:
            continue
        y_true = arr["y_true"]
        y_pred = arr["y_pred"]
        dates  = arr.get("dates", None)

        if dates is not None:
            dates = pd.to_datetime(dates)
            break_idx = int(np.searchsorted(dates, break_date))
        else:
            break_idx = int(len(y_true) * 0.6)

        model_name = pf.stem.replace("predictions_", "")
        chow_res   = chow_test(y_true, y_pred, break_idx)
        chow_res["model"]      = model_name
        chow_res["break_date"] = str(break_date.date())
        rows.append(chow_res)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "08_chow_test.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Summary table builder
# ---------------------------------------------------------------------------
def build_summary_table(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Assemble the master results table for the paper:
        Model | Feature Set | RMSE | RMSE CI | DA | DA CI | DM vs Naive | MCS

    Reads from the individual 05/06/07/08 CSV files.
    """
    cfg = cfg or _load_cfg()
    rows = []

    for path, step_label in [
        (TABLES_DIR / "05_econometric_results.csv", "Econometric"),
        (TABLES_DIR / "06_ml_results.csv",          "ML"),
        (TABLES_DIR / "07_dl_results.csv",          "DL"),
    ]:
        if not path.exists():
            continue
        df = _filter_eval_metric_table(pd.read_csv(path))
        df["step"] = step_label
        if "feature_set" not in df.columns:
            df["feature_set"] = "N/A"
        df["display_key"] = df.apply(
            lambda r: _prediction_display_key(r["model"], r.get("feature_set", "N/A")),
            axis=1,
        )
        rows.append(df)

    if not rows:
        return pd.DataFrame()

    summary = pd.concat(rows, ignore_index=True)

    # Merge bootstrap CIs if available
    boot_path = TABLES_DIR / "08_bootstrap_ci.csv"
    if boot_path.exists():
        boot_df = pd.read_csv(boot_path)
        summary  = summary.merge(
            boot_df.rename(columns={"model": "display_key"})[
                ["display_key", "rmse_lo", "rmse_hi", "da_lo", "da_hi"]
            ],
            on="display_key", how="left",
        )

    # Merge MCS membership
    mcs_path = TABLES_DIR / "08_model_confidence_set.csv"
    if mcs_path.exists():
        mcs_df  = pd.read_csv(mcs_path)
        summary  = summary.merge(
            mcs_df.rename(columns={"model": "display_key"})[["display_key", "in_mcs"]],
            on="display_key", how="left",
        )

    summary.to_csv(TABLES_DIR / "08_master_results_table.csv", index=False)
    logger.info("[Eval] Master results table saved.")
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    cfg = _load_cfg()

    print("\n" + "=" * 70)
    print("  STEP 8 — STATISTICAL EVALUATION")
    print("  DM test · MCS · Bootstrap CIs · MZ regression · Granger · Chow")
    print("=" * 70)

    print("\n[1/4] Granger causality analysis (tests H1: FX ↛ BTC?)…")
    granger_df = run_granger_analysis(cfg)
    if not granger_df.empty:
        print(granger_df.to_string(index=False))
        n_sig = granger_df["granger_causes_corrected"].sum()
        n_tot = len(granger_df)
        print(f"\n→ H1 result: {n_sig}/{n_tot} FX pairs Granger-cause BTC "
               f"after correction")
        if n_sig == 0:
            print("  H1 NOT REJECTED: No FX pair Granger-causes BTC (efficient markets)")
        elif n_sig <= 3:
            print("  H1 PARTIALLY REJECTED: Some FX pairs show causal relationship")
        else:
            print("  H1 REJECTED: Multiple FX pairs Granger-cause BTC")

    print("\n[2/4] Full evaluation report (DM, MCS, bootstrap, MZ)…")
    report = generate_evaluation_report(cfg)
    for table_name, df in report.items():
        if not df.empty:
            print(f"\n  [{table_name}]")
            print(df.to_string(index=False) if len(df) < 20 else df.head(5).to_string())

    print("\n[3/4] Structural break analysis (Chow test at ETF date)…")
    chow_df = run_structural_break_analysis(cfg)
    if not chow_df.empty:
        print(chow_df.to_string(index=False))

    print("\n[4/4] Master results table…")
    summary = build_summary_table(cfg)
    if not summary.empty:
        print(f"  {len(summary)} model results compiled.")
        print(summary[["model", "rmse", "da"]].head(10).to_string(index=False))

    print("\n" + "=" * 70)
    print("  Step 8 complete. Results in results/tables/08_*.csv")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
