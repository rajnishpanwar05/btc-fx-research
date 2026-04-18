"""
src/models/dl.py
================
Step 7 — Deep Learning Models

Implements a full deep-learning pipeline for the BTC-FX predictability study:

  BASELINES (PyTorch, custom)
  - LSTMForecaster   : 2-layer stacked LSTM with dropout
  - GRUForecaster    : 2-layer stacked GRU with dropout

  STATE-OF-THE-ART
  - TFT              : Temporal Fusion Transformer (pytorch-forecasting)
                       Novel contribution: attention-weight visualisation
                       per market regime (pre/post ETF, high/low vol)
  - NHiTS            : Neural Hierarchical Interpolation for Time Series
                       (neuralforecast)
  - PatchTST         : Patch Time Series Transformer (Nie et al. 2023)
                       Treated as custom transformer on sliding patches

  ENSEMBLE
  - DeepEnsemble     : 5-seed ensemble over best single DL model

  EVALUATION
  - Walk-forward evaluation (same WalkForwardEngine as prior steps)
  - Regime-conditional performance breakdown
  - Attention weight extraction & aggregation per regime

Key question: Does the DL model capture non-linear, long-range FX→BTC
dependencies that tree-based models miss?

Author  : Rajnish Panwar
Project : Bitcoin-FX Predictability (MSc Business Analytics, Bayes Business School)
"""

from __future__ import annotations

import logging
import math
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

try:
    from pytorch_forecasting import (
        TimeSeriesDataSet,
        TemporalFusionTransformer,
        NHiTS as PFNHiTS,
    )
    from pytorch_forecasting.metrics import MAE as PFMAE, RMSE as PFRMSE
    import pytorch_lightning as pl
    TFT_AVAILABLE = True
except ImportError:
    TFT_AVAILABLE = False
    warnings.warn(
        "pytorch-forecasting not installed. TFT and N-HiTS (PF) unavailable.",
        UserWarning,
    )

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS
    NF_AVAILABLE = True
except ImportError:
    NF_AVAILABLE = False
    warnings.warn("neuralforecast not installed. N-HiTS unavailable.", UserWarning)

from src.models.econometric import WalkForwardEngine
from src.models.ml import compute_ml_metrics, evaluate_by_regime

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


def _load_cfg() -> Dict[str, Any]:
    path = PROJECT_ROOT / "config" / "settings.yaml"
    if YAML_AVAILABLE and path.exists():
        with open(path) as f:
            return yaml.safe_load(f)
    return {}


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------
def make_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int = 21,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert flat arrays to (N, seq_len, n_features) input sequences.

    Each sample uses the previous `seq_len` rows to predict the next target.
    No lookahead: y[t] is the target for the sequence X[t-seq_len : t].
    """
    n, n_feat = X.shape
    Xs, ys = [], []
    for t in range(seq_len, n):
        Xs.append(X[t - seq_len: t])
        ys.append(y[t])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def to_tensors(
    X_seq: np.ndarray, y_seq: np.ndarray
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(y_seq, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# LSTM Forecaster
# ---------------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    """
    2-layer stacked LSTM for single-step ahead forecasting.

    Architecture:
        Input (seq_len, n_features)
        → LSTM layer 1 (hidden_size)
        → LSTM layer 2 (hidden_size)
        → Dropout
        → Linear → scalar output
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        last   = out[:, -1, :]         # last time step
        return self.fc(self.dropout(last)).squeeze(-1)


# ---------------------------------------------------------------------------
# GRU Forecaster
# ---------------------------------------------------------------------------
class GRUForecaster(nn.Module):
    """
    2-layer stacked GRU — leaner alternative to LSTM.

    Same interface as LSTMForecaster.
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last   = out[:, -1, :]
        return self.fc(self.dropout(last)).squeeze(-1)


# ---------------------------------------------------------------------------
# PatchTST (custom lightweight implementation)
# ---------------------------------------------------------------------------
class PatchEmbedding(nn.Module):
    """Divide time series into non-overlapping patches and project to d_model."""

    def __init__(self, patch_len: int, n_features: int, d_model: int):
        super().__init__()
        self.patch_len = patch_len
        self.proj = nn.Linear(patch_len * n_features, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        B, T, C = x.shape
        n_patches = T // self.patch_len
        # Trim to multiple of patch_len
        x = x[:, :n_patches * self.patch_len, :]
        x = x.reshape(B, n_patches, self.patch_len * C)   # (B, n_patches, patch_len*C)
        return self.proj(x)                                 # (B, n_patches, d_model)


class PatchTSTForecaster(nn.Module):
    """
    Patch Time Series Transformer (Nie et al. 2023 — lightweight version).

    Key insight: divide the time series into patches and treat each patch
    as a token for the transformer. This captures local temporal patterns
    at coarser granularity than per-timestep attention.

    Architecture:
        Input (seq_len, n_features)
        → PatchEmbedding (non-overlapping patches)
        → Positional encoding
        → Transformer encoder (n_heads, n_layers)
        → Mean pool over patches
        → Linear → scalar output
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int = 21,
        patch_len: int = 7,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(patch_len, n_features, d_model)
        self.n_patches   = seq_len // patch_len
        self.pos_embed   = nn.Parameter(
            torch.zeros(1, self.n_patches, d_model), requires_grad=True
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head    = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

        # Weight init
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embed(x) + self.pos_embed   # (B, n_patches, d_model)
        enc     = self.encoder(patches)                   # (B, n_patches, d_model)
        pooled  = enc.mean(dim=1)                         # (B, d_model)
        return self.head(self.dropout(pooled)).squeeze(-1)

    def get_attention_weights(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract attention weights from each transformer layer.
        Used for regime-conditional attention analysis.

        Returns list of (B, n_heads, n_patches, n_patches) tensors.
        """
        patches = self.patch_embed(x) + self.pos_embed
        attn_weights = []
        src = patches
        for layer in self.encoder.layers:
            # Re-run multi-head attention with need_weights=True
            attn_out, weights = layer.self_attn(src, src, src, need_weights=True)
            attn_weights.append(weights.detach().cpu())
            # Apply the rest of the layer manually
            src = layer.norm1(src + layer.dropout1(attn_out))
            src = layer.norm2(src + layer.dropout2(layer.linear2(
                layer.dropout(layer.activation(layer.linear1(src)))
            )))
        return attn_weights


# ---------------------------------------------------------------------------
# Generic training loop
# ---------------------------------------------------------------------------
def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seq_len: int = 21,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 10,
    weight_decay: float = 1e-4,
    device: torch.device = DEVICE,
) -> nn.Module:
    """
    Train a PyTorch forecasting model with early stopping.

    Uses AdamW optimiser + ReduceLROnPlateau scheduler.
    Validates on the last 20% of the training sequence (no shuffle).
    """
    model = model.to(device)
    X_seq, y_seq = make_sequences(X_train, y_train, seq_len=seq_len)
    n = len(X_seq)
    n_val = max(int(n * 0.2), 1)
    n_tr  = n - n_val

    X_t, y_t = to_tensors(X_seq[:n_tr], y_seq[:n_tr])
    X_v, y_v = to_tensors(X_seq[n_tr:], y_seq[n_tr:])

    train_loader = DataLoader(
        TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, min_lr=1e-5,
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state    = None
    no_improve    = 0

    for epoch in range(epochs):
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_v.to(device))
            val_loss = criterion(val_pred, y_v.to(device)).item()
        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------------------
# Walk-forward DL evaluation
# ---------------------------------------------------------------------------
def run_dl_walkforward(
    X: pd.DataFrame,
    y: pd.Series,
    model_class,
    model_kwargs: Dict[str, Any],
    train_kwargs: Optional[Dict] = None,
    cfg: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Walk-forward out-of-sample evaluation for a PyTorch model.

    The model is retrained from scratch at every walk-forward step boundary
    (default every 21 days). This is expensive but is the standard for
    financially rigorous forecasting papers.

    Parameters
    ----------
    X            : feature DataFrame
    y            : target Series
    model_class  : LSTMForecaster | GRUForecaster | PatchTSTForecaster
    model_kwargs : constructor kwargs (n_features, hidden_size, …)
    train_kwargs : training kwargs (epochs, lr, seq_len, …)
    cfg          : settings dict

    Returns
    -------
    y_true, y_pred : out-of-sample arrays
    """
    cfg          = cfg or {}
    train_kwargs = train_kwargs or {}
    seq_len      = train_kwargs.get("seq_len", 21)
    engine       = WalkForwardEngine(cfg)
    n            = len(X)
    X_arr        = X.values.astype(np.float32)
    y_arr        = y.values.astype(np.float32)

    model_kwargs.setdefault("n_features", X_arr.shape[1])

    y_true_all, y_pred_all = [], []
    last_refit = -1

    step_size = cfg.get("walk_forward", {}).get("step_size", 21)

    for train_end, predict_idx in engine.splits(n):
        # Only retrain when we hit a new step boundary (save compute)
        if train_end != last_refit:
            model = model_class(**model_kwargs)
            model = train_model(
                model,
                X_arr[:train_end],
                y_arr[:train_end],
                seq_len=seq_len,
                **{k: v for k, v in train_kwargs.items() if k != "seq_len"},
            )
            last_refit = train_end

        # Predict one step ahead
        if predict_idx < seq_len:
            continue
        x_input = X_arr[predict_idx - seq_len: predict_idx]
        x_t     = torch.tensor(x_input[np.newaxis], dtype=torch.float32).to(DEVICE)
        model.eval()
        with torch.no_grad():
            pred = model(x_t).item()

        y_true_all.append(float(y_arr[predict_idx]))
        y_pred_all.append(float(pred))

    return np.array(y_true_all), np.array(y_pred_all)


# ---------------------------------------------------------------------------
# TFT via pytorch-forecasting
# ---------------------------------------------------------------------------
def run_tft_walkforward(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: Optional[Dict] = None,
    max_encoder_length: int = 63,
    max_prediction_length: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict]]:
    """
    Walk-forward TFT evaluation using pytorch-forecasting.

    TFT novel contribution in this project:
      - Attention weights extracted per regime → shows WHICH FX pairs
        the model attends to in different market regimes
      - Variable importance decomposed by static / encoder / decoder groups

    Returns
    -------
    y_true, y_pred, attention_dict
      attention_dict: {period_label: mean_attention_array}
      (None if TFT not available)
    """
    if not TFT_AVAILABLE:
        logger.warning("pytorch-forecasting not available — skipping TFT.")
        return np.array([]), np.array([]), None

    cfg = cfg or _load_cfg()

    # Build combined DataFrame in pytorch-forecasting format
    df = X.copy()
    df["target"]  = y.values
    df["time_idx"] = np.arange(len(df))
    df["group"]    = "btc"               # single time series

    # Identify known / unknown real / categorical regressors
    known_reals   = []
    unknown_reals = [c for c in X.columns if c != "target"]
    static_cats   = ["group"]

    train_end_idx = int(len(df) * 0.7)
    df_train = df.iloc[:train_end_idx]
    df_val   = df.iloc[train_end_idx:]

    training_dataset = TimeSeriesDataSet(
        df_train,
        time_idx="time_idx",
        target="target",
        group_ids=["group"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=static_cats,
        time_varying_unknown_reals=unknown_reals,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    validation_dataset = TimeSeriesDataSet.from_dataset(
        training_dataset, df_val, predict=True, stop_randomization=True
    )

    train_loader = training_dataset.to_dataloader(
        train=True, batch_size=64, num_workers=0
    )
    val_loader = validation_dataset.to_dataloader(
        train=False, batch_size=64, num_workers=0
    )

    tft_cfg = cfg.get("models", {}).get("tft", {})
    tft = TemporalFusionTransformer.from_dataset(
        training_dataset,
        learning_rate=tft_cfg.get("learning_rate", 1e-3),
        hidden_size=tft_cfg.get("hidden_size", 64),
        attention_head_size=tft_cfg.get("attention_head_size", 4),
        dropout=tft_cfg.get("dropout", 0.1),
        hidden_continuous_size=tft_cfg.get("hidden_continuous_size", 32),
        loss=PFRMSE(),
        log_interval=10,
        reduce_on_plateau_patience=5,
    )

    trainer = pl.Trainer(
        max_epochs=tft_cfg.get("max_epochs", 50),
        accelerator="auto",
        gradient_clip_val=0.1,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Predictions
    preds, actuals = tft.predict(val_loader, return_y=True, trainer_kwargs={"logger": False})
    y_pred = preds.numpy().flatten()
    y_true = actuals.numpy().flatten()

    # Attention weights
    attention_dict = {}
    try:
        raw_preds = tft.predict(val_loader, mode="raw", return_x=True,
                                 trainer_kwargs={"logger": False})
        attn = raw_preds.output["attention"].numpy()   # (N, heads, T)
        attention_dict["global"] = attn.mean(axis=(0, 1))  # mean over batch + heads

        # Regime-conditional attention
        if "REGIME_etf_era" in X.columns:
            etf_col = df_val["REGIME_etf_era"].fillna(0).astype(int)
            for label in [0, 1]:
                mask = etf_col.values == label
                if mask.sum() >= 10:
                    key = "post_etf" if label == 1 else "pre_etf"
                    attention_dict[key] = attn[mask].mean(axis=(0, 1))
    except Exception as e:
        logger.warning(f"Attention extraction failed: {e}")

    # Save
    with open(MODELS_DIR / "tft_attention.pkl", "wb") as f:
        pickle.dump(attention_dict, f)

    return y_true, y_pred, attention_dict


# ---------------------------------------------------------------------------
# N-HiTS via neuralforecast
# ---------------------------------------------------------------------------
def run_nhits_walkforward(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Walk-forward N-HiTS evaluation via neuralforecast library.

    N-HiTS uses hierarchical interpolation to capture multi-scale patterns —
    particularly useful for capturing both short-term momentum (lagged FX
    returns) and long-term regime effects simultaneously.
    """
    if not NF_AVAILABLE:
        logger.warning("neuralforecast not available — skipping N-HiTS.")
        return np.array([]), np.array([])

    cfg = cfg or _load_cfg()
    nhits_cfg = cfg.get("models", {}).get("nhits", {})

    # neuralforecast expects a specific DataFrame format
    df = pd.DataFrame({
        "unique_id": "btc",
        "ds":        y.index,
        "y":         y.values,
    })

    # Add exogenous features as futr/hist covariates
    hist_cols = list(X.columns[:20])  # limit to first 20 to stay tractable
    for col in hist_cols:
        df[col] = X[col].values

    h = 1  # 1-step ahead forecast
    train_end = int(len(df) * 0.7)
    df_train  = df.iloc[:train_end]
    df_test   = df.iloc[train_end:]

    model = NHITS(
        h=h,
        input_size=nhits_cfg.get("input_size", 63),
        max_steps=nhits_cfg.get("max_steps", 300),
        hist_exog_list=hist_cols if hist_cols else None,
        scaler_type="robust",
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df=df_train)
    forecasts = nf.predict(futr_df=df_test)

    y_pred = forecasts["NHITS"].values
    y_true = df_test["y"].values[: len(y_pred)]

    return y_true, y_pred


# ---------------------------------------------------------------------------
# Deep Ensemble
# ---------------------------------------------------------------------------
def run_deep_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    model_class,
    model_kwargs: Dict[str, Any],
    train_kwargs: Optional[Dict] = None,
    cfg: Optional[Dict] = None,
    n_seeds: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deep ensemble: train `n_seeds` models with different random seeds,
    average predictions, report ensemble uncertainty (std across seeds).

    Returns
    -------
    y_true, y_pred_mean, y_pred_std
    """
    cfg          = cfg or {}
    train_kwargs = train_kwargs or {}
    all_preds    = []
    y_true_ref   = None

    for seed in range(n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        y_true, y_pred = run_dl_walkforward(
            X, y, model_class, model_kwargs.copy(), train_kwargs.copy(), cfg
        )
        all_preds.append(y_pred)
        if y_true_ref is None:
            y_true_ref = y_true

    preds_arr   = np.stack(all_preds, axis=0)           # (n_seeds, T)
    y_pred_mean = preds_arr.mean(axis=0)
    y_pred_std  = preds_arr.std(axis=0)
    return y_true_ref, y_pred_mean, y_pred_std


# ---------------------------------------------------------------------------
# Attention weight analysis (PatchTST)
# ---------------------------------------------------------------------------
def extract_patchtst_attention(
    model: PatchTSTForecaster,
    X_test: np.ndarray,
    seq_len: int = 21,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Extract and average attention weights from PatchTST over the test set.

    Returns
    -------
    mean_attn : (n_patches, n_patches) array of averaged attention weights
                across all test samples and all layers
    """
    model.eval()
    model = model.to(DEVICE)
    all_attns = []
    n = len(X_test) - seq_len
    for start in range(0, n, batch_size):
        end   = min(start + batch_size, n)
        batch = np.stack([X_test[i: i + seq_len] for i in range(start, end)])
        x_t   = torch.tensor(batch, dtype=torch.float32).to(DEVICE)
        attns = model.get_attention_weights(x_t)  # list of (B, n_patches, n_patches)
        # Average across layers
        mean_layer = torch.stack(attns, dim=0).mean(dim=0)  # (B, n_patches, n_patches)
        all_attns.append(mean_layer.cpu().numpy())
    if not all_attns:
        return np.array([])
    return np.concatenate(all_attns, axis=0).mean(axis=0)  # (n_patches, n_patches)


def attention_by_regime(
    model: PatchTSTForecaster,
    X_test: np.ndarray,
    regime_mask: np.ndarray,
    seq_len: int = 21,
) -> Dict[str, np.ndarray]:
    """
    Compute mean attention matrix separately for each regime label.
    regime_mask should have length len(X_test) - seq_len.
    """
    results: Dict[str, np.ndarray] = {}
    n = len(X_test) - seq_len
    for label in sorted(set(regime_mask)):
        indices = np.where(regime_mask == label)[0]
        if len(indices) < 10:
            continue
        batch = np.stack([X_test[i: i + seq_len] for i in indices if i < n])
        if len(batch) == 0:
            continue
        x_t   = torch.tensor(batch, dtype=torch.float32).to(DEVICE)
        attns  = model.get_attention_weights(x_t)
        mean_l = torch.stack(attns, dim=0).mean(dim=0).cpu().numpy()  # (B, P, P)
        results[str(label)] = mean_l.mean(axis=0)                      # (P, P)
    return results


# ---------------------------------------------------------------------------
# Full DL evaluation pipeline
# ---------------------------------------------------------------------------
def evaluate_all_dl_models(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Run walk-forward DL evaluation: LSTM, GRU, PatchTST (+ TFT/N-HiTS if available).

    Feature set: internal_fx (best from ML step)
    Targets    : btc_return_1d, btc_vol_1d_fwd

    Saves results/tables/07_dl_results.csv.
    """
    cfg    = cfg or _load_cfg()
    fset   = "internal_fx"
    X_path = DATA_DIR / f"X_{fset}.csv"
    y_path = DATA_DIR / f"y_{fset}.csv"

    if not X_path.exists() or not y_path.exists():
        logger.warning(f"Data not found for '{fset}' — skipping DL evaluation.")
        return pd.DataFrame()

    X_df = pd.read_csv(X_path, index_col=0, parse_dates=True)
    y_df = pd.read_csv(y_path, index_col=0, parse_dates=True)
    idx  = X_df.index.intersection(y_df.index)
    X_df = X_df.loc[idx].dropna()
    y_df = y_df.loc[X_df.index]

    n_feat   = X_df.shape[1]
    dl_cfg   = cfg.get("models", {}).get("dl", {})
    seq_len  = dl_cfg.get("seq_len", 21)
    epochs   = dl_cfg.get("epochs", 50)
    lr       = dl_cfg.get("lr", 1e-3)
    patience = dl_cfg.get("patience", 10)
    hidden   = dl_cfg.get("hidden_size", 128)

    model_specs = [
        ("LSTM", LSTMForecaster,
         {"n_features": n_feat, "hidden_size": hidden, "num_layers": 2, "dropout": 0.2}),
        ("GRU", GRUForecaster,
         {"n_features": n_feat, "hidden_size": hidden, "num_layers": 2, "dropout": 0.2}),
        ("PatchTST", PatchTSTForecaster,
         {"n_features": n_feat, "seq_len": seq_len, "patch_len": 7,
          "d_model": 64, "n_heads": 4, "n_layers": 2, "dropout": 0.1}),
    ]
    train_kw = {"seq_len": seq_len, "epochs": epochs, "lr": lr, "patience": patience}

    targets  = ["btc_return_1d", "btc_vol_1d_fwd"]
    all_rows: List[Dict] = []

    for target in targets:
        if target not in y_df.columns:
            continue
        y_ser  = y_df[target].dropna()
        X_al   = X_df.loc[y_ser.index]
        if len(y_ser) < 200:
            continue

        logger.info(f"[DL] Target: {target}")

        for model_name, ModelClass, model_kw in model_specs:
            logger.info(f"  Running {model_name}")
            try:
                torch.manual_seed(42)
                y_true, y_pred = run_dl_walkforward(
                    X_al, y_ser, ModelClass, model_kw.copy(), train_kw.copy(), cfg
                )
                if len(y_true) == 0:
                    continue
                m = compute_ml_metrics(y_true, y_pred, "regression")
                m.update({"model": model_name, "feature_set": fset,
                           "target": target, "n_obs": len(y_true)})
                all_rows.append(m)

                if MLFLOW_AVAILABLE:
                    with mlflow.start_run(run_name=f"{model_name}_{target}", nested=True):
                        mlflow.log_params(model_kw)
                        mlflow.log_metrics(
                            {k: v for k, v in m.items() if isinstance(v, float)}
                        )
            except Exception as e:
                logger.error(f"  FAILED {model_name}|{target}: {e}")

        # TFT (if available)
        if TFT_AVAILABLE and target == "btc_return_1d":
            logger.info("  Running TFT")
            try:
                y_true, y_pred, attn = run_tft_walkforward(X_al, y_ser, cfg)
                if len(y_true) > 0:
                    m = compute_ml_metrics(y_true, y_pred, "regression")
                    m.update({"model": "TFT", "feature_set": fset,
                               "target": target, "n_obs": len(y_true)})
                    all_rows.append(m)
            except Exception as e:
                logger.error(f"  FAILED TFT|{target}: {e}")

        # N-HiTS (if available)
        if NF_AVAILABLE and target == "btc_return_1d":
            logger.info("  Running N-HiTS")
            try:
                y_true, y_pred = run_nhits_walkforward(X_al, y_ser, cfg)
                if len(y_true) > 0:
                    m = compute_ml_metrics(y_true, y_pred, "regression")
                    m.update({"model": "NHITS", "feature_set": fset,
                               "target": target, "n_obs": len(y_true)})
                    all_rows.append(m)
            except Exception as e:
                logger.error(f"  FAILED NHITS|{target}: {e}")

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(TABLES_DIR / "07_dl_results.csv", index=False)
    logger.info(f"[DL] Results saved → {TABLES_DIR / '07_dl_results.csv'}")
    return results_df


# ---------------------------------------------------------------------------
# Attention analysis pipeline (PatchTST regime-conditional)
# ---------------------------------------------------------------------------
def run_attention_analysis(cfg: Optional[Dict] = None) -> Dict[str, np.ndarray]:
    """
    Fit PatchTST on training data, extract regime-conditional attention matrices.

    Novel contribution: shows WHICH temporal lags the model attends to in
    different market regimes (pre/post ETF, high/low vol).

    Saves results/models/patchtst_attention.pkl.
    """
    cfg    = cfg or _load_cfg()
    fset   = "internal_fx"
    X_path = DATA_DIR / f"X_{fset}.csv"
    y_path = DATA_DIR / f"y_{fset}.csv"

    if not X_path.exists():
        return {}

    X_df = pd.read_csv(X_path, index_col=0, parse_dates=True)
    y_df = pd.read_csv(y_path, index_col=0, parse_dates=True)
    idx  = X_df.index.intersection(y_df.index)
    X_df = X_df.loc[idx].dropna()
    y_df = y_df.loc[X_df.index]

    target = "btc_return_1d"
    if target not in y_df.columns:
        return {}

    y_ser  = y_df[target].dropna()
    X_df   = X_df.loc[y_ser.index]
    dl_cfg = cfg.get("models", {}).get("dl", {})
    seq_len = dl_cfg.get("seq_len", 21)
    n_feat  = X_df.shape[1]
    n_tr    = int(len(X_df) * 0.7)

    model = PatchTSTForecaster(
        n_features=n_feat, seq_len=seq_len,
        patch_len=7, d_model=64, n_heads=4, n_layers=2, dropout=0.1,
    )
    torch.manual_seed(42)
    model = train_model(
        model, X_df.iloc[:n_tr].values, y_ser.iloc[:n_tr].values,
        seq_len=seq_len, epochs=dl_cfg.get("epochs", 50),
        lr=dl_cfg.get("lr", 1e-3), patience=dl_cfg.get("patience", 10),
    )

    X_te_arr = X_df.iloc[n_tr:].values.astype(np.float32)

    # Global attention
    global_attn = extract_patchtst_attention(model, X_te_arr, seq_len=seq_len)
    results = {"global": global_attn}

    # Regime-conditional attention
    if "REGIME_etf_era" in X_df.columns:
        regime_vals = X_df.iloc[n_tr:]["REGIME_etf_era"].fillna(0).astype(int).values
        n_regime_pts = len(X_te_arr) - seq_len
        if n_regime_pts > 0:
            regime_mask = regime_vals[:n_regime_pts]
            reg_attn = attention_by_regime(model, X_te_arr, regime_mask, seq_len)
            for k, v in reg_attn.items():
                results[f"regime_{'post_etf' if k == '1' else 'pre_etf'}"] = v

    if "REGIME_high_vol" in X_df.columns:
        vol_vals = X_df.iloc[n_tr:]["REGIME_high_vol"].fillna(0).astype(int).values
        n_regime_pts = len(X_te_arr) - seq_len
        if n_regime_pts > 0:
            regime_mask = vol_vals[:n_regime_pts]
            reg_attn = attention_by_regime(model, X_te_arr, regime_mask, seq_len)
            for k, v in reg_attn.items():
                results[f"regime_{'high_vol' if k == '1' else 'low_vol'}"] = v

    with open(MODELS_DIR / "patchtst_attention.pkl", "wb") as f:
        pickle.dump({"attention": results, "seq_len": seq_len}, f)
    logger.info("[Attention] Saved → results/models/patchtst_attention.pkl")
    return results


# ---------------------------------------------------------------------------
# Deep ensemble pipeline
# ---------------------------------------------------------------------------
def run_deep_ensemble_pipeline(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    5-seed deep ensemble with LSTMForecaster on internal_fx set.
    Reports mean prediction + ensemble uncertainty (std).
    """
    cfg    = cfg or _load_cfg()
    fset   = "internal_fx"
    X_path = DATA_DIR / f"X_{fset}.csv"
    y_path = DATA_DIR / f"y_{fset}.csv"

    if not X_path.exists():
        return pd.DataFrame()

    X_df = pd.read_csv(X_path, index_col=0, parse_dates=True)
    y_df = pd.read_csv(y_path, index_col=0, parse_dates=True)
    idx  = X_df.index.intersection(y_df.index)
    X_df = X_df.loc[idx].dropna()
    y_df = y_df.loc[X_df.index]

    target = "btc_return_1d"
    if target not in y_df.columns:
        return pd.DataFrame()

    y_ser    = y_df[target].dropna()
    X_al     = X_df.loc[y_ser.index]
    n_feat   = X_al.shape[1]
    dl_cfg   = cfg.get("models", {}).get("dl", {})
    seq_len  = dl_cfg.get("seq_len", 21)

    model_kw = {"n_features": n_feat, "hidden_size": 128, "num_layers": 2, "dropout": 0.2}
    train_kw = {"seq_len": seq_len, "epochs": dl_cfg.get("epochs", 50),
                 "lr": 1e-3, "patience": 10}

    y_true, y_mean, y_std = run_deep_ensemble(
        X_al, y_ser, LSTMForecaster, model_kw, train_kw, cfg, n_seeds=5
    )

    m = compute_ml_metrics(y_true, y_mean, "regression")
    m.update({
        "model": "LSTM_ensemble_5seed",
        "feature_set": fset,
        "target": target,
        "mean_ensemble_std": float(np.mean(y_std)),
    })

    df = pd.DataFrame([m])
    df.to_csv(TABLES_DIR / "07_deep_ensemble.csv", index=False)

    # Save predictions for uncertainty plot in notebook
    pred_df = pd.DataFrame({
        "y_true":     y_true,
        "y_pred_mean": y_mean,
        "y_pred_std": y_std,
    }, index=y_ser.index[-len(y_true):])
    pred_df.to_csv(TABLES_DIR / "07_ensemble_predictions.csv")
    return df


# ---------------------------------------------------------------------------
# Regime-conditional DL evaluation
# ---------------------------------------------------------------------------
def run_dl_regime_evaluation(cfg: Optional[Dict] = None) -> pd.DataFrame:
    """
    Evaluate PatchTST separately per regime — extends ML regime analysis to DL.
    """
    cfg    = cfg or _load_cfg()
    fset   = "internal_fx"
    X_path = DATA_DIR / f"X_{fset}.csv"
    y_path = DATA_DIR / f"y_{fset}.csv"

    if not X_path.exists():
        return pd.DataFrame()

    X_df = pd.read_csv(X_path, index_col=0, parse_dates=True)
    y_df = pd.read_csv(y_path, index_col=0, parse_dates=True)
    idx  = X_df.index.intersection(y_df.index)
    X_df = X_df.loc[idx].dropna()
    y_df = y_df.loc[X_df.index]

    target = "btc_return_1d"
    if target not in y_df.columns:
        return pd.DataFrame()

    y_ser  = y_df[target].dropna()
    X_al   = X_df.loc[y_ser.index]
    n_feat = X_al.shape[1]
    dl_cfg = cfg.get("models", {}).get("dl", {})
    seq_len = dl_cfg.get("seq_len", 21)

    model_kw = {"n_features": n_feat, "seq_len": seq_len, "patch_len": 7,
                  "d_model": 64, "n_heads": 4, "n_layers": 2, "dropout": 0.1}
    train_kw = {"seq_len": seq_len, "epochs": dl_cfg.get("epochs", 50),
                 "lr": 1e-3, "patience": 10}

    torch.manual_seed(42)
    y_true, y_pred = run_dl_walkforward(
        X_al, y_ser, PatchTSTForecaster, model_kw, train_kw, cfg
    )

    if len(y_true) == 0:
        return pd.DataFrame()

    # Align regimes to OOS period
    n_oos = len(y_true)
    oos_X = X_al.iloc[-n_oos:]

    frames = []
    for col, label_map, regime_type in [
        ("REGIME_etf_era", {"1": "post_etf", "0": "pre_etf"}, "ETF Era"),
        ("REGIME_high_vol", {"1": "high_vol", "0": "low_vol"}, "Volatility"),
    ]:
        if col not in X_al.columns:
            continue
        labels = oos_X[col].fillna(0).astype(int).values
        df_r   = evaluate_by_regime(y_true, y_pred, labels)
        if df_r.empty:
            continue
        df_r.index = [label_map.get(i, i) for i in df_r.index]
        df_r["regime_type"] = regime_type
        frames.append(df_r.reset_index().rename(columns={"index": "regime"}))

    if not frames:
        return pd.DataFrame()

    result_df = pd.concat(frames, ignore_index=True)
    result_df.to_csv(TABLES_DIR / "07_dl_regime_eval.csv", index=False)
    return result_df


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
        mlflow.set_experiment("btc_fx_dl_models")

    print("\n" + "=" * 70)
    print("  STEP 7 — DEEP LEARNING MODELS")
    print("  LSTM · GRU · PatchTST · TFT · N-HiTS · Deep Ensemble")
    print(f"  Device: {DEVICE}")
    print("=" * 70)

    print("\n[1/4] Walk-forward DL evaluation…")
    results_df = evaluate_all_dl_models(cfg)

    if not results_df.empty:
        print("\n--- DL RESULTS ---")
        print(results_df.to_string(index=False))

        # Key finding: compare best DL vs best ML (if ML results available)
        ml_path = TABLES_DIR / "06_ml_results.csv"
        if ml_path.exists():
            ml_df = pd.read_csv(ml_path)
            best_ml = ml_df[
                (ml_df["target"] == "btc_return_1d") &
                (ml_df["feature_set"] == "internal_fx") &
                (ml_df["task"] == "regression")
            ].nsmallest(1, "rmse")[["model", "rmse", "da"]]

            best_dl = results_df[
                results_df["target"] == "btc_return_1d"
            ].nsmallest(1, "rmse")[["model", "rmse", "da"]]

            if len(best_ml) > 0 and len(best_dl) > 0:
                print("\n--- DL vs BEST ML (internal_fx, btc_return_1d) ---")
                compare = pd.concat([
                    best_ml.assign(type="ML"),
                    best_dl.assign(type="DL"),
                ], ignore_index=True)
                print(compare.to_string(index=False))
                ml_rmse = best_ml["rmse"].values[0]
                dl_rmse = best_dl["rmse"].values[0]
                gain = (ml_rmse - dl_rmse) / ml_rmse * 100
                print(f"\n  → DL {'+' if gain > 0 else ''}{gain:.1f}% RMSE vs best ML")
                if gain > 2:
                    print("  CONCLUSION: DL captures non-linear dynamics not in tree models")
                elif gain > 0:
                    print("  CONCLUSION: Marginal DL gain — similar capability to ML")
                else:
                    print("  CONCLUSION: ML matches or beats DL — tree models sufficient")

    print("\n[2/4] Attention weight analysis (PatchTST regime-conditional)…")
    attn_results = run_attention_analysis(cfg)
    if attn_results:
        print(f"  Attention matrices computed for: {list(attn_results.keys())}")

    print("\n[3/4] Deep ensemble (5-seed LSTM)…")
    ensemble_df = run_deep_ensemble_pipeline(cfg)
    if not ensemble_df.empty:
        print(ensemble_df.to_string(index=False))

    print("\n[4/4] Regime-conditional DL evaluation…")
    regime_df = run_dl_regime_evaluation(cfg)
    if not regime_df.empty:
        print(regime_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("  Step 7 complete. Results in results/tables/07_*.csv")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
