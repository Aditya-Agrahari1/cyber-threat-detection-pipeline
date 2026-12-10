"""
Phase 3: Reconstruction Scoring

* Per-event anomaly score = reconstruction error of the *last* event in its window.
* The error is also returned per feature (duration, hour, distance, bytes, gap, resource, auth, OS)
  so Phase 4/5 can use it as features and explanations without re-running the network.
* Normalisation helpers: robust z-score calibrated on benign validation events, plus the original
  static and trailing-30-day rolling min-max options.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.phase3_sequence_model.dataset import CONT_FEATURES, AccessLogSequenceDataset

ERR_CAT_COLS = ["rec_err_resource", "rec_err_auth", "rec_err_os"]
_CONT_ERR_NAMES = {"duration": "rec_err_duration", "hour_sin": "rec_err_hour_sin", "hour_cos": "rec_err_hour_cos",
                   "geo_dist": "rec_err_geo_dist", "bytes": "rec_err_bytes", "gap": "rec_err_gap"}


def error_columns(n_cont: int = len(CONT_FEATURES)) -> List[str]:
    return [_CONT_ERR_NAMES[c] for c in CONT_FEATURES[:n_cont]] + ERR_CAT_COLS


@torch.no_grad()
def compute_error_breakdown(model: nn.Module, dataset: AccessLogSequenceDataset, device: torch.device,
                            batch_size: int = 1024) -> pd.DataFrame:
    """Per-feature reconstruction error at the final timestep for every event in `dataset`."""
    model.eval()
    n_cont = dataset.cont_feats.shape[1]
    out = np.zeros((len(dataset), n_cont + 3), dtype=np.float32)
    for cat, cont, rows in dataset.iterate_batches(batch_size):
        cat, cont = cat.to(device), cont.to(device)
        pred_cont, pred_res, pred_auth, pred_os = model(cat, cont)
        last = cat.shape[1] - 1
        mse = (pred_cont[:, last, :] - cont[:, last, :]) ** 2
        ce = [F.cross_entropy(p[:, last, :], cat[:, last, j], reduction="none", ignore_index=0)
              for j, p in enumerate((pred_res, pred_auth, pred_os))]
        out[rows] = torch.cat([mse, torch.stack(ce, dim=1)], dim=1).cpu().numpy()
    return pd.DataFrame(out, columns=error_columns(n_cont))


def compute_timestep_scores(model: nn.Module, dataset: AccessLogSequenceDataset, device: torch.device,
                            batch_size: int = 1024) -> Tuple[List[str], np.ndarray]:
    """Total reconstruction error per event (kept for API compatibility)."""
    errs = compute_error_breakdown(model, dataset, device, batch_size)
    return list(dataset.event_ids), errs.sum(axis=1).to_numpy()


def robust_scaler(benign_scores: np.ndarray) -> Tuple[float, float]:
    """Median / IQR of benign scores — insensitive to the extreme outliers that break min-max."""
    med = float(np.median(benign_scores))
    q75, q25 = np.percentile(benign_scores, [75, 25])
    return med, float(max(q75 - q25, 1e-6))


def calibrate_min_max(val_raw_scores: np.ndarray) -> Tuple[float, float]:
    return float(np.min(val_raw_scores)), float(np.max(val_raw_scores))


def apply_static_normalization(raw_scores: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    denom = max_val - min_val
    if abs(denom) < 1e-8:
        denom = 1.0
    return np.clip((raw_scores - min_val) / denom, 0.0, 1.0)


def apply_rolling_normalization(df_raw_scores: pd.DataFrame, window_size: str = "30D") -> pd.DataFrame:
    """Trailing-window (default 30 days) min-max normalisation to absorb slow drift."""
    df_sorted = df_raw_scores.sort_values(by="timestamp").copy()
    r = df_sorted.rolling(window=window_size, on="timestamp")
    roll_min = r["raw_score"].min()
    roll_max = r["raw_score"].max()
    denom = (roll_max - roll_min).replace(0.0, 1.0).fillna(1.0)
    df_sorted["normalized_score"] = ((df_sorted["raw_score"] - roll_min) / denom).fillna(0.0).clip(0.0, 1.0)
    return df_sorted
