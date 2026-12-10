"""Shared evaluation helpers + a tiny JSON metrics store (reports/metrics/*.json)."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from typing import Dict

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

METRICS_DIR = "reports/metrics"


def detection_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float | None = None) -> Dict[str, float]:
    """
    ROC-AUC, PR-AUC (trapezoidal, same definition as the original project), and
    alert-budget metrics at the top-1% of scores. If `threshold` is given, also report
    recall / precision / false-positive-rate at that operating point.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    out = {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(auc(recall, precision)),
    }
    top1 = scores >= np.percentile(scores, 99.0)
    neg = y_true == 0
    out["fpr_at_top1pct"] = float(np.sum(top1 & neg) / max(np.sum(neg), 1))
    out["precision_at_top1pct"] = float(np.sum(top1 & ~neg) / max(np.sum(top1), 1))
    if threshold is not None:
        flag = scores >= threshold
        tp, fp = np.sum(flag & ~neg), np.sum(flag & neg)
        out["threshold"] = float(threshold)
        out["recall_at_threshold"] = float(tp / max(np.sum(~neg), 1))
        out["precision_at_threshold"] = float(tp / max(tp + fp, 1))
        out["fpr_at_threshold"] = float(fp / max(np.sum(neg), 1))
    return out


def save_metrics(name: str, payload: Dict) -> str:
    os.makedirs(METRICS_DIR, exist_ok=True)
    path = os.path.join(METRICS_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=float)
    return path


def load_metrics(name: str) -> Dict:
    path = os.path.join(METRICS_DIR, f"{name}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


@contextmanager
def timer(store: Dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = round(time.perf_counter() - t0, 2)
