"""
Phase 2: Baseline Profiling Model

Learns each entity's "normal" from the training period and scores every event for how unusual it is.
Three unsupervised detectors are trained on the same behaviour features and compared on the
validation period; the best one (by PR-AUC, the right metric for a 2%-positive problem) is kept.

- ProfileTail : per-feature tail probability under normal behaviour, summed as -log p
                (a histogram/ECDF-based outlier score; fully transparent, one term per feature)
- IForest     : Isolation Forest
- OC-SVM      : One-Class SVM (RBF), fitted on a 20k sample

Outputs
- models/baseline.pkl, models/entity_profiles.pkl, models/global_profile.pkl
- data/processed/features.parquet   (feature table reused by Phases 3, 4 and 5)
- data/processed/phase2_scores.csv
- reports/metrics/phase2.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.common.data import chronological_split, load_events, split_bounds
from src.common.features import (BASE_FEATURES, DETECTION_FEATURES, HourDensityTable,
                                 build_feature_table, build_profiles, haversine_np)
from src.common.metrics import detection_metrics, save_metrics, timer

FEATURES_PATH = "data/processed/features.parquet"


# ----------------------------------------------------------------------------------------------
# Backwards-compatible helpers (imported by the dashboard)
# ----------------------------------------------------------------------------------------------
def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in km."""
    return float(haversine_np(lat1, lon1, lat2, lon2))


def safe_json_loads(val: Any) -> Dict[str, Any]:
    """Safely parse a JSON string or return an empty dictionary."""
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            out = json.loads(val)
            return out if isinstance(out, dict) else {}
        except Exception:
            return {}
    return {}


# ----------------------------------------------------------------------------------------------
# Detectors
# ----------------------------------------------------------------------------------------------
def _log_features(X: pd.DataFrame) -> np.ndarray:
    """Compress heavy tails (distances, speeds, counts) for the geometry-based detectors."""
    return np.log1p(np.clip(X[DETECTION_FEATURES].to_numpy(np.float64), 0.0, None))


class StatisticalProfiler:
    """
    "ProfileTail" detector.

    For each behaviour feature it stores the survival curve P(X >= x) of *normal* training events
    on a 4096-point quantile grid. An event's score is  sum_f  -log P_f(X >= x_f): the rarer each
    of its feature values is under normal behaviour, the higher the score. Values beyond anything
    seen in training keep growing smoothly, so extreme attacks still rank above mild ones.
    It doubles as an explanation: each feature's term is its contribution to the score.
    """

    def __init__(self, feature_names: List[str] = DETECTION_FEATURES, grid_size: int = 4096):
        self.feature_names = list(feature_names)
        self.grid_size = grid_size
        self.grids: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    def fit(self, X_normal: pd.DataFrame) -> "StatisticalProfiler":
        for f in self.feature_names:
            vals = np.sort(X_normal[f].to_numpy(np.float64))
            n = len(vals)
            xs = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, self.grid_size + 1)))
            surv = (n - np.searchsorted(vals, xs, side="left") + 1.0) / (n + 1.0)
            q75, q25 = np.quantile(vals, [0.75, 0.25])
            scale = max(q75 - q25, float(np.std(vals)), 1e-3)
            self.grids[f] = (xs, surv, scale)
        return self

    def term_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for f in self.feature_names:
            xs, surv, scale = self.grids[f]
            x = X[f].to_numpy(np.float64)
            p = np.interp(x, xs, surv)
            beyond = x > xs[-1]
            p = np.where(beyond, surv[-1] * np.exp(-(x - xs[-1]) / scale), p)
            out[f] = -np.log(np.clip(p, 1e-300, 1.0))
        return pd.DataFrame(out, index=X.index)

    def predict_score(self, X: pd.DataFrame, df_raw: pd.DataFrame | None = None) -> np.ndarray:
        return self.term_scores(X).sum(axis=1).to_numpy()


def score_with_payload(payload: Dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Score a feature table with whichever detector was selected."""
    kind = payload["model_type"]
    if kind == "StatProfile":
        return payload["estimator"].predict_score(X)
    Z = _log_features(X)
    if payload.get("scaler") is not None:
        Z = payload["scaler"].transform(Z)
    return -payload["estimator"].score_samples(Z)


# ----------------------------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------------------------
class PipelineBaselineTrainer:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.seed = self.config.get("random_seed", 42)
        np.random.seed(self.seed)

    # Kept for API compatibility with older callers
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return chronological_split(load_events())

    def build_profiles(self, df_train: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return build_profiles(df_train)

    def extract_features(self, df: pd.DataFrame, entity_profiles: Dict[str, Any],
                         global_profile: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str]]:
        feats = build_feature_table(df, entity_profiles, global_profile).reset_index(drop=True)
        audit = np.where(feats["cold_start"] == 1, "cold_start=True", "cold_start=False").tolist()
        return feats, audit

    def run(self):
        os.makedirs("models", exist_ok=True)
        os.makedirs("data/processed", exist_ok=True)
        timings: Dict[str, float] = {}

        with timer(timings, "load_data_s"):
            df = load_events()
        n_train, n_val = split_bounds(len(df))
        df_train = df.iloc[:n_train]

        with timer(timings, "profiles_s"):
            print("Building per-entity and global population profiles (training period, normal events)...")
            entity_profiles, global_profile = build_profiles(df_train)
            hour_table = HourDensityTable(entity_profiles, global_profile)

        with timer(timings, "features_s"):
            print("Engineering profile + sliding-window behaviour features for all events...")
            X = build_feature_table(df, entity_profiles, global_profile, hour_table)

        y = (df["label"] != "normal").astype(int).to_numpy()
        tr = slice(0, n_train)
        va = slice(n_train, n_val)
        te = slice(n_val, len(df))
        normal_train = (df["label"].to_numpy()[tr] == "normal")
        X_fit = X.iloc[tr][normal_train]

        candidates: Dict[str, Dict[str, Any]] = {}

        with timer(timings, "fit_statprofile_s"):
            print("Fitting ProfileTail statistical detector...")
            stat = StatisticalProfiler().fit(X_fit)
            candidates["StatProfile"] = {"model_type": "StatProfile", "estimator": stat, "scaler": None}

        with timer(timings, "fit_iforest_s"):
            print("Fitting Isolation Forest...")
            iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=self.seed, n_jobs=-1)
            iforest.fit(_log_features(X_fit))
            candidates["IForest"] = {"model_type": "IForest", "estimator": iforest, "scaler": None}

        with timer(timings, "fit_ocsvm_s"):
            print("Fitting One-Class SVM (20k sample)...")
            scaler = StandardScaler().fit(_log_features(X_fit))
            Z = scaler.transform(_log_features(X_fit))
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(Z), min(20000, len(Z)), replace=False)
            ocsvm = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(Z[idx])
            candidates["OC-SVM"] = {"model_type": "OC-SVM", "estimator": ocsvm, "scaler": scaler}

        with timer(timings, "score_and_select_s"):
            all_scores = {k: score_with_payload(p, X) for k, p in candidates.items()}
            val_results = {k: detection_metrics(y[va], s[va]) for k, s in all_scores.items()}

        print("\n" + "=" * 62)
        print("DETECTOR COMPARISON (VALIDATION PERIOD)")
        print("=" * 62)
        print(f"{'Model':<12} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'FPR@top1%':<9} | {'P@top1%':<8}")
        for k, m in val_results.items():
            print(f"{k:<12} | {m['roc_auc']:.4f}   | {m['pr_auc']:.4f}   | {m['fpr_at_top1pct']:.4f}    | {m['precision_at_top1pct']:.4f}")

        best = max(val_results, key=lambda k: val_results[k]["pr_auc"])
        print(f"\nBest detector (validation PR-AUC): {best}")
        payload = dict(candidates[best], feature_names=DETECTION_FEATURES)
        scores = all_scores[best]

        # Operating point: 99th percentile of *benign* validation scores -> ~1% false-positive budget
        val_benign = scores[va][y[va] == 0]
        threshold = float(np.percentile(val_benign, 99.0))
        test_metrics = detection_metrics(y[te], scores[te], threshold)
        print(f"Test metrics ({best}): ROC-AUC {test_metrics['roc_auc']:.4f} | PR-AUC {test_metrics['pr_auc']:.4f} | "
              f"recall@1%FPR {test_metrics['recall_at_threshold']:.4f} | FPR {test_metrics['fpr_at_threshold']:.4f}")

        joblib.dump(payload, "models/baseline.pkl", compress=3)
        joblib.dump(entity_profiles, "models/entity_profiles.pkl", compress=3)
        joblib.dump(global_profile, "models/global_profile.pkl", compress=3)

        feat_out = X.copy()
        feat_out.insert(0, "event_id", df["event_id"].to_numpy())
        feat_out["score_base_raw"] = scores
        feat_out.reset_index(drop=True).to_parquet(FEATURES_PATH, index=False)

        pd.DataFrame({
            "event_id": df["event_id"].to_numpy(),
            "score": scores,
            "threshold": threshold,
            "is_anomaly": scores >= threshold,
            "cold_start": X["cold_start"].to_numpy().astype(bool),
        }).to_csv("data/processed/phase2_scores.csv", index=False)
        print("Saved models/baseline.pkl, entity profiles, features.parquet and phase2_scores.csv")

        save_metrics("phase2", {
            "n_events": int(len(df)),
            "validation": val_results,
            "selected_model": best,
            "test": test_metrics,
            "timings": timings,
        })
        self.update_readme(val_results, best, test_metrics)

    def update_readme(self, results: Dict[str, Dict[str, float]], best: str, test: Dict[str, float]):
        rows = "\n".join(
            f"| {k} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['fpr_at_top1pct']:.4f} | {m['precision_at_top1pct']:.4f} |"
            for k, m in results.items()
        )
        content = f"""# Phase 2 — Baseline Profiling Model

## Purpose
Learn what "normal" looks like for every user, service account and device, then score each new
event by how far it strays from that. This is the first line of detection and needs no attack labels.

## Features (all computed vectorised, ~6 s for 376k events)
- **Profile features:** distance from home location, unseen resource / device MAC / OS, unusual
  session length, unusual data volume (`bytes_zscore`), unusual hour (circular KDE).
- **Behaviour windows:** failed logins in 5 min, burst size in 5 min, distinct IPs and new resources
  in 1 h, travel speed since last login, number of accounts the same IP touched in 1 h.

## Detectors Compared (validation period)
| Model | ROC-AUC | PR-AUC | FPR@top-1% | Precision@top-1% |
|-------|---------|--------|------------|------------------|
{rows}

**Selected:** `{best}` (chosen by validation PR-AUC)

**Test period (unseen, last 15% of time):**
- ROC-AUC: **{test['roc_auc']:.4f}**
- PR-AUC: **{test['pr_auc']:.4f}**
- Recall at a 1% false-positive budget: **{test['recall_at_threshold']:.4f}** (FPR {test['fpr_at_threshold']:.4f})

## Cold-Start Policy
Entities with fewer than 5 normal training events are compared against the global population
profile and carry `cold_start = 1`.

## Artifacts
- `models/baseline.pkl`, `models/entity_profiles.pkl`, `models/global_profile.pkl`
- `data/processed/features.parquet`, `data/processed/phase2_scores.csv`
- `reports/metrics/phase2.json`
"""
        with open("src/phase2_baseline/README.md", "w") as f:
            f.write(content)


if __name__ == "__main__":
    # Import through the package path so pickled classes resolve as
    # `src.phase2_baseline.train.*` rather than `__main__.*`.
    from src.phase2_baseline.train import PipelineBaselineTrainer as _Trainer
    _Trainer().run()
