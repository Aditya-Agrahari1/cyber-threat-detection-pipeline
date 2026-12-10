"""
Phase 3: Evaluation + Ensembling

1. Scores every event with the sequence autoencoder (per-feature reconstruction error).
2. Puts the Phase 2 and Phase 3 scores on the same scale with a robust z-score calibrated on
   *benign validation* events (the original min-max used the test set's own min/max, which leaks
   test information and is wrecked by a single outlier).
3. Picks the ensemble weight on the validation period, then reports on the untouched test period.
4. Sets the alert threshold at the 99th percentile of benign validation scores (~1% FPR budget)
   and maps scores to a 0-1 risk score where 0.5 = the alert line.

Outputs: data/processed/phase3_scores.csv, data/processed/phase3_errors.parquet,
reports/metrics/phase3.json, reports/figures/phase3_curves.png
"""

from __future__ import annotations

import os
from typing import Any, Dict

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve

from src.common.data import load_events, split_bounds
from src.common.metrics import detection_metrics, load_metrics, save_metrics
from src.phase2_baseline.train import FEATURES_PATH
from src.phase3_sequence_model.dataset import AccessLogSequenceDataset
from src.phase3_sequence_model.model import load_sequence_model
from src.phase3_sequence_model.score import apply_rolling_normalization, compute_error_breakdown, robust_scaler

ERRORS_PATH = "data/processed/phase3_errors.parquet"


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def risk_from_score(score: np.ndarray, threshold: float, center: float) -> np.ndarray:
    """Map an ensemble score to [0, 1): 0 at the benign median, 0.5 exactly at the alert threshold."""
    span = max(threshold - center, 1e-6)
    return 1.0 - np.power(0.5, np.clip(score - center, 0.0, None) / span)


def plot_curves(y: np.ndarray, curves: Dict[str, np.ndarray], path: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"Baseline (Phase 2)": "#8B949E", "Sequence AE (Phase 3)": "#D29922", "Ensemble": "#1F6FEB"}
    for name, s in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        m = detection_metrics(y, s)
        style = dict(color=colors.get(name), lw=2, ls="--" if name == "Ensemble" else "-")
        axes[0].plot(r, p, label=f"{name} (PR-AUC {m['pr_auc']:.3f})", **style)
        axes[1].plot(fpr, tpr, label=f"{name} (ROC-AUC {m['roc_auc']:.3f})", **style)
    axes[0].set(xlabel="Recall (share of attacks caught)", ylabel="Precision (share of alerts that are real)",
                title="Precision-Recall — test period")
    axes[1].plot([0, 1], [0, 1], ls="--", color="#bbb")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC — test period")
    for ax in axes:
        ax.grid(True, ls="--", alpha=0.5)
        ax.legend(loc="lower left" if ax is axes[0] else "lower right")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    config = load_config()
    torch.set_num_threads(int(config.get("torch_threads", min(4, os.cpu_count() or 1))))
    df = load_events()
    n_train, n_val = split_bounds(len(df))
    va, te = slice(n_train, n_val), slice(n_val, len(df))
    y = (df["label"] != "normal").astype(int).to_numpy()

    # ------------------------------------------------------------------ sequence model scores
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_sequence_model("models/seq_ae.pt", config, device)
    extractor = joblib.load("models/seq_ae_extractor.pkl")
    seq_len = ckpt.get("seq_length", config.get("seq_length", 32))
    print(f"Scoring all {len(df):,} events with the {ckpt.get('model_type', 'bilstm').upper()} autoencoder...")
    dataset = AccessLogSequenceDataset(df, extractor, seq_len)
    errors = compute_error_breakdown(model, dataset, device)
    seq_raw = errors.sum(axis=1).to_numpy()

    # ------------------------------------------------------------------ baseline scores (from Phase 2)
    feats = pd.read_parquet(FEATURES_PATH, columns=["event_id", "score_base_raw"])
    if not np.array_equal(feats["event_id"].to_numpy(), df["event_id"].to_numpy()):
        feats = feats.set_index("event_id").reindex(df["event_id"]).reset_index()
    base_raw = feats["score_base_raw"].to_numpy()

    # ------------------------------------------------------------------ calibrate on benign validation
    benign_val = y[va] == 0
    b_med, b_iqr = robust_scaler(base_raw[va][benign_val])
    s_med, s_iqr = robust_scaler(seq_raw[va][benign_val])
    base_z = (base_raw - b_med) / b_iqr
    seq_z = (seq_raw - s_med) / s_iqr

    grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    val_pr = {float(w): detection_metrics(y[va], w * seq_z[va] + (1 - w) * base_z[va])["pr_auc"] for w in grid}
    w_seq = max(val_pr, key=val_pr.get)
    if config.get("sequence_model_weight_override") is not None:
        w_seq = float(config["sequence_model_weight_override"])
    print(f"Ensemble weight chosen on validation: sequence={w_seq:.2f}, baseline={1 - w_seq:.2f} "
          f"(val PR-AUC {val_pr[w_seq]:.4f})")
    ens = w_seq * seq_z + (1 - w_seq) * base_z

    benign_ens = ens[va][benign_val]
    threshold = float(np.percentile(benign_ens, 99.0))
    center = float(np.median(benign_ens))
    risk = risk_from_score(ens, threshold, center)

    # ------------------------------------------------------------------ test-period evaluation
    results = {
        "Baseline (Phase 2)": detection_metrics(y[te], base_z[te], float(np.percentile(base_z[va][benign_val], 99))),
        "Sequence AE (Phase 3)": detection_metrics(y[te], seq_z[te], float(np.percentile(seq_z[va][benign_val], 99))),
        "Ensemble": detection_metrics(y[te], ens[te], threshold),
    }
    labels_te = df["label"].to_numpy()[te]
    flagged_te = ens[te] >= threshold
    per_attack = {lab: float(flagged_te[labels_te == lab].mean()) for lab in sorted(set(labels_te)) if lab != "normal"}

    print("\n" + "=" * 78)
    print("TEST PERIOD DETECTION PERFORMANCE")
    print("=" * 78)
    print(f"{'Model':<24} | {'ROC-AUC':<7} | {'PR-AUC':<7} | {'Recall@1%FPR':<12} | {'Precision':<9} | {'FPR':<6}")
    for k, m in results.items():
        print(f"{k:<24} | {m['roc_auc']:.4f}  | {m['pr_auc']:.4f}  | {m['recall_at_threshold']:.4f}       | "
              f"{m['precision_at_threshold']:.4f}    | {m['fpr_at_threshold']:.4f}")
    print("\nShare of attack events flagged in the test period, by type:")
    for k, v in per_attack.items():
        print(f"  {k:<22} {v:.3f}")

    plot_curves(y[te], {"Baseline (Phase 2)": base_z[te], "Sequence AE (Phase 3)": seq_z[te], "Ensemble": ens[te]},
                "reports/figures/phase3_curves.png")

    # ------------------------------------------------------------------ export
    roll = apply_rolling_normalization(pd.DataFrame({"timestamp": df["timestamp"].to_numpy(), "raw_score": ens}))
    scores = pd.DataFrame({
        "event_id": df["event_id"].to_numpy(),
        "score_seq": seq_z,
        "score_base": base_z,
        "score_ensemble": ens,
        "score_rolling_ensemble": roll["normalized_score"].reindex(range(len(df))).to_numpy(),
        "risk_score": risk,
        "threshold": threshold,
        "is_anomaly": ens >= threshold,
    })
    os.makedirs("data/processed", exist_ok=True)
    scores.to_csv("data/processed/phase3_scores.csv", index=False)
    errors.insert(0, "event_id", df["event_id"].to_numpy())
    errors.to_parquet(ERRORS_PATH, index=False)
    print("\nSaved phase3_scores.csv, phase3_errors.parquet and reports/figures/phase3_curves.png")

    save_metrics("phase3", {
        "ensemble_weight_sequence": w_seq,
        "validation_pr_auc_by_weight": val_pr,
        "threshold": threshold,
        "test": results,
        "test_recall_by_attack": per_attack,
        "training": load_metrics("phase3_training"),
    })
    update_readme(results, w_seq, per_attack)


def update_readme(results: Dict[str, Dict[str, float]], w_seq: float, per_attack: Dict[str, float]):
    rows = "\n".join(
        f"| {k} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['recall_at_threshold']:.4f} | {m['precision_at_threshold']:.4f} |"
        for k, m in results.items())
    attack_rows = "\n".join(f"| `{k}` | {v:.1%} |" for k, v in per_attack.items())
    content = f"""# Phase 3 — Sequence-Aware Detection Model

## Purpose
Catch attacks that only look odd *in context* — e.g. a burst of logins, or a resource that is
never touched right after another — which a one-event-at-a-time baseline can miss.

## Architecture
- BiLSTM autoencoder (primary; Transformer encoder available with `--model_type transformer`).
- Input per event: resource, auth method and OS embeddings + 6 continuous channels
  (session length, hour sin/cos, distance from home, data volume, time since previous event).
- Trained only on normal events; the anomaly score is how badly it reconstructs the latest event.

## Training Setup
- 70/15/15 chronological split, normal-only training windows of 32 events.
- Adam + gradient clipping + learning-rate decay on plateau, early stopping on validation loss.
- Batches are gathered from a precomputed window index (no per-item Python), padding is masked in the loss.

## Ensemble
Both scores are converted to robust z-scores using benign *validation* events, then blended.
The blend weight is chosen on validation PR-AUC: **sequence = {w_seq:.2f}, baseline = {1 - w_seq:.2f}**.

## Results (test period: last 15% of the timeline, never used for any choice)
| Model | ROC-AUC | PR-AUC | Recall @ 1% FPR | Precision @ 1% FPR |
|-------|---------|--------|-----------------|--------------------|
{rows}

### Share of attack events flagged (ensemble, test period)
| Attack type | Flagged |
|-------------|---------|
{attack_rows}

## Concept-Drift Handling
- `--incremental` flag fine-tunes the saved checkpoint on newer data (weekly retrain hook).
- `score_rolling_ensemble` gives a trailing-30-day min-max normalised score.
"""
    with open("src/phase3_sequence_model/README.md", "w") as f:
        f.write(content)


if __name__ == "__main__":
    main()
