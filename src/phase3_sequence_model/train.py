"""
Phase 3: Model Training

Trains the sequence autoencoder (BiLSTM by default, Transformer optional) on windows made only of
*normal* training-period events, so anything it later struggles to reconstruct is unusual.
Then runs the evaluation script, which builds the ensemble with Phase 2.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.data import load_events, split_bounds
from src.common.metrics import save_metrics
from src.phase3_sequence_model.dataset import N_CONT, AccessLogSequenceDataset, SequenceFeatureExtractor
from src.phase3_sequence_model.model import build_model


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def compute_loss(outputs: Tuple[torch.Tensor, ...], cat: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
    """Joint reconstruction loss: MSE on continuous channels + cross-entropy on each categorical one.
    Padding positions are excluded from both terms."""
    pred_cont, pred_res, pred_auth, pred_os = outputs
    mask = (cat[..., 0] != 0).unsqueeze(-1).float()
    loss_cont = (((pred_cont - cont) ** 2) * mask).sum() / (mask.sum() * cont.shape[-1]).clamp(min=1.0)
    loss = loss_cont
    for j, p in enumerate((pred_res, pred_auth, pred_os)):
        loss = loss + F.cross_entropy(p.reshape(-1, p.shape[-1]), cat[..., j].reshape(-1), ignore_index=0)
    return loss


def run_epoch(model, dataset, optimizer, device, batch_size, seed=0, train=True, max_rows=None) -> float:
    model.train(train)
    total, count = 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for cat, cont, rows in dataset.iterate_batches(batch_size, shuffle=train, seed=seed, drop_last=train, max_rows=max_rows):
            cat, cont = cat.to(device), cont.to(device)
            loss = compute_loss(model(cat, cont), cat, cont)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(rows)
            count += len(rows)
    return total / max(count, 1)


def plot_curves(train_losses: List[float], val_losses: List[float], save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train loss", color="royalblue")
    plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation loss", color="orange")
    plt.xlabel("Epoch")
    plt.ylabel("Reconstruction loss")
    plt.title("Sequence autoencoder training (normal events only)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train Sequence-Aware Anomaly Detection Model")
    parser.add_argument("--model_type", type=str, default="bilstm", choices=["bilstm", "transformer"])
    parser.add_argument("--incremental", action="store_true",
                        help="Load existing checkpoint and fine-tune (rolling retrain hook)")
    parser.add_argument("--skip_eval", action="store_true", help="Do not run eval.py afterwards")
    args = parser.parse_args()

    config = load_config()
    seed = config.get("random_seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    # On hybrid laptop CPUs, a few threads beat all of them for small LSTMs
    torch.set_num_threads(int(config.get("torch_threads", min(4, os.cpu_count() or 1))))

    t_start = time.perf_counter()
    df = load_events()
    n_train, n_val = split_bounds(len(df))
    df_train, df_val = df.iloc[:n_train], df.iloc[n_train:n_val]

    extractor_path = "models/seq_ae_extractor.pkl"
    if args.incremental and os.path.exists(extractor_path):
        extractor = joblib.load(extractor_path)
    else:
        extractor = SequenceFeatureExtractor().fit(df_train)
        os.makedirs("models", exist_ok=True)
        joblib.dump(extractor, extractor_path)

    seq_len = config.get("seq_length", 32)
    batch_size = config.get("batch_size", 512)
    epochs = config.get("epochs", 20)
    lr = float(config.get("learning_rate", 0.002))
    patience = config.get("early_stopping_patience", 3)
    windows_per_epoch = config.get("train_windows_per_epoch")  # fresh random sample each epoch

    print("Preparing sequence datasets (normal events only)...")
    train_ds = AccessLogSequenceDataset(df_train[df_train["label"] == "normal"], extractor, seq_len)
    val_ds = AccessLogSequenceDataset(df_val[df_val["label"] == "normal"], extractor, seq_len)

    vocab_dims = (len(extractor.res_vocab), len(extractor.auth_vocab), len(extractor.os_vocab))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model_type, vocab_dims, config, n_cont=N_CONT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    print(f"Training {args.model_type.upper()} on {device} | {len(train_ds):,} windows | "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")

    checkpoint_path = "models/seq_ae.pt"
    best_val = float("inf")
    if args.incremental and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        if ckpt.get("model_type") == args.model_type and ckpt.get("n_cont", 4) == N_CONT:
            model.load_state_dict(ckpt["model_state_dict"])
            best_val = ckpt.get("best_val_loss", float("inf"))
            for g in optimizer.param_groups:
                g["lr"] = lr * 0.2
            print("Loaded checkpoint for incremental fine-tuning.")

    train_losses, val_losses, epoch_times = [], [], []
    bad_epochs = 0
    for epoch in range(epochs):
        t0 = time.perf_counter()
        tl = run_epoch(model, train_ds, optimizer, device, batch_size, seed=seed + epoch, train=True,
                       max_rows=windows_per_epoch)
        vl = run_epoch(model, val_ds, None, device, batch_size * 2, train=False, max_rows=40000)
        scheduler.step(vl)
        epoch_times.append(time.perf_counter() - t0)
        train_losses.append(tl)
        val_losses.append(vl)
        print(f"Epoch {epoch + 1:02d}/{epochs:02d} | train {tl:.5f} | val {vl:.5f} | {epoch_times[-1]:.1f}s")
        if vl < best_val - 1e-4:
            best_val, bad_epochs = vl, 0
            torch.save({
                "model_type": args.model_type,
                "model_state_dict": model.state_dict(),
                "vocab_dims": vocab_dims,
                "n_cont": N_CONT,
                "seq_length": seq_len,
                "best_val_loss": best_val,
            }, checkpoint_path)
            print("  --> saved best checkpoint")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping after {epoch + 1} epochs.")
                break

    plot_curves(train_losses, val_losses, "reports/figures/phase3_training_curves.png")
    save_metrics("phase3_training", {
        "model_type": args.model_type,
        "epochs_run": len(train_losses),
        "best_val_loss": best_val,
        "mean_epoch_seconds": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "train_windows": len(train_ds),
    })

    if not args.skip_eval:
        print("\nTraining complete. Running evaluation + ensembling...")
        subprocess.run([sys.executable, "-m", "src.phase3_sequence_model.eval"], check=True)


if __name__ == "__main__":
    main()
