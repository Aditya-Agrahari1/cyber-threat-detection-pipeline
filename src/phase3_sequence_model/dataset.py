"""
Phase 3: Dataset Preparation

Turns the event log into fixed-length per-entity sequences (the last `seq_length` events of the
same entity, left-padded) for the sequence autoencoder.

Speed-ups over the original version:
* all per-event numeric/categorical features are computed column-wise (no per-row Python),
* the window for every event is precomputed once as an integer index matrix [N, seq_len],
* batches are gathered with a single NumPy fancy-index instead of one `__getitem__` per event.
"""

from __future__ import annotations

from typing import Dict, Iterator, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.common.features import haversine_np

# Continuous channels per event (order matters: reconstruction-error columns follow it)
CONT_FEATURES = ["duration", "hour_sin", "hour_cos", "geo_dist", "bytes", "gap"]
N_CONT = len(CONT_FEATURES)
N_CAT = 3  # resource, auth method, device OS


class SequenceFeatureExtractor:
    def __init__(self):
        # 0 = padding, 1 = unknown
        self.res_vocab = {"<PAD>": 0, "<UNK>": 1}
        self.auth_vocab = {"<PAD>": 0, "<UNK>": 1}
        self.os_vocab = {"<PAD>": 0, "<UNK>": 1}
        self.entity_centroids: Dict[str, Tuple[float, float]] = {}
        self.global_centroid = (0.0, 0.0)
        self.scale: Dict[str, Tuple[float, float]] = {}

    # -- helpers ---------------------------------------------------------------------------
    def _raw_continuous(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        ts = df["timestamp"]
        hours = (ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0).to_numpy()
        cent = pd.Series(df["entity_id"].to_numpy()).map(self.entity_centroids)
        clat = np.array([c[0] if isinstance(c, tuple) else self.global_centroid[0] for c in cent])
        clon = np.array([c[1] if isinstance(c, tuple) else self.global_centroid[1] for c in cent])

        ent = pd.factorize(df["entity_id"])[0]
        t = df["ts_sec"].to_numpy(np.float64)
        order = np.lexsort((t, ent))
        gap_sorted = np.r_[7 * 86400.0, np.diff(t[order])]
        gap_sorted[np.r_[True, ent[order][1:] != ent[order][:-1]]] = 7 * 86400.0
        gap = np.empty(len(t))
        gap[order] = gap_sorted

        return {
            "duration": df["session_duration"].to_numpy(np.float64),
            "hour_sin": np.sin(2 * np.pi * hours / 24.0),
            "hour_cos": np.cos(2 * np.pi * hours / 24.0),
            "geo_dist": haversine_np(clat, clon, df["lat"], df["lon"]),
            "bytes": np.log1p(df["bytes_transferred"].to_numpy(np.float64)),
            "gap": np.log1p(np.clip(gap, 0.0, None)),
        }

    # -- API -------------------------------------------------------------------------------
    def fit(self, df_train: pd.DataFrame) -> "SequenceFeatureExtractor":
        print("Fitting vocabularies and continuous feature scaling statistics...")
        for vocab, col in ((self.res_vocab, "resource_accessed"), (self.auth_vocab, "auth_method"),
                           (self.os_vocab, "device_os")):
            for v in df_train[col].dropna().unique():
                if v and v not in vocab:
                    vocab[v] = len(vocab)

        self.global_centroid = (float(df_train["lat"].mean()), float(df_train["lon"].mean()))
        cent = df_train.groupby("entity_id")[["lat", "lon"]].mean()
        self.entity_centroids = {k: (float(a), float(b)) for k, (a, b) in cent.iterrows()}

        normal = df_train[df_train["label"] == "normal"] if "label" in df_train else df_train
        raw = self._raw_continuous(normal if len(normal) else df_train)
        for k, v in raw.items():
            if k in ("hour_sin", "hour_cos"):
                self.scale[k] = (0.0, 1.0)
            else:
                std = float(np.std(v))
                self.scale[k] = (float(np.mean(v)), std if std > 1e-4 else 1.0)
        return self

    def transform_row_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Categorical indices [N, 3] and scaled continuous features [N, 6] for every row."""
        raw = self._raw_continuous(df)
        cont = np.column_stack([(raw[k] - self.scale[k][0]) / self.scale[k][1] for k in CONT_FEATURES])
        cat = np.column_stack([
            df["resource_accessed"].map(self.res_vocab).fillna(1).to_numpy(np.int64),
            df["auth_method"].map(self.auth_vocab).fillna(1).to_numpy(np.int64),
            df["device_os"].map(self.os_vocab).fillna(1).to_numpy(np.int64),
        ])
        return cat.astype(np.int64), cont.astype(np.float32)


def build_window_index(entity_ids: np.ndarray, ts_sec: np.ndarray, seq_length: int) -> np.ndarray:
    """
    For each row i, the row indices of the last `seq_length` events of the same entity up to and
    including i (oldest first). Missing history is -1 (left padding). Shape [N, seq_length].
    """
    n = len(entity_ids)
    ent = pd.factorize(entity_ids)[0]
    order = np.lexsort((ts_sec, ent))
    g = ent[order]
    starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, n]))
    pos_in_group = np.arange(n) - group_start

    idx_sorted = np.full((n, seq_length), -1, dtype=np.int32)
    for k in range(seq_length):  # k = how many steps back
        ok = pos_in_group >= k
        src = np.arange(n)[ok] - k
        idx_sorted[np.flatnonzero(ok), seq_length - 1 - k] = order[src]
    out = np.empty_like(idx_sorted)
    out[order] = idx_sorted
    return out


class AccessLogSequenceDataset(Dataset):
    """Per-event sequence windows; use `iterate_batches` for fast batched access."""

    def __init__(self, df: pd.DataFrame, extractor: SequenceFeatureExtractor, seq_length: int = 32):
        self.seq_length = seq_length
        self.event_ids = df["event_id"].to_numpy()
        self.labels = (df["label"] != "normal").astype(int).to_numpy() if "label" in df else np.zeros(len(df), int)
        cat, cont = extractor.transform_row_features(df)
        # Append an all-zero padding row at the end; index -1 points to it.
        self.cat_feats = np.vstack([cat, np.zeros((1, cat.shape[1]), np.int64)])
        self.cont_feats = np.vstack([cont, np.zeros((1, cont.shape[1]), np.float32)])
        self.window_index = build_window_index(df["entity_id"].to_numpy(), df["ts_sec"].to_numpy(), seq_length)

    def __len__(self) -> int:
        return len(self.event_ids)

    def gather(self, rows: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        win = self.window_index[rows]
        return torch.from_numpy(self.cat_feats[win]), torch.from_numpy(self.cont_feats[win])

    def __getitem__(self, idx: int):
        cat, cont = self.gather(np.array([idx]))
        return cat[0], cont[0], self.event_ids[idx], self.labels[idx]

    def iterate_batches(self, batch_size: int, shuffle: bool = False, seed: int = 0,
                        drop_last: bool = False, max_rows: int | None = None
                        ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, np.ndarray]]:
        rows = np.arange(len(self))
        if shuffle:
            np.random.default_rng(seed).shuffle(rows)
        if max_rows is not None:
            rows = rows[:max_rows]
        stop = len(rows) - (len(rows) % batch_size if drop_last else 0)
        for s in range(0, stop, batch_size):
            r = rows[s:s + batch_size]
            cat, cont = self.gather(r)
            yield cat, cont, r
