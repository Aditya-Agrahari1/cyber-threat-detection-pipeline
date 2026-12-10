"""
Fast, shared event loading.

Every phase used to re-read the 125 MB CSV, re-parse ~376k JSON strings row-by-row with
`json.loads`, and re-sort the data. This module does that work once:

* nested JSON fields (lat / lon / MAC / OS / command list) are pulled out with vectorised
  regular expressions instead of a Python loop,
* the parsed table is cached as Parquet next to the processed outputs, keyed on the raw
  files' size + modification time, so later phases load it in about a second,
* the chronological 70 / 15 / 15 split lives in one place so all phases agree on it.
"""

from __future__ import annotations

import hashlib
import os
from typing import Tuple

import numpy as np
import pandas as pd

LOGS_PATH = "data/raw/logs.csv"
LABELS_PATH = "data/raw/labels.csv"
CACHE_DIR = "data/processed"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.85  # cumulative: train | val | test = 70 | 15 | 15


def _extract_number(series: pd.Series, key: str) -> np.ndarray:
    pattern = rf'"{key}"\s*:\s*(-?[0-9.]+(?:[eE][-+]?[0-9]+)?)'
    return pd.to_numeric(series.str.extract(pattern, expand=False), errors="coerce").fillna(0.0).to_numpy(np.float64)


def _extract_string(series: pd.Series, key: str) -> pd.Series:
    pattern = rf'"{key}"\s*:\s*"([^"]*)"'
    return series.str.extract(pattern, expand=False).fillna("")


def _cache_key(*paths: str) -> str:
    h = hashlib.md5()
    for p in paths:
        st = os.stat(p)
        h.update(f"{p}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:12]


def parse_events(df: pd.DataFrame) -> pd.DataFrame:
    """Add parsed helper columns (lat, lon, mac, device_os, cmd_count, ts_sec) to a raw log frame."""
    geo = df["geo_location"].astype("string").fillna("")
    dev = df["device_fingerprint"].astype("string").fillna("")
    df["lat"] = _extract_number(geo, "lat")
    df["lon"] = _extract_number(geo, "lon")
    df["mac"] = _extract_string(dev, "mac").astype(str)
    df["device_os"] = _extract_string(dev, "os").astype(str)

    cmds = df["command_sequence"]
    has_cmd = cmds.notna() & (cmds.astype(str) != "null")
    # Commands are stored as a JSON list of strings: count = number of '", "' separators + 1
    df["cmd_count"] = np.where(has_cmd, cmds.astype(str).str.count('", "') + 1, 0).astype(np.int32)

    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df["ts_sec"] = df["timestamp"].astype("int64").to_numpy() / 1e9
    return df


def load_events(use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Load logs + labels, parse nested fields, and return them sorted chronologically."""
    key = _cache_key(LOGS_PATH, LABELS_PATH)
    cache_path = os.path.join(CACHE_DIR, f"events_{key}.parquet")

    if use_cache and os.path.exists(cache_path):
        if verbose:
            print(f"Loading parsed events from cache ({cache_path})...")
        return pd.read_parquet(cache_path)

    if verbose:
        print("Loading raw logs + labels and parsing nested fields (vectorised)...")
    df_logs = pd.read_csv(LOGS_PATH)
    df_labels = pd.read_csv(LABELS_PATH)
    df = df_logs.merge(df_labels, on="event_id", how="inner")
    df = parse_events(df)
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    if use_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        for f in os.listdir(CACHE_DIR):  # drop caches of older raw files
            if f.startswith("events_") and f.endswith(".parquet"):
                os.remove(os.path.join(CACHE_DIR, f))
        df.to_parquet(cache_path, index=False)
    return df


def split_bounds(n: int) -> Tuple[int, int]:
    return int(TRAIN_FRAC * n), int(VAL_FRAC * n)


def chronological_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70% train / 15% validation / 15% test, by time (no shuffling, no look-ahead)."""
    a, b = split_bounds(len(df))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]
