"""
Vectorised feature engineering shared by the detection (Phase 2/3) and classification (Phase 4) stages.

Three families of features are produced for every event:

1. **Profile features** – how the event compares to the entity's own learned "normal"
   (distance from home location, unseen resource / device / OS, unusual session length,
   unusual data volume, unusual hour of day).
2. **Behavioural window features** – what happened around the event
   (failed logins in the last 5 min, burst size, distinct IPs and new resources in the last hour,
   travel speed since the previous login, how many different accounts the same IP touched).
3. **Raw context** – auth method one-hots, hour, weekday, cold-start and profile-decay markers.

Everything here works on whole columns at once; the only loops are small `numba`-compiled
sliding-window kernels (with a pure-Python fallback if numba is not installed).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

try:  # numba makes the sliding-window kernels ~100x faster; it is optional.
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f

EARTH_RADIUS_KM = 6371.0
COLD_START_MIN_EVENTS = 5
DECAY_HALF_LIFE_DAYS = 7.0
HOUR_GRID = 1440  # minute resolution for the hour-of-day density lookup

BASE_FEATURES = [
    "hour_of_day", "day_of_week", "is_weekend", "session_duration", "norm_session_duration",
    "geo_distance_from_centroid_km", "resource_novelty", "device_fingerprint_hash_novelty",
    "auth_password", "auth_token", "auth_certificate", "auth_biometric", "cold_start",
    "is_cold_start", "profile_decay_factor",
]
NEW_PROFILE_FEATURES = ["os_novelty", "log_bytes", "bytes_zscore", "cmd_count", "hour_surprise"]
WINDOW_FEATURES = [
    "failed_auth_count_5min", "events_count_5min", "distinct_ip_count_1h", "new_resource_count_1h",
    "geo_velocity_kmh", "geo_distance_prev_km", "ip_entity_fanout_1h", "log_secs_since_prev",
]

# Features fed to the unsupervised detectors. All are oriented so that "bigger = stranger".
DETECTION_FEATURES = [
    "geo_distance_from_centroid_km", "abs_norm_session_duration", "hour_surprise",
    "resource_novelty", "device_fingerprint_hash_novelty", "os_novelty", "abs_bytes_zscore",
    "cmd_count", "failed_auth_count_5min", "events_count_5min", "distinct_ip_count_1h",
    "new_resource_count_1h", "geo_velocity_kmh", "ip_entity_fanout_1h",
]


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------
def haversine_np(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorised great-circle distance in km (accepts scalars or arrays)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=np.float64)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arctan2(np.sqrt(a), np.sqrt(np.clip(1.0 - a, 0.0, None)))


# ----------------------------------------------------------------------------------------------
# Hour-of-day density (circular KDE evaluated once on a 1-minute grid)
# ----------------------------------------------------------------------------------------------
def circular_hour_density(hours: np.ndarray, bw_factor: float = 0.2, min_bw: float = 0.25) -> np.ndarray:
    """
    Density of `hours` on a 1440-point circular grid (integrates to 1 over 24h).

    Replaces one `scipy.stats.gaussian_kde.evaluate` call *per event* with a single FFT
    convolution *per entity*. It is also circular, so 23:55 and 00:05 count as close together,
    which the old linear KDE missed.
    """
    hours = np.asarray(hours, dtype=np.float64) % 24.0
    if len(hours) == 0:
        return np.full(HOUR_GRID, 1.0 / 24.0)
    bw = max(bw_factor * float(np.std(hours)), min_bw)
    hist = np.bincount((hours * 60).astype(int) % HOUR_GRID, minlength=HOUR_GRID).astype(np.float64)
    offs = np.minimum(np.arange(HOUR_GRID), HOUR_GRID - np.arange(HOUR_GRID)) / 60.0
    kernel = np.exp(-0.5 * (offs / bw) ** 2)
    dens = np.real(np.fft.ifft(np.fft.fft(hist) * np.fft.fft(kernel)))
    dens = np.clip(dens, 0.0, None)
    return dens / (dens.sum() / 60.0 + 1e-12)  # density per hour


# ----------------------------------------------------------------------------------------------
# Entity profiles
# ----------------------------------------------------------------------------------------------
def build_profiles(df_train: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Learn each entity's normal habits from the *normal* rows of the training period."""
    normal = df_train[df_train["label"] == "normal"]
    hours_all = (normal["timestamp"].dt.hour + normal["timestamp"].dt.minute / 60.0).to_numpy()
    log_bytes = np.log1p(normal["bytes_transferred"].to_numpy(np.float64))
    normal = normal.assign(_hour=hours_all, _log_bytes=log_bytes)

    g = normal.groupby("entity_id", sort=True)
    stats = g.agg(
        num_events=("event_id", "size"),
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        dur_mean=("session_duration", "mean"),
        dur_std=("session_duration", lambda s: float(np.std(s)) if len(s) > 1 else 10.0),
        lb_mean=("_log_bytes", "mean"),
        lb_std=("_log_bytes", lambda s: float(np.std(s)) if len(s) > 1 else 1.0),
        last_ts=("ts_sec", "max"),
    )
    centroid = stats[["lat", "lon"]].reindex(normal["entity_id"]).to_numpy()
    normal = normal.assign(_dist=haversine_np(centroid[:, 0], centroid[:, 1], normal["lat"], normal["lon"]))
    radius = normal.groupby("entity_id")["_dist"].mean()

    res_counts = normal.groupby(["entity_id", "resource_accessed"]).size().rename("n").reset_index()
    res_counts = res_counts.sort_values(["entity_id", "n", "resource_accessed"], ascending=[True, False, True])
    top_res = res_counts.groupby("entity_id").head(5).groupby("entity_id")["resource_accessed"].agg(set)
    macs = normal[normal["mac"] != ""].groupby("entity_id")["mac"].agg(set)
    oses = normal[normal["device_os"] != ""].groupby("entity_id")["device_os"].agg(set)
    hours = normal.groupby("entity_id")["_hour"].agg(list)

    entity_profiles: Dict[str, Any] = {}
    for ent, row in stats.iterrows():
        entity_profiles[ent] = {
            "num_events": int(row["num_events"]),
            "home_lat_lon": (float(row["lat"]), float(row["lon"])),
            "avg_radius": float(radius.get(ent, 10.0)),
            "typical_resources": top_res.get(ent, set()),
            "typical_devices": macs.get(ent, set()),
            "typical_os": oses.get(ent, set()),
            "session_duration_mean": float(row["dur_mean"]),
            "session_duration_std": float(row["dur_std"]),
            "log_bytes_mean": float(row["lb_mean"]),
            "log_bytes_std": float(row["lb_std"]),
            "hours": hours.get(ent, []),
            "last_timestamp_sec": float(row["last_ts"]),
        }

    global_profile = {
        "num_events": int(len(normal)),
        "home_lat_lon": (float(normal["lat"].mean()), float(normal["lon"].mean())),
        "avg_radius": 1000.0,
        "typical_resources": set(normal["resource_accessed"].value_counts().head(10).index),
        "typical_devices": set(normal.loc[normal["mac"] != "", "mac"]),
        "typical_os": set(normal.loc[normal["device_os"] != "", "device_os"]),
        "session_duration_mean": float(normal["session_duration"].mean()),
        "session_duration_std": float(np.std(normal["session_duration"])),
        "log_bytes_mean": float(log_bytes.mean()),
        "log_bytes_std": float(log_bytes.std()),
        "hours": hours_all.tolist(),
    }
    return entity_profiles, global_profile


class HourDensityTable:
    """Per-entity hour-of-day density lookup (picklable, no refit needed on load)."""

    def __init__(self, entity_profiles: Dict[str, Any], global_profile: Dict[str, Any]):
        self.index: Dict[str, int] = {}
        rows: List[np.ndarray] = []
        for ent, prof in entity_profiles.items():
            if prof.get("num_events", 0) >= COLD_START_MIN_EVENTS and len(prof.get("hours", [])) > 0:
                self.index[ent] = len(rows)
                rows.append(circular_hour_density(prof["hours"]))
        self.global_row = len(rows)
        rows.append(circular_hour_density(global_profile.get("hours", [])))
        self.table = np.vstack(rows).astype(np.float32)

    def lookup(self, entity_ids: np.ndarray, hours: np.ndarray) -> np.ndarray:
        rows = pd.Series(entity_ids).map(self.index).fillna(self.global_row).to_numpy(np.int64)
        cols = (np.asarray(hours) * 60).astype(np.int64) % HOUR_GRID
        return self.table[rows, cols]


def profile_features(df: pd.DataFrame, entity_profiles: Dict[str, Any], global_profile: Dict[str, Any],
                     hour_table: HourDensityTable | None = None) -> pd.DataFrame:
    """Compare every event to its entity profile (cold-start entities fall back to the global profile)."""
    n = len(df)
    ent = df["entity_id"].to_numpy()
    ts = df["timestamp"]
    hours = (ts.dt.hour + ts.dt.minute / 60.0).to_numpy()
    dow = ts.dt.dayofweek.to_numpy()

    warm = {k: v for k, v in entity_profiles.items() if v.get("num_events", 0) >= COLD_START_MIN_EVENTS}
    is_cold = ~pd.Series(ent).isin(warm.keys()).to_numpy()

    def lookup(key, default):
        m = pd.Series(ent).map({k: v.get(key, default) for k, v in warm.items()})
        return m.where(~is_cold, global_profile.get(key, default)).to_numpy()

    home = pd.Series(ent).map({k: v["home_lat_lon"] for k, v in warm.items()})
    g_home = global_profile["home_lat_lon"]
    home_lat = np.array([h[0] if isinstance(h, tuple) else g_home[0] for h in home])
    home_lon = np.array([h[1] if isinstance(h, tuple) else g_home[1] for h in home])

    def novelty(col: str, key: str) -> np.ndarray:
        vals = df[col].to_numpy()
        pairs = set()
        for k, v in warm.items():
            pairs.update((k, x) for x in v.get(key, ()))
        in_entity = np.fromiter(((e, x) in pairs for e, x in zip(ent, vals)), dtype=bool, count=n)
        in_global = pd.Series(vals).isin(global_profile.get(key, set())).to_numpy()
        return np.where(is_cold, ~in_global, ~in_entity).astype(np.int8)

    dur = df["session_duration"].to_numpy(np.float64)
    norm_dur = (dur - lookup("session_duration_mean", 0.0).astype(float)) / (lookup("session_duration_std", 1.0).astype(float) + 1e-5)

    log_bytes = np.log1p(df["bytes_transferred"].to_numpy(np.float64))
    bytes_z = (log_bytes - lookup("log_bytes_mean", 0.0).astype(float)) / (lookup("log_bytes_std", 1.0).astype(float) + 1e-5)

    ts_sec = df["ts_sec"].to_numpy()
    last_ts = pd.Series(ent).map({k: v.get("last_timestamp_sec") for k, v in warm.items()}).to_numpy(np.float64)
    last_ts = np.where(np.isnan(last_ts), ts_sec, last_ts)
    dt_days = np.clip((ts_sec - last_ts) / 86400.0, 0.0, None)
    decay = np.exp(-np.log(2) / DECAY_HALF_LIFE_DAYS * dt_days)

    if hour_table is None:
        hour_table = HourDensityTable(entity_profiles, global_profile)
    hour_density = hour_table.lookup(ent, hours)

    auth = df["auth_method"].to_numpy()
    out = pd.DataFrame({
        "hour_of_day": hours,
        "day_of_week": dow,
        "is_weekend": (dow >= 5).astype(np.int8),
        "session_duration": dur,
        "norm_session_duration": norm_dur,
        "geo_distance_from_centroid_km": haversine_np(home_lat, home_lon, df["lat"], df["lon"]),
        "resource_novelty": novelty("resource_accessed", "typical_resources"),
        "device_fingerprint_hash_novelty": novelty("mac", "typical_devices"),
        "auth_password": (auth == "password").astype(np.int8),
        "auth_token": (auth == "token").astype(np.int8),
        "auth_certificate": (auth == "certificate").astype(np.int8),
        "auth_biometric": (auth == "biometric").astype(np.int8),
        "cold_start": is_cold.astype(np.int8),
        "is_cold_start": is_cold.astype(np.float32),
        "profile_decay_factor": decay,
        "os_novelty": novelty("device_os", "typical_os"),
        "log_bytes": log_bytes,
        "bytes_zscore": bytes_z,
        "cmd_count": df["cmd_count"].to_numpy(np.int32),
        "hour_density": hour_density,
        "hour_surprise": -np.log(hour_density + 1e-3),
    }, index=df.index)
    return out


# ----------------------------------------------------------------------------------------------
# Sliding-window behaviour features
# ----------------------------------------------------------------------------------------------
@njit(cache=True)
def _window_kernel(group, ts, window, flag, prev_same, count_mask):
    """
    Rows must be sorted by (group, ts). For each row i, over the trailing window
    [ts_i - window, ts_i] inside the same group, returns:
      count    - number of rows
      flag_sum - number of rows with flag == 1
      distinct - number of distinct codes among rows with count_mask == 1
                 (row j is a "first occurrence in window" iff prev_same[j] < window start)
    """
    n = len(ts)
    count = np.zeros(n, np.int64)
    flag_sum = np.zeros(n, np.int64)
    distinct = np.zeros(n, np.int64)
    s = 0
    for i in range(n):
        if i == 0 or group[i] != group[i - 1]:
            s = i
        while ts[s] < ts[i] - window:
            s += 1
        count[i] = i - s + 1
        f = 0
        d = 0
        for j in range(s, i + 1):
            f += flag[j]
            if count_mask[j] == 1 and prev_same[j] < s:
                d += 1
        flag_sum[i] = f
        distinct[i] = d
    return count, flag_sum, distinct


def _prev_same(group: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Position of the previous row with the same (group, code), or -1. Input sorted by (group, ts)."""
    n = len(group)
    pos = np.arange(n)
    order = np.lexsort((pos, code, group))
    prev = np.full(n, -1, dtype=np.int64)
    same = (group[order][1:] == group[order][:-1]) & (code[order][1:] == code[order][:-1])
    prev[order[1:][same]] = order[:-1][same]
    return prev


def window_features(df: pd.DataFrame, resource_novelty: np.ndarray) -> pd.DataFrame:
    """Sliding-window aggregates per entity and per source IP (vectorised + numba)."""
    n = len(df)
    ent_code = pd.factorize(df["entity_id"])[0].astype(np.int64)
    ts = df["ts_sec"].to_numpy(np.float64)
    order = np.lexsort((ts, ent_code))  # sort by entity, then time
    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n)

    g = ent_code[order]
    t = ts[order]
    failed = (df["session_duration"].to_numpy()[order] == 0).astype(np.int64)
    ones = np.ones(n, dtype=np.int64)
    zeros = np.zeros(n, dtype=np.int64)
    no_prev = np.full(n, -1, dtype=np.int64)

    # 5-minute window: failed logins and burst size
    cnt5, fail5, _ = _window_kernel(g, t, 300.0, failed, no_prev, zeros)

    # 1-hour window: distinct IPs, distinct *novel* resources
    ip_code = pd.factorize(df["source_ip"])[0].astype(np.int64)[order]
    _, _, dip = _window_kernel(g, t, 3600.0, zeros, _prev_same(g, ip_code), ones)
    res_code = pd.factorize(df["resource_accessed"])[0].astype(np.int64)[order]
    novel = np.asarray(resource_novelty, dtype=np.int64)[order]
    # Give non-novel rows unique codes so "previous occurrence" only links novel rows together
    res_code = np.where(novel == 1, res_code, res_code.max() + 1 + np.arange(n))
    _, _, dres = _window_kernel(g, t, 3600.0, zeros, _prev_same(g, res_code), novel)

    # Travel speed and gap since the previous event of the same entity
    lat = df["lat"].to_numpy()[order]
    lon = df["lon"].to_numpy()[order]
    same_prev = np.r_[False, g[1:] == g[:-1]]
    dist = np.zeros(n)
    dist[1:] = haversine_np(lat[:-1], lon[:-1], lat[1:], lon[1:])
    gap = np.zeros(n)
    gap[1:] = t[1:] - t[:-1]
    dist = np.where(same_prev, dist, 0.0)
    gap = np.where(same_prev, gap, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vel = np.where(gap > 0, dist / (gap / 3600.0), 0.0)
    log_gap = np.where(same_prev, np.log1p(gap), np.log1p(7 * 86400.0))

    # Per source IP: how many *different* accounts this IP touched in the last hour (credential stuffing)
    ip_all = pd.factorize(df["source_ip"])[0].astype(np.int64)
    order_ip = np.lexsort((ts, ip_all))
    gi = ip_all[order_ip]
    _, _, fan = _window_kernel(gi, ts[order_ip], 3600.0, zeros, _prev_same(gi, ent_code[order_ip]), ones)
    fanout = np.empty(n, dtype=np.int64)
    fanout[order_ip] = fan

    out = pd.DataFrame({
        "failed_auth_count_5min": fail5[inv],
        "events_count_5min": cnt5[inv],
        "distinct_ip_count_1h": dip[inv],
        "new_resource_count_1h": dres[inv],
        "geo_velocity_kmh": vel[inv],
        "geo_distance_prev_km": dist[inv],
        "ip_entity_fanout_1h": fanout,
        "log_secs_since_prev": log_gap[inv],
    }, index=df.index)
    return out


def build_feature_table(df: pd.DataFrame, entity_profiles: Dict[str, Any], global_profile: Dict[str, Any],
                        hour_table: HourDensityTable | None = None) -> pd.DataFrame:
    """All engineered features for every row of `df` (same index)."""
    prof = profile_features(df, entity_profiles, global_profile, hour_table)
    win = window_features(df, prof["resource_novelty"].to_numpy())
    feats = pd.concat([prof, win], axis=1)
    feats["abs_norm_session_duration"] = np.abs(feats["norm_session_duration"])
    feats["abs_bytes_zscore"] = np.abs(feats["bytes_zscore"])
    return feats
