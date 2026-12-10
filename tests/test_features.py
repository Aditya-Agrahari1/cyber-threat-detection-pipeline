"""
Correctness tests for the vectorised feature code: every fast implementation is checked against a
slow, obviously-correct reference loop (the style the original project used).

Run:  python -m pytest -q
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.common.features import circular_hour_density, haversine_np, window_features
from src.phase2_baseline.train import StatisticalProfiler
from src.phase3_sequence_model.dataset import build_window_index


def haversine_ref(lat1, lon1, lat2, lon2):
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def make_events(n=600, seed=0):
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.uniform(0, 4 * 3600, n))  # 4 hours so windows overlap a lot
    df = pd.DataFrame({
        "entity_id": rng.choice(["A", "B", "C", "D"], n),
        "source_ip": rng.choice(["1.1.1.1", "2.2.2.2", "3.3.3.3", "4.4.4.4", "5.5.5.5"], n),
        "resource_accessed": rng.choice(["/a", "/b", "/c", "/d", "/e", "/f"], n),
        "session_duration": rng.choice([0, 0, 30, 60, 120], n),
        "lat": rng.uniform(-60, 60, n),
        "lon": rng.uniform(-170, 170, n),
        "ts_sec": ts,
    })
    novelty = rng.integers(0, 2, n)
    return df, novelty


def window_reference(df, novelty):
    """Plain O(n^2) loop implementation of the window features."""
    n = len(df)
    out = {k: np.zeros(n) for k in ["failed_auth_count_5min", "events_count_5min", "distinct_ip_count_1h",
                                    "new_resource_count_1h", "geo_velocity_kmh", "geo_distance_prev_km",
                                    "ip_entity_fanout_1h"]}
    for i in range(n):
        t, e, ip = df.ts_sec[i], df.entity_id[i], df.source_ip[i]
        same = (df.entity_id == e) & (df.ts_sec <= t)
        w5 = same & (df.ts_sec >= t - 300)
        w60 = same & (df.ts_sec >= t - 3600)
        out["events_count_5min"][i] = w5.sum()
        out["failed_auth_count_5min"][i] = (w5 & (df.session_duration == 0)).sum()
        out["distinct_ip_count_1h"][i] = df.source_ip[w60].nunique()
        out["new_resource_count_1h"][i] = df.resource_accessed[w60 & (novelty == 1)].nunique()
        prev = df[(df.entity_id == e) & (df.ts_sec < t)]
        if len(prev):
            p = prev.iloc[-1]
            d = haversine_ref(p.lat, p.lon, df.lat[i], df.lon[i])
            out["geo_distance_prev_km"][i] = d
            out["geo_velocity_kmh"][i] = d / ((t - p.ts_sec) / 3600.0)
        ipw = (df.source_ip == ip) & (df.ts_sec <= t) & (df.ts_sec >= t - 3600)
        out["ip_entity_fanout_1h"][i] = df.entity_id[ipw].nunique()
    return out


def test_haversine_matches_reference():
    rng = np.random.default_rng(1)
    pts = rng.uniform([-80, -179, -80, -179], [80, 179, 80, 179], size=(200, 4))
    fast = haversine_np(pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3])
    slow = np.array([haversine_ref(*p) for p in pts])
    np.testing.assert_allclose(fast, slow, rtol=1e-9, atol=1e-6)


def test_window_features_match_reference_loop():
    df, novelty = make_events()
    fast = window_features(df, novelty)
    slow = window_reference(df, novelty)
    for col, ref in slow.items():
        np.testing.assert_allclose(fast[col].to_numpy(), ref, rtol=1e-9, atol=1e-6, err_msg=col)


def test_window_index_is_last_k_events_of_same_entity():
    df, _ = make_events(200, seed=3)
    L = 8
    idx = build_window_index(df.entity_id.to_numpy(), df.ts_sec.to_numpy(), L)
    for i in range(len(df)):
        hist = np.flatnonzero((df.entity_id == df.entity_id[i]).to_numpy() & (df.ts_sec <= df.ts_sec[i]).to_numpy())[-L:]
        expected = np.r_[np.full(L - len(hist), -1), hist]
        np.testing.assert_array_equal(idx[i], expected)


def test_circular_hour_density_wraps_midnight():
    dens = circular_hour_density(np.array([23.9, 0.1, 23.95, 0.05]))
    assert dens[0] > 10 * dens[12 * 60]  # 00:00 is "near" the data, noon is not
    assert abs(dens.sum() / 60.0 - 1.0) < 1e-6


def test_profile_tail_scorer_is_monotone_and_extrapolates():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"x": rng.normal(0, 1, 5000)})
    scorer = StatisticalProfiler(["x"]).fit(train)
    test = pd.DataFrame({"x": [-1.0, 0.0, 1.0, 2.0, 4.0, 10.0, 50.0]})
    s = scorer.predict_score(test)
    assert np.all(np.diff(s) > 0), "scores must increase with rarity, including beyond the training max"


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
