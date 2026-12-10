# Phase 4 — Anomaly Classification

## Purpose
Turn "this is unusual" into "this is a brute-force attack" so the analyst knows which playbook to run.
Detector false alarms are labelled `unknown`, so the model also learns to recognise them.

## Model
XGBoost multi-class (`hist`, 300 trees, depth 6, lr 0.05, balanced sample weights) on 38 features:
profile deviations, sliding-window behaviour, data volume, per-feature sequence reconstruction
errors and both detector scores. Two deterministic overrides are applied on top:

| Rule | Assigned Class |
|------|----------------|
| `geo_velocity_kmh > 900 AND geo_distance_prev_km > 500 AND geo_distance_from_centroid_km > 500` | `impossible_travel` |
| `failed_auth_count_5min > 30` (failed = zero-length session) | `brute_force` |

## Results — grouped 5-fold CV (each attack campaign kept in one fold)
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| `brute_force` | 1.0000 | 0.9987 | 0.9993 | 1506 |
| `credential_stuffing` | 1.0000 | 0.9991 | 0.9996 | 1130 |
| `device_spoofing` | 0.9987 | 1.0000 | 0.9993 | 754 |
| `impossible_travel` | 1.0000 | 1.0000 | 1.0000 | 1130 |
| `insider_drift` | 0.5000 | 0.5000 | 0.5000 | 4 |
| `lateral_movement` | 0.9977 | 0.9965 | 0.9971 | 858 |
| `low_slow_exfil` | 0.9991 | 1.0000 | 0.9996 | 1130 |
| `unknown` | 0.9980 | 0.9985 | 0.9983 | 3447 |

**Macro F1:** `0.9366` (grouped) · `0.9574` (random K-fold, original protocol)

**End-to-end:** 6,504 of 7,533 attack events
were both flagged by the detector and given the correct attack name (**86.3%**).

## Artifacts
- `models/classifier.pkl`
- `reports/figures/confusion_matrix.png`
- `data/processed/phase4_predictions.csv` (also carries the features + risk score for the dashboard)
- `reports/metrics/phase4.json`
