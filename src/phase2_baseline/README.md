# Phase 2 — Baseline Profiling Model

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
| StatProfile | 0.9538 | 0.7757 | 0.0005 | 0.9470 |
| IForest | 0.8817 | 0.2119 | 0.0061 | 0.3975 |
| OC-SVM | 0.9118 | 0.6376 | 0.0018 | 0.8198 |

**Selected:** `StatProfile` (chosen by validation PR-AUC)

**Test period (unseen, last 15% of time):**
- ROC-AUC: **0.9801**
- PR-AUC: **0.8859**
- Recall at a 1% false-positive budget: **0.8603** (FPR 0.0100)

## Cold-Start Policy
Entities with fewer than 5 normal training events are compared against the global population
profile and carry `cold_start = 1`.

## Artifacts
- `models/baseline.pkl`, `models/entity_profiles.pkl`, `models/global_profile.pkl`
- `data/processed/features.parquet`, `data/processed/phase2_scores.csv`
- `reports/metrics/phase2.json`
