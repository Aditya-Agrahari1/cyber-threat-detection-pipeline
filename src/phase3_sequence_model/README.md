# Phase 3 — Sequence-Aware Detection Model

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
The blend weight is chosen on validation PR-AUC: **sequence = 0.00, baseline = 1.00**.

## Results (test period: last 15% of the timeline, never used for any choice)
| Model | ROC-AUC | PR-AUC | Recall @ 1% FPR | Precision @ 1% FPR |
|-------|---------|--------|-----------------|--------------------|
| Baseline (Phase 2) | 0.9801 | 0.8859 | 0.8603 | 0.6753 |
| Sequence AE (Phase 3) | 0.9215 | 0.3380 | 0.1882 | 0.3286 |
| Ensemble | 0.9801 | 0.8859 | 0.8603 | 0.6753 |

### Share of attack events flagged (ensemble, test period)
| Attack type | Flagged |
|-------------|---------|
| `brute_force` | 100.0% |
| `device_spoofing` | 100.0% |
| `impossible_travel` | 100.0% |
| `insider_drift` | 0.0% |
| `lateral_movement` | 77.5% |
| `low_slow_exfil` | 100.0% |

## Concept-Drift Handling
- `--incremental` flag fine-tunes the saved checkpoint on newer data (weekly retrain hook).
- `score_rolling_ensemble` gives a trailing-30-day min-max normalised score.
