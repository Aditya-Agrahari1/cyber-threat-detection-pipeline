# AI-Powered Cyber Threat Detection & Explainability Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/Framework-XGBoost-red.svg)](https://xgboost.ai/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)

A personal project: an end-to-end system that reads login and access logs, spots suspicious activity,
names the type of attack, explains *why* in plain English, and shows everything in a dashboard for a
security analyst.

📄 **[Project report (PDF, 3 pages)](docs/Project_Report.pdf)**: method, results, figures and limitations in a short paper-style write-up.

---

## In plain English

Every time someone logs in or opens a file at a company, a log line is written: who, when, from
where, on which device, and how much data moved. Out of hundreds of thousands of these lines, only a
tiny fraction (here 2%) are attacks. This project:

1. **Learns everyone's normal habits.** Usual working hours, home location, devices, files and data volumes.
2. **Flags anything that breaks those habits.** For example, a login from 2,000 km away ten minutes after
   the last one, or 150 failed password attempts in five minutes.
3. **Names the attack.** Brute force, credential stuffing, impossible travel, data exfiltration, and so on.
4. **Explains the decision** in sentences an analyst can act on. Example: *"The same source IP tried 96
   different accounts within 1 hour."*
5. **Shows it all in a dashboard** with a ranked alert queue, maps, entity timelines and a feedback button.

The data is synthetic: 376,725 events from 1,000 users, service accounts and devices over 60 days,
with seven attack types injected. Real security logs are private, so a realistic simulator is the
standard way to build and measure a system like this.

---

## Results at a glance (v2)

All numbers are measured on data the models never saw during training. The "test period" is the
last 15% of the timeline.

| What it means | Before (v1) | **Now (v2)** |
| :--- | :---: | :---: |
| Attack events that are **caught *and* correctly named**, end to end | 48.9% | **86.3%** |
| Detection quality, PR-AUC on the test period (1.0 = perfect) | 0.394 | **0.886** |
| Detection quality, ROC-AUC on the test period | 0.925 | **0.980** |
| Of the 1% most suspicious events, how many are real attacks | 53% | **100%** |
| Attack events caught while keeping false alarms at 1% (test period) | n/a | **86%** |
| Attack types caught 100% of the time (out of 7) | 1 | **5** |
| Classifier accuracy on flagged events | 98.0% | **99.9%** |
| Full pipeline runtime (phases 2–4, excluding neural-net training) | ~19 min | **~3.5 min** |

> **How to read PR-AUC:** with only 2% attacks, a model that guesses randomly scores 0.02.
> Going from 0.39 to 0.89 means the system went from "finds attacks but buries them in noise" to
> "the top of the alert queue is almost entirely real attacks".

---

## ✅ What's improved in v2

Each item has a plain-English summary first, with the technical detail after the arrow.

### 🎯 Accuracy

1. **The system now looks at data volume, shared IPs, failed-login bursts, new operating systems,
   admin commands and timing between events.** → v1 never used `bytes_transferred` or
   `command_sequence`. New features: `bytes_zscore`, `ip_entity_fanout_1h`,
   `failed_auth_count_5min`, `events_count_5min`, `os_novelty`, `cmd_count`, `log_secs_since_prev`.
   This alone moved brute-force detection from 26% to 100%, device spoofing from 14% to 100%, and
   lateral movement from 22% to 76%.
2. **A new, more principled "how unusual is this?" score.** → v1 added five sub-scores with
   hand-picked weights. The new **ProfileTail** detector learns, for each feature, how often normal
   events reach a given value, and sums `-log(probability)`. Rare-on-several-counts events rank
   highest. Every term is one feature's contribution, so it explains itself.
3. **Working hours now wrap around midnight.** → The hour-of-day model is a circular KDE, so 23:55
   and 00:05 count as close. It is evaluated once per entity on a 1-minute grid instead of once per
   event.
4. **The best detector is chosen by the right metric.** → Selection uses PR-AUC instead of ROC-AUC,
   because ROC-AUC looks flattering when 98% of the data is normal.
5. **The sequence model got better inputs and cleaner training.** → Added data-volume and
   time-gap channels, padding is masked out of the loss, plus gradient clipping and learning-rate
   decay. Standalone test PR-AUC went from 0.183 to 0.338 and ROC-AUC from 0.594 to 0.922.
6. **The two detectors are combined fairly.** → Scores are put on one scale with a robust z-score
   fitted on *benign validation* events, and the blend weight is picked on validation. v1 rescaled
   using the test set's own min and max, which leaks test information.
7. **Smarter "impossible travel" rule.** → It now also requires the login to be >500 km from the
   user's home. This stops the rule firing on the user's normal login back home after a trip.
   Impossible-travel precision went from 0.92 to 1.00.
8. **Fixed the definition of a failed login.** → v1 counted *every* password login as a failure.
   A failure is now a zero-length session.

### 🧪 Honest evaluation

9. **Stricter test of the classifier.** → v1 used random 5-fold cross-validation, so events from
   the *same* attack campaign (e.g. one 300-event brute-force burst) landed on both sides of the
   split. v2 uses **grouped** cross-validation by `attack_scenario_id`. The old protocol is still
   reported for comparison.
10. **New end-to-end metric.** → "Of all attacks, how many were caught *and* correctly named". The
    classifier's F1 alone ignores attacks the detector never flagged.
11. **Every number is reproducible.** → Each phase writes `reports/metrics/*.json` and regenerates
    its own README section. Some figures in the v1 README (for example the class support counts)
    did not match the data. All numbers here come from those JSON files.

### ⚡ Speed (same laptop, Intel i5-1240P, CPU only)

| Stage | v1 | **v2** | Speed-up |
| :--- | ---: | ---: | :---: |
| Phase 2: profiles + baseline detector | 146 s | **30 s** | 4.9× |
| Phase 3: score all events + ensemble | 661 s | **140 s** | 4.7× |
| Phase 4: threat classifier (v2 runs CV twice) | 325 s | **38 s** | 8.6× |
| Phase 5: explanation engine start-up | built a 325 MB cache | **6 s**, no cache | — |

12. **Logs are parsed once and cached.** → Nested JSON fields are extracted with vectorised regex
    instead of 376k `json.loads` calls, and the result is cached as Parquet for later phases.
13. **No more per-row Python loops.** → Features are computed column-wise, at about 85,000 events
    per second. Sliding windows use
    small `numba` kernels, which are verified against a slow reference loop in `tests/`.
14. **Sequence batches are gathered in one step.** → Each event's 32-event window is a precomputed
    index matrix, so a batch is one NumPy fancy-index instead of 512 `__getitem__` calls.
15. **No repeated work between phases.** → Phase 3 saves the per-feature reconstruction errors, so
    Phase 4 doesn't re-run the network. Phase 4 exports features, so Phase 5 needs no 325 MB cache.
16. **Thread counts tuned for laptop CPUs.** → Hybrid CPUs (performance + efficiency cores) run
    small models faster on 4 threads than on all 16. XGBoost fits went from 6.1 s to 2.5 s.

### 🖥️ Dashboard

17. **Real risk scores in the deployed app.** → The cloud build showed every alert as risk 0.85 and
    guessed the entity type from the last digit of its ID. Predictions now carry a calibrated
    `risk_score` (0.5 = alert line, 1.0 = extreme) and the real entity type.
18. **Explanations work without raw logs.** → The predictions file now includes each event's
    feature vector, so cloud explanations are no longer computed on all-zero features.
19. **No made-up KPIs.** → "1,250 events/sec" and "FPR 0.54%" were hard-coded. They are replaced
    by measured values from `reports/metrics`.
20. **Readable one-line reasons for every attack type.** → Previously only travel and brute force
    had one.
21. **SHAP explanations work with current XGBoost.** → `shap` 0.49 cannot read XGBoost 3 models,
    so v1 silently fell back to crude importances. v2 falls back to XGBoost's built-in exact TreeSHAP.

### 🧰 Engineering

22. **One-command run**: `python run_pipeline.py` prints per-stage timings.
23. **Tests**: `pytest` checks the fast code against slow reference implementations.
24. **Cleaner model files**: pickled classes resolve by module path, so models load anywhere without
    the old `__main__` workaround. `requirements.txt` drops unused packages (`lightgbm`, `networkx`).

---

## How it works

```
  Access logs ──▶ ① Learn normal ──▶ ② Score how unusual ──▶ ③ Sequence check ──▶ ④ Name the attack ──▶ ⑤ Explain ──▶ ⑥ Dashboard
  (376k events)    per-entity         ProfileTail detector     BiLSTM autoencoder     XGBoost + 2 rules      TreeSHAP +       Streamlit
                   habit profiles     on 14 behaviour          on 32-event windows    on 38 features         plain-English    triage UI
                                      features                                                               narratives
```

| Phase | Plain English | Technical |
| :--- | :--- | :--- |
| 1. Data | Simulates a company's logins, with attacks mixed in | 1,000 entities × 60 days, 7 attack types, 2% attacks |
| 2. Baseline | Learns habits and scores how odd each event is | Per-entity profiles + ProfileTail / IsolationForest / OC-SVM, best by validation PR-AUC |
| 3. Sequence | Checks whether an event fits the person's recent pattern | BiLSTM autoencoder, per-feature reconstruction error, validation-tuned ensemble |
| 4. Classify | Names the attack | XGBoost (8 classes incl. `unknown`), grouped CV, physics/rate rules |
| 5. Explain | Writes the top 3 reasons in plain English | TreeSHAP + sequence errors → narrative templates |
| 6. Dashboard | Analyst workspace | Alert queue, investigation view, entity profile, live feed, feedback log |

---

## Detailed results

### Detection (test period)

| Detector | ROC-AUC | PR-AUC | Catches (at 1% false alarms) | Alerts that are real |
| :--- | :---: | :---: | :---: | :---: |
| v1 best (StatProfile + BiLSTM ensemble) | 0.925 | 0.394 | — | — |
| **v2 ProfileTail (selected)** | **0.980** | **0.886** | **86.0%** | **67.5%** |
| v2 BiLSTM autoencoder alone | 0.922 | 0.338 | 18.8% | 32.9% |

On validation, ProfileTail (PR-AUC 0.776) beat One-Class SVM (0.638) and Isolation Forest (0.212).

**Share of each attack type flagged**, across the whole timeline:

| Attack type | v1 | **v2** |
| :--- | :---: | :---: |
| Brute force | 26% | **100%** |
| Credential stuffing | 85% | **100%** |
| Device spoofing | 14% | **100%** |
| Impossible travel | 100% | **100%** |
| Low-and-slow exfiltration | 67% | **100%** |
| Lateral movement | 22% | **76%** |
| Insider drift | 16% | 0.5% |

![Detection curves](reports/figures/phase3_curves.png)

### Classification (flagged events, grouped 5-fold CV)

| Class | Precision | Recall | F1 | Events |
| :--- | :---: | :---: | :---: | :---: |
| Brute force | 1.000 | 0.999 | **0.999** | 1,506 |
| Credential stuffing | 1.000 | 0.999 | **1.000** | 1,130 |
| Device spoofing | 0.999 | 1.000 | **0.999** | 754 |
| Impossible travel | 1.000 | 1.000 | **1.000** | 1,130 |
| Lateral movement | 0.998 | 0.997 | **0.997** | 858 |
| Low-and-slow exfiltration | 0.999 | 1.000 | **1.000** | 1,130 |
| Insider drift | 0.500 | 0.500 | 0.500 | 4 |
| `unknown` (detector false alarm) | 0.998 | 0.999 | **0.998** | 3,447 |

- **Accuracy:** 99.9% (v1: 98.0%).
- **Macro F1:** 0.937 with grouped CV, or 0.957 with v1's random-split protocol (v1: 0.95). Macro F1
  weights every class equally, so the 4 insider-drift events pull it down. The other six attack types
  average **0.999**.
- 3,442 of the 3,447 detector false alarms are correctly recognised as `unknown`, so they can be
  deprioritised automatically.

![Confusion matrix](reports/figures/confusion_matrix.png)

### Known limitations

- **Insider drift is still largely missed.** It is designed to look legitimate: same device, home
  IP and normal hours, with only a slow drift to new files. v1 flagged 16% of it. v2's detector is
  sharper on everything else and flags 0.5%, so this is a real trade-off. Catching it properly needs
  longer-horizon features (e.g. weekly resource-set growth), which is the natural next step.
- **Lateral movement:** 76% is caught. The misses are mostly the first one or two steps of each
  burst (34% and 58% caught), before the "new resources in the last hour" signal builds up. From the
  third step on, about 90% are caught.
- **The sequence model doesn't add detection power yet.** It improved a lot on its own, but the
  validation-tuned blend gives it weight 0 because the profile detector already covers what it sees.
  It still contributes per-feature errors to the classifier and the explanations.
- **Synthetic data.** The attack patterns are realistic but simplified. Real logs would be noisier.

---

## Example explanation

`python -m src.phase5_explainability.explain --event-id <EVENT_ID>` returns a card like this. It is
real output from this pipeline, trimmed:

```json
{
  "risk_score": 1.0,
  "attack_type": "impossible_travel",
  "cold_start": false,
  "reasons": [
    {"feature": "geo_velocity_kmh", "value": 9927.7,
     "narrative": "Travel velocity of 9927.7 km/h between consecutive logins exceeds physical speed limits (>900 km/h)"},
    {"feature": "geo_distance_prev_km", "value": 2113.2,
     "narrative": "Physical distance of 2113.2 km from previous login location exceeds physical movement threshold (>500 km)"},
    {"feature": "geo_distance_from_centroid_km", "value": 2113.3,
     "narrative": "Login location is 2113.3 km away from historical entity centroid"}
  ]
}
```

---

## Quickstart

```bash
git clone https://github.com/Aditya-Agrahari1/cyber-threat-detection-pipeline.git
cd cyber-threat-detection-pipeline
pip install -r requirements.txt

# Run everything (add --generate to rebuild the synthetic data first)
python run_pipeline.py --generate

# Open the dashboard
streamlit run src/phase6_dashboard/app.py

# Run the tests
python -m pytest -q
```

Useful options:

```bash
python run_pipeline.py --from 4            # re-run only the classifier + explanations
python run_pipeline.py --skip-train-seq    # reuse the trained sequence model (training takes ~16 min on a laptop CPU)
python -m src.phase3_sequence_model.train --model_type transformer   # try the Transformer variant
```

Settings such as sequence length, epochs and thread counts live in [config.yaml](config.yaml).

---

## Project structure

```
src/
├── common/                 # shared: fast loading + Parquet cache, vectorised features, metrics
├── phase1_data_gen/        # synthetic log generator + attack injector + data validator
├── phase2_baseline/        # entity profiles, ProfileTail / IForest / OC-SVM detectors
├── phase3_sequence_model/  # BiLSTM / Transformer autoencoder, scoring, ensemble
├── phase4_classifier/      # XGBoost threat classifier + deterministic rules
├── phase5_explainability/  # TreeSHAP + plain-English explanation cards
└── phase6_dashboard/       # Streamlit analyst dashboard
tests/                      # correctness tests for the vectorised code
reports/metrics/            # machine-readable results of the last run
reports/figures/            # curves and confusion matrix
run_pipeline.py             # one-command runner with timings
```

<details>
<summary><b>Design notes (for the technically curious)</b></summary>

**Why unsupervised first, supervised second?** New attack types have no labels. The detectors
(Phases 2–3) learn only from normal behaviour, so anything unusual gets flagged. The classifier
(Phase 4) then only has to sort flagged events into playbooks, and it includes an `unknown` class
for the detector's false alarms.

**Alert threshold.** Events above the 99th percentile of *benign validation* scores are flagged,
which gives a ~1% false-positive budget (1.00% measured on the test period). The dashboard's
`risk_score` is 0.5 exactly at that line and approaches 1.0 for extreme events.

**Cold start.** Entities with fewer than 5 normal training events are compared against the global
population profile and carry `is_cold_start = 1`, which the dashboard shows.

**Concept drift.** `profile_decay_factor = exp(-ln2 / 7 · days since profile last updated)`
(7-day half-life) marks stale profiles. The sequence model has an `--incremental` fine-tuning hook,
and a trailing-30-day normalised score is exported.

**Deterministic rules.**
- `impossible_travel` if speed > 900 km/h **and** jump > 500 km **and** > 500 km from home.
- `brute_force` if more than 30 failed logins (zero-length sessions) in 5 minutes.

</details>

---

## License

MIT
