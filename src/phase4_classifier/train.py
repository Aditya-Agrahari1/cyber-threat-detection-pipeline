"""
Phase 4: Threat Signature Classification

Takes the events flagged by the Phase 2+3 detector and names the attack type (MITRE ATT&CK-style
taxonomy) with an XGBoost multi-class model plus two deterministic, physics/rate-based overrides.
Detector false alarms are labelled `unknown` so the classifier also learns to recognise them.

Evaluation is **grouped** 5-fold cross-validation: every event of one attack campaign
(`attack_scenario_id`) stays in the same fold. A brute-force burst is hundreds of near-identical
events; letting them straddle train and validation folds (as plain K-fold does) inflates scores.
Plain stratified K-fold is still reported for comparison with the original project.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="The least populated class")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.common.data import load_events, split_bounds
from src.common.features import BASE_FEATURES, NEW_PROFILE_FEATURES, WINDOW_FEATURES
from src.common.metrics import save_metrics, timer
from src.phase2_baseline.train import FEATURES_PATH
from src.phase3_sequence_model.eval import ERRORS_PATH

IMPOSSIBLE_TRAVEL_RULE = "Rule Override: geo_velocity_kmh > 900 km/h AND geo_distance > 500 km AND > 500 km from home"
BRUTE_FORCE_RULE = "Rule Override: failed_auth_count_5min > 30"
PREDICTIONS_PATH = "data/processed/phase4_predictions.csv"


class ThreatClassifier:
    """Inference wrapper: ML class probabilities + deterministic rule overrides."""

    def __init__(self, model: Any, label_encoder: LabelEncoder, feature_names: List[str],
                 entity_profiles: Dict[str, Any], global_profile: Dict[str, Any]):
        self.model = model
        self.label_encoder = label_encoder
        self.feature_names = feature_names
        self.entity_profiles = entity_profiles
        self.global_profile = global_profile

    @staticmethod
    def check_deterministic_rules(geo_velocity_kmh: float, failed_auth_count_5min: int,
                                  geo_distance_km: float = 0.0, distance_from_home_km: float = 1e9) -> Tuple[Any, float, Any]:
        # The home-distance condition stops the rule firing on the *return* login after a trip.
        if geo_velocity_kmh > 900.0 and geo_distance_km > 500.0 and distance_from_home_km > 500.0:
            return "impossible_travel", 1.0, IMPOSSIBLE_TRAVEL_RULE
        if failed_auth_count_5min > 30:
            return "brute_force", 1.0, BRUTE_FORCE_RULE
        return None, 0.0, None

    def predict(self, feature_dict_or_df: Any) -> Tuple[str, float, List[Tuple[str, float]]]:
        if isinstance(feature_dict_or_df, dict):
            df_feat = pd.DataFrame([feature_dict_or_df])
        elif isinstance(feature_dict_or_df, pd.Series):
            df_feat = pd.DataFrame([feature_dict_or_df.to_dict()])
        else:
            df_feat = feature_dict_or_df

        def first(col, default=0.0):
            return float(df_feat[col].iloc[0]) if col in df_feat else default

        override, conf, _ = self.check_deterministic_rules(first("geo_velocity_kmh"), int(first("failed_auth_count_5min")),
                                                           first("geo_distance_prev_km"),
                                                           first("geo_distance_from_centroid_km", 1e9))
        if override is not None:
            trigger = "geo_velocity_kmh" if override == "impossible_travel" else "failed_auth_count_5min"
            return override, conf, [(trigger, 1.0), ("rule_override_trigger", 1.0)]

        X = df_feat.reindex(columns=self.feature_names, fill_value=0.0).to_numpy(np.float64)
        probs = self.model.predict_proba(X)[0]
        idx = int(np.argmax(probs))
        attack_type = str(self.label_encoder.inverse_transform([idx])[0])
        imp = getattr(self.model, "feature_importances_", np.ones(len(self.feature_names)))
        contrib = np.abs(X[0]) * imp
        top = np.argsort(contrib)[::-1][:3]
        return attack_type, float(probs[idx]), [(self.feature_names[i], float(contrib[i])) for i in top]


def make_model(seed: int, n_jobs: int = 4) -> XGBClassifier:
    # On hybrid (performance + efficiency core) CPUs, a few threads are faster than all of them.
    return XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=1, max_delta_step=1, tree_method="hist", random_state=seed,
        eval_metric="mlogloss", n_jobs=n_jobs,
    )


def apply_rules(pred: np.ndarray, frame: pd.DataFrame, le: LabelEncoder) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorised rule overrides. Returns (predictions, source labels)."""
    pred = pred.copy()
    classes = list(le.classes_)
    travel = ((frame["geo_velocity_kmh"].to_numpy() > 900.0) & (frame["geo_distance_prev_km"].to_numpy() > 500.0)
              & (frame["geo_distance_from_centroid_km"].to_numpy() > 500.0))
    brute = (frame["failed_auth_count_5min"].to_numpy() > 30) & ~travel
    source = np.full(len(frame), "XGBoost ML Classifier", dtype=object)
    if "impossible_travel" in classes:
        pred[travel] = classes.index("impossible_travel")
        source[travel] = IMPOSSIBLE_TRAVEL_RULE
    if "brute_force" in classes:
        pred[brute] = classes.index("brute_force")
        source[brute] = BRUTE_FORCE_RULE
    return pred, source


class PipelineThreatClassifierTrainer:
    FEATURE_COLS = (
        [c for c in BASE_FEATURES if c != "cold_start"]  # cold_start duplicates is_cold_start
        + NEW_PROFILE_FEATURES + WINDOW_FEATURES
        + ["rec_err_duration", "rec_err_hour_sin", "rec_err_hour_cos", "rec_err_geo_dist", "rec_err_bytes",
           "rec_err_gap", "rec_err_resource", "rec_err_auth", "rec_err_os", "score_base", "score_seq"]
    )

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.seed = self.config.get("random_seed", 42)
        self.n_jobs = int(self.config.get("xgb_threads", 4))
        np.random.seed(self.seed)

    def load_feature_frame(self) -> pd.DataFrame:
        """Join events + Phase 2 features + Phase 3 scores/errors (all stored in the same row order)."""
        df = load_events()
        feats = pd.read_parquet(FEATURES_PATH)
        errs = pd.read_parquet(ERRORS_PATH)
        scores = pd.read_csv("data/processed/phase3_scores.csv")
        ids = df["event_id"].to_numpy()
        for name, part in (("features", feats), ("errors", errs), ("scores", scores)):
            if not np.array_equal(part["event_id"].to_numpy(), ids):
                raise RuntimeError(f"Row order of {name} does not match events; re-run Phases 2 and 3.")
        out = pd.concat([
            df.reset_index(drop=True),
            feats.drop(columns=[c for c in feats.columns if c in df.columns]).reset_index(drop=True),
            errs.drop(columns=["event_id"]).reset_index(drop=True),
            scores.drop(columns=["event_id"]).reset_index(drop=True),
        ], axis=1)
        return out

    def cross_validate(self, X, y, groups, frame, le, grouped: bool) -> np.ndarray:
        if grouped:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=self.seed)
            splits = splitter.split(X, y, groups)
        else:
            splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed).split(X, y)
        oof = np.zeros(len(y), dtype=int)
        for tr, va in splits:
            clf = make_model(self.seed, self.n_jobs)
            clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            oof[va] = clf.predict(X[va])
        oof, _ = apply_rules(oof, frame, le)
        return oof

    def run(self):
        os.makedirs("models", exist_ok=True)
        os.makedirs("reports/figures", exist_ok=True)
        timings: Dict[str, float] = {}

        with timer(timings, "load_s"):
            df = self.load_feature_frame()
        n_train, n_val = split_bounds(len(df))

        flagged_mask = df["is_anomaly"].astype(bool).to_numpy()
        flag = df[flagged_mask].reset_index(drop=True)
        flag["target_class"] = np.where(flag["label"] == "normal", "unknown", flag["label"])
        print(f"Flagged events to classify: {len(flag):,} "
              f"({(flag['target_class'] != 'unknown').sum():,} real attacks, {(flag['target_class'] == 'unknown').sum():,} false alarms)")

        cols = self.FEATURE_COLS
        assert flag.columns.is_unique, "duplicate column names in the joined feature frame"
        X = flag[cols].to_numpy(np.float64)
        le = LabelEncoder()
        y = le.fit_transform(flag["target_class"])
        class_names = list(le.classes_)
        groups = np.where(flag["attack_scenario_id"].notna(), flag["attack_scenario_id"].astype(str), flag["event_id"])

        with timer(timings, "cv_grouped_s"):
            print("\n5-fold GROUPED cross-validation (whole attack campaigns held out)...")
            oof = self.cross_validate(X, y, groups, flag, le, grouped=True)
        with timer(timings, "cv_random_s"):
            print("5-fold random stratified cross-validation (original protocol, for comparison)...")
            oof_random = self.cross_validate(X, y, groups, flag, le, grouped=False)

        report = classification_report(y, oof, target_names=class_names, output_dict=True, zero_division=0)
        report_random = classification_report(y, oof_random, target_names=class_names, output_dict=True, zero_division=0)
        print("\nGrouped CV report:\n" + classification_report(y, oof, target_names=class_names, digits=3, zero_division=0))
        print(f"Macro F1 — grouped CV: {report['macro avg']['f1-score']:.4f} | random CV: {report_random['macro avg']['f1-score']:.4f}")

        # End-to-end: of ALL attack events, how many were both flagged and given the right name?
        pred_names = le.inverse_transform(oof)
        labels_all = df["label"].to_numpy()
        attacks_total = int((labels_all != "normal").sum())
        named_right = int(((flag["target_class"] != "unknown") & (pred_names == flag["target_class"])).sum())
        flag_pos = np.flatnonzero(flagged_mask)
        in_test = flag_pos >= n_val
        attacks_test = int((labels_all[n_val:] != "normal").sum())
        named_right_test = int(((flag["target_class"].to_numpy() != "unknown") & (pred_names == flag["target_class"].to_numpy()) & in_test).sum())
        end_to_end = {
            "attack_events_total": attacks_total,
            "attack_events_flagged": int((flag["target_class"] != "unknown").sum()),
            "attack_events_flagged_and_named_correctly": named_right,
            "end_to_end_rate": named_right / max(attacks_total, 1),
            "test_period_end_to_end_rate": named_right_test / max(attacks_test, 1),
            "false_alarms_flagged": int((flag["target_class"] == "unknown").sum()),
            "false_alarms_recognised_as_unknown": int(((flag["target_class"] == "unknown") & (pred_names == "unknown")).sum()),
        }
        print(f"End-to-end: {named_right:,}/{attacks_total:,} attack events caught AND correctly named "
              f"({end_to_end['end_to_end_rate']:.1%}); test period {end_to_end['test_period_end_to_end_rate']:.1%}")

        with timer(timings, "final_fit_s"):
            final = make_model(self.seed, self.n_jobs)
            final.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
            proba = final.predict_proba(X)

        _, source = apply_rules(oof, flag, le)
        flag["predicted_attack_type"] = pred_names
        flag["prediction_source"] = source
        flag["confidence"] = np.where(source == "XGBoost ML Classifier", proba[np.arange(len(oof)), oof], 1.0)
        flag["entity_type"] = flag["entity_type"].astype(str)
        export_cols = (["event_id", "timestamp", "entity_id", "entity_type", "label", "target_class",
                        "predicted_attack_type", "prediction_source", "confidence", "risk_score", "score_ensemble",
                        "source_ip", "resource_accessed", "auth_method", "session_duration", "bytes_transferred",
                        "lat", "lon", "device_os"] + [c for c in cols if c not in ("session_duration",)])
        flag[export_cols].to_csv(PREDICTIONS_PATH, index=False, float_format="%.6g")
        print(f"Saved {PREDICTIONS_PATH} ({len(flag):,} rows, includes features so the dashboard works without raw logs)")

        self.plot_confusion(y, oof, class_names)

        entity_profiles = joblib.load("models/entity_profiles.pkl")
        global_profile = joblib.load("models/global_profile.pkl")
        joblib.dump(ThreatClassifier(final, le, cols, entity_profiles, global_profile), "models/classifier.pkl", compress=3)

        # Phase 5 caches built from the previous model are now stale
        for stale in ("data/processed/phase5_features.csv", "models/shap_explainer.pkl"):
            if os.path.exists(stale):
                os.remove(stale)

        per_class = {c: {k: report[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in class_names}
        save_metrics("phase4", {
            "classes": class_names,
            "grouped_cv": {"per_class": per_class, "macro_f1": report["macro avg"]["f1-score"],
                           "accuracy": report["accuracy"], "weighted_f1": report["weighted avg"]["f1-score"]},
            "random_cv": {"macro_f1": report_random["macro avg"]["f1-score"], "accuracy": report_random["accuracy"]},
            "end_to_end": end_to_end,
            "rule_overrides": int((source != "XGBoost ML Classifier").sum()),
            "timings": timings,
        })
        self.update_readme(report, report_random, class_names, end_to_end)

    @staticmethod
    def plot_confusion(y, oof, class_names):
        cm = confusion_matrix(y, oof)
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        annot = np.array([[f"{cm_norm[i, j]:.0%}\n({cm[i, j]})" if cm[i, j] else "" for j in range(len(cm))]
                          for i in range(len(cm))])
        plt.figure(figsize=(11, 9))
        sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=class_names, yticklabels=class_names, cbar_kws={"label": "Share of true class"})
        plt.title("Threat classification — grouped 5-fold CV (row-normalised, counts in brackets)")
        plt.xlabel("Predicted class")
        plt.ylabel("True class")
        plt.tight_layout()
        plt.savefig("reports/figures/confusion_matrix.png", dpi=150)
        plt.close()

    @staticmethod
    def update_readme(report, report_random, class_names, e2e):
        n_features = len(PipelineThreatClassifierTrainer.FEATURE_COLS)
        rows = "\n".join(
            f"| `{c}` | {report[c]['precision']:.4f} | {report[c]['recall']:.4f} | {report[c]['f1-score']:.4f} | {int(report[c]['support'])} |"
            for c in class_names)
        content = f"""# Phase 4 — Anomaly Classification

## Purpose
Turn "this is unusual" into "this is a brute-force attack" so the analyst knows which playbook to run.
Detector false alarms are labelled `unknown`, so the model also learns to recognise them.

## Model
XGBoost multi-class (`hist`, 300 trees, depth 6, lr 0.05, balanced sample weights) on {n_features} features:
profile deviations, sliding-window behaviour, data volume, per-feature sequence reconstruction
errors and both detector scores. Two deterministic overrides are applied on top:

| Rule | Assigned Class |
|------|----------------|
| `geo_velocity_kmh > 900 AND geo_distance_prev_km > 500 AND geo_distance_from_centroid_km > 500` | `impossible_travel` |
| `failed_auth_count_5min > 30` (failed = zero-length session) | `brute_force` |

## Results — grouped 5-fold CV (each attack campaign kept in one fold)
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
{rows}

**Macro F1:** `{report['macro avg']['f1-score']:.4f}` (grouped) · `{report_random['macro avg']['f1-score']:.4f}` (random K-fold, original protocol)

**End-to-end:** {e2e['attack_events_flagged_and_named_correctly']:,} of {e2e['attack_events_total']:,} attack events
were both flagged by the detector and given the correct attack name (**{e2e['end_to_end_rate']:.1%}**).

## Artifacts
- `models/classifier.pkl`
- `reports/figures/confusion_matrix.png`
- `data/processed/phase4_predictions.csv` (also carries the features + risk score for the dashboard)
- `reports/metrics/phase4.json`
"""
        with open("src/phase4_classifier/README.md", "w") as f:
            f.write(content)


if __name__ == "__main__":
    from src.phase4_classifier.train import PipelineThreatClassifierTrainer as _Trainer
    _Trainer().run()
