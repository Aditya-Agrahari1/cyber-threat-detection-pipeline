"""
Run the whole pipeline end to end and print how long each stage took.

    python run_pipeline.py                 # phases 2-5 on the existing data
    python run_pipeline.py --generate      # also regenerate the synthetic data first (phase 1)
    python run_pipeline.py --from 4        # start at phase 4 (re-use earlier outputs)
"""

import argparse
import json
import os
import subprocess
import sys
import time

STEPS = [
    (1, "Generate synthetic logs", ["-m", "src.phase1_data_gen.generate"]),
    (2, "Behaviour profiles + baseline detector", ["-m", "src.phase2_baseline.train"]),
    (3, "Sequence autoencoder (train)", ["-m", "src.phase3_sequence_model.train", "--skip_eval"]),
    (3, "Sequence autoencoder (evaluate + ensemble)", ["-m", "src.phase3_sequence_model.eval"]),
    (4, "Threat classifier", ["-m", "src.phase4_classifier.train"]),
    (5, "Explainability self-test", ["-m", "src.phase5_explainability.explain"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generate", action="store_true", help="regenerate data/raw first")
    ap.add_argument("--from", dest="start", type=int, default=2, help="first phase to run (default 2)")
    ap.add_argument("--skip-train-seq", action="store_true", help="reuse the saved sequence model checkpoint")
    args = ap.parse_args()

    start = 1 if args.generate else args.start
    timings = {}
    for phase, name, cmd in STEPS:
        if phase < start or (args.skip_train_seq and "train" in cmd[1] and phase == 3):
            continue
        print(f"\n{'=' * 70}\nPhase {phase}: {name}\n{'=' * 70}", flush=True)
        t0 = time.perf_counter()
        subprocess.run([sys.executable, *cmd], check=True)
        timings[f"phase{phase} - {name}"] = round(time.perf_counter() - t0, 1)

    print(f"\n{'=' * 70}\nStage timings (seconds)\n{'=' * 70}")
    for k, v in timings.items():
        print(f"{v:>8.1f}  {k}")
    print(f"{sum(timings.values()):>8.1f}  TOTAL")
    os.makedirs("reports/metrics", exist_ok=True)
    with open("reports/metrics/pipeline_timings.json", "w") as f:
        json.dump(timings, f, indent=2)


if __name__ == "__main__":
    main()
