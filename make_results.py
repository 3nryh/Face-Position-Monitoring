"""
One command that regenerates EVERY table and figure from the logs.

    python make_results.py

Runs, in order:
  1. analyze_results.py   -> results/            (tables + 300-dpi figures)
  2. replay_sweep.py      -> results_replay/    (threshold operating curve)
  3. benchmark_dataset.py -> results_dataset/   (UPNA detector + dx-vs-pose)
  4. benchmark_bu.py      -> results_bu/        (BU head-tracking benchmark)
  5. replay_upna.py       -> results_replay/    (episode replay + frozen->BU)
  6. turn_cues.py         -> results_cues/      (offline turn-cue AUC, UPNA + BU)
  7. dataset_manifest.py  -> results_datasets/  (summary + SHA-256 manifest)

Steps 3-6 are optional and run only if the corresponding data/frames exist; the
replay and cue steps run after both benchmarks so the frozen-threshold check sees
BU.  All steps read only from logs/ or the external data (no simulated numbers).
Exit code is non-zero if any step fails.
"""

import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=BASE)
    if result.returncode != 0:
        raise SystemExit(f"Step failed (exit {result.returncode}): {' '.join(cmd)}")


def main():
    py = sys.executable
    run([py, os.path.join(BASE, "analyze_results.py"),
         "--logs", os.path.join(BASE, "logs"), "--out", os.path.join(BASE, "results")])
    run([py, os.path.join(BASE, "replay_sweep.py"),
         "--logs", os.path.join(BASE, "logs"), "--out", os.path.join(BASE, "results_replay")])
    # Optional external head-pose benchmarks (only if the data exists).
    upna_frames = os.path.join(BASE, "results_dataset", "dataset_frames.csv")
    bu_frames = os.path.join(BASE, "results_bu", "bu_frames.csv")

    upna_dir = os.path.join(BASE, "data", "upna", "raw")
    if os.path.isdir(upna_dir):
        run([py, os.path.join(BASE, "benchmark_dataset.py"),
             "--data", upna_dir, "--out", os.path.join(BASE, "results_dataset")])
    else:
        print(f"\nDataset not found at '{upna_dir}' — skipping UPNA benchmark.")

    bu_dir = os.path.join(BASE, "data", "bu")
    if os.path.isdir(bu_dir):
        run([py, os.path.join(BASE, "benchmark_bu.py"),
             "--data", bu_dir, "--out", os.path.join(BASE, "results_bu")])
    else:
        print(f"\nDataset not found at '{bu_dir}' — skipping BU benchmark.")

    # Rule-level replay + frozen-threshold check (needs both frame CSVs, so it
    # runs AFTER both benchmarks above).
    if os.path.isfile(upna_frames):
        run([py, os.path.join(BASE, "replay_upna.py"),
             "--frames", upna_frames, "--bu-frames", bu_frames,
             "--out", os.path.join(BASE, "results_replay")])
    else:
        print(f"\nUPNA frames not found ('{upna_frames}') — skipping rule-level replay.")

    # Offline turn-cue analysis (weakness-2 procedure), per available dataset.
    if os.path.isfile(upna_frames):
        run([py, os.path.join(BASE, "turn_cues.py"),
             "--frames", upna_frames, "--dataset", "UPNA",
             "--out", os.path.join(BASE, "results_cues")])
    if os.path.isfile(bu_frames):
        run([py, os.path.join(BASE, "turn_cues.py"),
             "--frames", bu_frames, "--dataset", "BU",
             "--out", os.path.join(BASE, "results_cues")])

    # Dataset summary + SHA-256 manifest (never copies the data).
    run([py, os.path.join(BASE, "dataset_manifest.py"),
         "--data", os.path.join(BASE, "data"),
         "--out", os.path.join(BASE, "results_datasets")])

    print("\nAll tables and figures regenerated in results/, results_replay/"
          " and (if present) results_dataset/, results_bu/, results_cues/,"
          " results_datasets/.")


if __name__ == "__main__":
    main()