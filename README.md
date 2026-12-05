# Face-Position Monitoring for Webcam Exam Supervision

A zero-training, no-retention webcam prototype: a pretrained OpenCV DNN face
detector plus a calibrated horizontal-displacement rule. It measures which
candidate behaviours the rule flags and which it misses. **No frames, video or
identity data are stored** — logs contain timestamps and numbers only.

## 1. Folder layout
```
Face-Position-Monitoring/
├── face_detector.py        # prototype + eval protocol + log-only recording mode
├── replay_sweep.py         # offline replay + threshold (tau / fraction) sweep
├── replay_upna.py          # rule-level replay on UPNA ground truth (LOOCV)
├── benchmark_bu.py         # Boston University head-tracking benchmark
├── turn_cues.py            # offline turn-cue AUC analysis (UPNA + BU)
├── dataset_manifest.py     # dataset summary + SHA-256 manifest (no data copied)
├── analyze_results.py      # turns logs into tables + 300-dpi figures
├── make_results.py         # ONE command: regenerate every table and figure
├── requirements.txt        # pinned exact versions
├── tests/                  # unit tests on synthetic data (pytest)
├── models/                 # deploy.prototxt + res10_300x300_ssd_iter_140000.caffemodel
├── logs/                   # eval + raw recording logs (author-only; created automatically)
├── results/ , results_replay/ , results_dataset/ , results_bu/ ,
│   results_cues/ , results_datasets/
├── LICENSE , CITATION.cff , .zenodo.json , CHANGELOG.md
```

## 2. Install (Windows, Python 3.11)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Download the face-detector model
Put these two files in `models/` (official OpenCV sample files):
- `deploy.prototxt` -> https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt
- `res10_300x300_ssd_iter_140000.caffemodel` -> https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel

Optional quantised model (`--quantized`): `opencv_face_detector_uint8.pb` and `opencv_face_detector.pbtxt`.

## 4. Run the demonstration exam (normal use)
```
python face_detector.py
```
Open http://127.0.0.1:5000. Opening the page starts monitoring automatically; a
small video frame appears in the centre and runs the guided calibration (position
& hold, a short movement check, then verify). Use `--classic-calibration` for the
plain 5 s "Hold..." calibration instead. Moving sideways beyond tolerance (fixed
30 px, or a fraction of face width with `--tolerance-mode normalised`) or leaving
the view gives a warning; the 3rd warning locks the exam.

**Authentication.** There are no default tokens. Set `INVIGILATOR_TOKEN` and
`CANDIDATE_TOKEN` in the environment, or random ones are generated and printed at
launch. The **invigilator** token is required for `/stop` and `/reset` and is
never sent to the candidate's browser. The **candidate** token is embedded in the
served page and only works on `/candidate-end` (submit / tab close), so a
candidate cannot use it to stop or reset the session, and cannot read the
invigilator token from the page. A candidate who controls the machine can still
kill the process, so this is a deterrent, not tamper-proofing.

## 5. Evaluation (produces the paper's Results)
The live demonstration is **single-author** (the author is the only participant;
earlier friends' sessions were removed and the author's ID is the neutral
`author`). One run per condition:
```
python face_detector.py --eval author --lighting normal --seating desk
python face_detector.py --eval author --lighting dim    --seating desk
python face_detector.py --eval author --tolerance-mode normalised --tolerance-frac 0.10
```
Each run is ~3 minutes (7 conditions x 3 repeats, random order seeded by the
participant ID). Only timestamps and numbers go to `logs/`. With one participant
the analysis reports **counts only** (trials with / without a warning) and
suppresses Wilson intervals, error bars and the participant bootstrap — a
proportion from one person has no population to generalise to.

### 5a. Log-only recording mode (do this first)
Records raw per-frame data and applies **no** warnings, smoothing, debounce or
blind period, so any threshold can be replayed offline on identical behaviour:
```
python face_detector.py --eval author --record --lighting normal --seating desk
```
Each frame row stores `raw_dx`, raw box (`box_x1..box_y2`), `face_w`,
`confidence`, `proc_ms` (detector inference) and `e2e_ms` (capture->decision).

### 5b. Replay & threshold sweep
Re-applies the live logic (3-frame smoothing, 8-frame absent debounce, 3 s blind
period, warning limit) and sweeps fixed tau and the width fraction:
```
python replay_sweep.py --logs logs --out results_replay
```
Writes `sweep_overall.csv`, `sweep_by_condition.csv`,
`sweep_by_participant.csv` and `fig_threshold_curve.png` (detection vs false
warnings per condition and per participant).

## 6. Regenerate everything from the logs
```
python make_results.py
```
Runs, in order: `analyze_results.py` (`results/`), `replay_sweep.py`
(`results_replay/`), and — if the data exists — `benchmark_dataset.py`
(`results_dataset/`), `benchmark_bu.py` (`results_bu/`), `replay_upna.py`
(UPNA rule-level replay + frozen→BU in `results_replay/`), `turn_cues.py`
(`results_cues/`, UPNA + BU), and `dataset_manifest.py` (`results_datasets/`).
Steps 3-7 are skipped gracefully when the corresponding `data/` is absent.

## 7. Tests
```
python -m pytest tests/ -v
```
Unit tests on synthetic data: `classify_deviation` (both modes), the Wilson
function, trial building, the replay logic, the calibration state machine, the
auth split, the oriented turn cue, episode scoring, subsampled-frame refusal and
mixed-unit video typing.

## 8. Reproducibility
- `requirements.txt` pins exact versions.
- Model SHA-256 checksums are written to the log at session start (`model` event).
- The real CPU model name is logged (not just the platform family/model number).
- The RNG seed (participant ID) is recorded in every log row (`seed` column).
- End-to-end latency (capture->decision, `e2e_ms`) is logged separately from
  detector inference (`proc_ms`); both appear in the latency histogram.

## 9. Notes
- Needs a desktop session (OpenCV `imshow`). macOS blocks `imshow` from
  background threads; use Windows/Linux.
- Server listens on 127.0.0.1 only, debug off.
- Close other apps that use the camera (Zoom, Teams).
- To archive on Zenodo for a DOI: push the repository to GitHub, enable the
  Zenodo integration, and create a release. `.zenodo.json` supplies the
  metadata; `CITATION.cff` provides the citation (software + both datasets).

## 10. Optional: injectable frame source
`MonitoringSession(..., frame_source=obj)` accepts any object with
`read()/grab()/release()/isOpened()`, so a recorded sequence can be pushed
through the live code path for replay.

## 11. Dropped
The classic-vs-guided calibration ablation is intentionally omitted: it needs
separate sessions and adds little.

## 11a. External head-pose benchmarks (research-only, never committed)
Two research-only datasets can be added under `data/`; only aggregate tables and
figures are published, and `dataset_manifest.py` records their SHA-256 so a
result can be traced to exact files without shipping the data.

- **UPNA** (`data/upna/raw/`) — `benchmark_dataset.py` + `replay_upna.py`.
  Ground-truth columns are `Tx Ty Tz Roll Yaw Pitch` (mm, degrees). The readme
  documents only the `user_NN_video_NN` filename convention, so videos are typed
  by dominant motion axis and the typing is written to `table_video_types.csv`.
- **Boston University head tracking** (`data/bu/`) — `benchmark_bu.py`.
  Ground truth is `name.dat`: a leading frame index then `tx ty tz rx ry rz`
  (rotations in degrees; first frame zero). Run
  `python benchmark_bu.py --print-gt data/bu/uniform-light/jam1.dat` to see the
  parsed ranges. BU is reported per subject only. The per-frame `bu_frames.csv`
  is git-ignored (BU data is research-only).

**Citation.** If you use these datasets, cite their original sources (see
`CITATION.cff`): UPNA Head Pose Database (UPNA) and the Boston University Head
Tracking Database (La Cascia, Sclaroff, Athitsos, IEEE TPAMI 2000). Both are
research-only and are **not** redistributed with this software.

## 12. Development / CI
- Run-from-source prototype (no install step required beyond `requirements.txt`);
  `pyproject.toml` also allows `pip install -e .[test]`.
- Tests: `python -m pytest tests/ -v`.
- Lint (optional): `pip install ruff` then `ruff check .` (config in `pyproject.toml`).
- CI: `.github/workflows/tests.yml` runs the test suite on Windows + Python 3.11
  for every push / pull request.
- See `CHANGELOG.md` for the version history.