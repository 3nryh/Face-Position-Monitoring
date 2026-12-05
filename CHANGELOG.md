# Changelog

All notable changes to this project are documented here.
This project adheres to a semantic version scheme.

## [Unreleased]

## [1.1.0] — 2026-12-05

### Added
- `benchmark_bu.py`: Boston University head-tracking benchmark (research-only data;
  aggregate outputs only). Explicit near-frontal reference frame; ground-truth
  layout `frame tx ty tz rx ry rz` verified empirically (`--print-gt`).
- `replay_upna.py`: rule-level replay on UPNA with episode scoring (a contiguous
  should-warn segment counts as detected if a warning fires within it), false
  warnings per minute, policy sensitivity across several (Tx, yaw) limits, a
  frozen development/test split (threshold chosen on UPNA, applied to BU), a
  per-axis breakdown (detection for Tx/yaw, false warnings for Ty/Tz/roll/pitch),
  and a subject-level bootstrap CI (resample users, not frames).
- `turn_cues.py`: offline turn-cue analysis (weakness-2). Cues oriented so higher
  = more turn-like (`|dx|/ref_w`, `1-confidence`, `1-width_ratio`, lost-face);
  turn-vs-lean is the PRIMARY result and turn-vs-rest a sanity check; AUC +
  leave-one-user-out TPR at 5% false warnings; per-user mean and range.
  Offline-evaluated, not deployed.
- Dominant-axis video typing normalises mm vs degrees, requires a dominance
  margin, flags free-movement videos 'mixed' (excluded), and writes an auditable
  per-video `table_video_types.csv` (the UPNA readme documents filenames only, so
  there is no external per-video label to score against).
- `dataset_manifest.py`: per-dataset summary + SHA-256 manifest of the external
  data (no data is copied or redistributed), so results can be traced to files.
- Unit tests for episode scoring, subsampled-frame refusal, and mixed-unit typing.

### Changed
- Single-participant runs are treated as a demonstration: `analyze_results.py`
  reports COUNTS only (trials with / without a warning) and suppresses Wilson
  intervals, error bars and the participant bootstrap; `replay_sweep.py` labels
  its operating curve a single-session supplement.
- The threshold is chosen as the most sensitive tau whose false-warning rate is
  at most `--max-false-per-min` (default 0.5/min), not by `detection − fpm`.
- `benchmark_dataset.py` / `benchmark_bu.py` default to `--frame-step 1` (30 fps
  timing); `replay_upna.py` refuses frame CSVs whose frame index is not
  consecutive.
- Logs are author-only: friends' sessions removed, P01 renamed to the neutral
  `author`; `.gitignore` keeps non-author logs out of the repo.

### Fixed
- `assign_video_types` no longer compares millimetres with degrees (yaw videos
  were being mislabelled by large translation ranges).
- BU video keys include the lighting subfolder, so uniform/varying sequences no
  longer merge.
- `make_results.py` runs the rule-level replay and turn-cue analyses after both
  benchmarks, so the frozen-threshold check and cues work on a clean run and when
  only one dataset is present.
- `turn_cues.py` cue direction: `inv_conf = 1 - confidence` is oriented so lower
  confidence is more turn-like (regression test added).

## [1.0.0] — 2026-12-04

### Added
- Log-only recording mode (`--record`): per-frame raw `dx`, raw box, face width,
  confidence, `proc_ms` (detector inference) and `e2e_ms` (capture→decision),
  with no warnings, smoothing, debounce or blind period. Saved as `record_*.csv`.
- `replay_sweep.py`: offline replay (3-frame smoothing, 8-frame absent debounce,
  3 s blind period, 5-frame post-pause flush, warning limit) and fixed-τ /
  width-fraction sweep with a 300-dpi operating-curve figure (plotted per mode).
- Analysis: warning-type-by-condition table, overall results with and without
  carryover, per-participant table (no bootstrap for < 5 participants),
  pandas-version-agnostic aggregation, and a latency histogram that separates
  capture→decision from detector inference.
- Token authentication: separate invigilator and candidate tokens; no defaults
  (env vars or generated at launch). The candidate token is embedded in the
  served page (only `/candidate-end`); the invigilator token (`/stop`, `/reset`)
  is never sent to the page.
- Reproducibility: pinned `requirements.txt`, model SHA-256 in the log, real CPU
  name, recorded RNG seed.
- `benchmark_dataset.py`: UPNA pretrained-detector baseline and dx-vs-yaw
  (turn-vs-lean) characterisation.
- `make_results.py`: one command regenerating every table and figure.
- Unit tests (auth, `find_faces_conf`, raw-field logging, classify_deviation,
  Wilson, trial building, replay, calibration state machine).
- Packaging: `pyproject.toml` (ruff + pytest config), CI workflow, MIT `LICENSE`,
  `.zenodo.json`, `.gitignore`, `CHANGELOG.md`.

### Changed
- Classic calibration now selects the largest face box (consistent with tracking).

### Dropped
- Classic-vs-guided calibration ablation (needs separate sessions, adds little).