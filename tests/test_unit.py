"""Unit tests on synthetic data for the invigilation prototype.

Covers:
  * classify_deviation (fixed and normalised modes)
  * the Wilson score interval
  * trial building (build_trials)
  * the offline replay logic (smoothing, absent debounce, blind period, limit)
  * the guided calibration state machine (position -> tour -> verify -> finish)
"""

import math

import numpy as np
import pandas as pd

import analyze_results as ar
import face_detector as fd
import replay_sweep as rs


# --------------------------------------------------------------------------
# classify_deviation
# --------------------------------------------------------------------------
def test_classify_deviation_fixed():
    ref = (100, 100, 200, 200)          # centre x = 150
    # face 40 px to the right -> "right" with tau 30
    dx, dev = fd.classify_deviation((140, 100, 240, 200), ref,
                                    tolerance=30, tolerance_mode="fixed")
    assert dev == "right" and abs(dx - 40) < 1e-6
    # face 40 px to the left -> "left"
    dx, dev = fd.classify_deviation((60, 100, 160, 200), ref,
                                    tolerance=30, tolerance_mode="fixed")
    assert dev == "left" and abs(dx + 40) < 1e-6
    # within tolerance (dx = 20) -> None
    _, dev = fd.classify_deviation((120, 100, 220, 200), ref,
                                   tolerance=30, tolerance_mode="fixed")
    assert dev is None


def test_classify_deviation_normalised_uses_face_width():
    ref = (100, 100, 200, 200)          # centre 150, width 100
    # width 100, frac 0.1 -> eff_tol 10 px; 40 px right -> "right"
    _, dev = fd.classify_deviation((140, 100, 240, 200), ref,
                                   tolerance_mode="normalised", tolerance_frac=0.10)
    assert dev == "right"
    # a wide face (width 400) -> eff_tol 40 px; dx = 40 is NOT beyond it -> None
    _, dev = fd.classify_deviation((-10, 100, 390, 200), ref,
                                   tolerance_mode="normalised", tolerance_frac=0.10)
    assert dev is None


# --------------------------------------------------------------------------
# Wilson interval
# --------------------------------------------------------------------------
def test_wilson_bounds_and_empty():
    lo, hi = ar.wilson(0, 0)
    assert math.isnan(lo) and math.isnan(hi)
    lo, hi = ar.wilson(5, 10)
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0
    # a proportion of 1.0 has hi == 1.0
    _, hi = ar.wilson(10, 10)
    assert abs(hi - 1.0) < 1e-9
    # interval is valid for a small sample too
    lo, hi = ar.wilson(1, 3)
    assert 0.0 <= lo < hi <= 1.0


# --------------------------------------------------------------------------
# trial building
# --------------------------------------------------------------------------
def _base_row(**kw):
    row = dict(session_id="S1", participant="P01", lighting="normal",
               seating="desk", tolerance_mode="fixed", tolerance_frac=0.1,
               seed="P01", t=0.0, event="", condition="", expected="",
               detail="", dx="", n_faces="", warning_count="", proc_ms="",
               e2e_ms="", cpu_pct="", rss_mb="", raw_dx="", box_x1="", box_y1="",
               box_x2="", box_y2="", face_w="", confidence="")
    row.update(kw)
    return row


def test_build_trials_counts_types_and_delay():
    rows = [
        _base_row(event="session_start", t=0.0),
        _base_row(event="trial_start", t=4.0, condition="shift_left",
                  expected=1, detail=0),
        _base_row(event="warning", t=5.0, detail="left", warning_count=1),
        _base_row(event="warning", t=6.0, detail="absent", warning_count=2),
        _base_row(event="trial_end", t=11.0, condition="shift_left",
                  expected=1, detail=0),
    ]
    df = pd.DataFrame(rows)
    trials = ar.build_trials(df)
    assert len(trials) == 1
    r = trials.iloc[0]
    assert r["warned"] == 1
    assert r["n_warnings"] == 2
    assert r["n_left"] == 1 and r["n_absent"] == 1 and r["n_right"] == 0
    assert abs(r["delay_s"] - 1.0) < 1e-6      # first warning 5.0 - t0 4.0
    assert abs(r["duration_s"] - 7.0) < 1e-6


def test_build_trials_carryover_flag():
    rows = [
        _base_row(event="trial_start", t=10.0, condition="sit_still",
                  expected=0, detail=0),
        _base_row(event="warning", t=8.0, detail="right", warning_count=1),
        _base_row(event="trial_end", t=17.0, condition="sit_still",
                  expected=0, detail=0),
    ]
    trials = ar.build_trials(pd.DataFrame(rows))
    # warning at 8.0 is within 3 s before t0=10.0 -> carryover
    assert bool(trials.iloc[0]["carryover"]) is True
    assert trials.iloc[0]["warned"] == 0


# --------------------------------------------------------------------------
# replay logic
# --------------------------------------------------------------------------
def _frames(dxs, dt=0.05):
    return [dict(t=i * dt, dx=dx) for i, dx in enumerate(dxs)]


def test_replay_smoothing_triggers_after_window():
    ref = (100, 100, 200, 200)          # width 100
    frames = _frames([0, 0, 0, 40, 40, 40])
    res = rs.replay(frames, ref, mode="fixed", param=30)
    # smoothed dx only exceeds 30 on the 6th frame
    assert res["warning_count"] == 1
    assert res["warnings"][0][1] == "right"


def test_replay_absent_debounce():
    ref = (100, 100, 200, 200)
    # 7 missed frames -> no absent warning
    res = rs.replay(_frames([None] * 7), ref, mode="fixed", param=30)
    assert res["warning_count"] == 0
    # 8 missed frames -> absent warning on the 8th
    res = rs.replay(_frames([None] * 8), ref, mode="fixed", param=30)
    assert res["warning_count"] == 1
    assert res["warnings"][0][1] == "absent"


def test_replay_blind_period_suppresses():
    ref = (100, 100, 200, 200)
    # A strong right deviation at t=0 warns; the next 3 s are blind; the live code
    # then flushes 5 stale frames; a later deviation warns again.
    frames = [dict(t=0.0, dx=100)]                                  # warns at 0.0
    frames.append(dict(t=1.0, dx=100))                             # inside blind
    frames += [dict(t=3.0 + 0.05 * k, dx=100) for k in range(5)]    # flushed
    frames.append(dict(t=4.0, dx=100))                             # warns again
    res = rs.replay(frames, ref, mode="fixed", param=30)
    assert res["warning_count"] == 2
    assert [w[0] for w in res["warnings"]] == [0.0, 4.0]


def test_replay_warning_limit_terminates():
    ref = (100, 100, 200, 200)
    # Continuous strong deviation at 20 fps: warnings recur after each blind+flush
    # window until the limit is reached.
    frames = [dict(t=i * 0.05, dx=100) for i in range(500)]          # 25 s
    res = rs.replay(frames, ref, mode="fixed", param=30,
                    terminate_on_limit=True, warning_limit=3)
    assert res["warning_count"] == 3


def test_replay_normalised_uses_reference_width():
    ref = (100, 100, 200, 200)          # ref width 100
    # frac 0.1 -> eff_tol 10 px; a smoothed dx of 40 -> right
    frames = _frames([0, 0, 40, 40, 40])
    res = rs.replay(frames, ref, mode="normalised", param=0.10)
    assert res["warning_count"] == 1 and res["warnings"][0][1] == "right"


# --------------------------------------------------------------------------
# calibration state machine
# --------------------------------------------------------------------------
def _face(cx, cy, w=100, h=100):
    return (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2))


def _drive(cal, max_iters=4000, dt=0.1, face_fn=None):
    frame = np.zeros((300, 300, 3), np.uint8)
    now, status = 0.0, None
    for _ in range(max_iters):
        faces = face_fn(cal) if face_fn else [_face(150, 140)]
        _disp, status = cal.update(frame, faces, now)
        if status is not None:
            return status
        now += dt
    return status


def test_calibration_completes():
    cal = fd.GuidedCalibration(tolerance=30, frame_size=300, display_size=480,
                               tolerance_mode="fixed")

    def face_fn(c):
        if c.stage == "position":
            return [_face(150, 140)]
        if c.stage == "tour":
            name = fd.STEPS[c.step_idx] if c.step_idx < len(fd.STEPS) else "left"
            if c.step_phase == "move":
                pos = {"left": (190, 140), "right": (110, 140),
                       "up": (150, 105), "down": (150, 175)}[name]
                return [_face(*pos)]
            return [_face(150, 140)]
        return [_face(150, 140)]

    assert _drive(cal, face_fn=face_fn) == "done"
    assert cal.reference is not None


def test_calibration_fails_on_timeout():
    cal = fd.GuidedCalibration(tolerance=30, frame_size=300, display_size=480)
    # never present a face, jump past the 60 s position timeout
    status = _drive(cal, max_iters=5, dt=100.0, face_fn=lambda c: [])
    assert status == "failed"


class _FakeModel:
    """Minimal stand-in for the OpenCV DNN (returns fixed detections)."""

    def __init__(self, dets):
        self.dets = dets

    def setInput(self, blob):
        n = len(self.dets)
        res = np.zeros((1, 1, n, 7), np.float32)
        for i, (box, conf) in enumerate(self.dets):
            res[0, 0, i, 2] = conf
            res[0, 0, i, 3:7] = box
        self._res = res

    def forward(self):
        return self._res


def test_find_faces_conf_returns_confidence():
    frame = np.zeros((300, 300, 3), np.uint8)
    m = _FakeModel([((0.2, 0.2, 0.8, 0.8), 0.9), ((0.1, 0.1, 0.3, 0.3), 0.4)])
    dets = fd.find_faces_conf(frame, m)
    assert len(dets) == 1                       # only confidence > 0.5 survives
    (x1, y1, x2, y2), conf = dets[0]
    assert abs(conf - 0.9) < 1e-6
    assert (x1, y1, x2, y2) == (60, 60, 240, 240)


def test_eventlog_writes_raw_fields(tmp_path):
    p = tmp_path / "r.csv"
    log = fd.EventLog(str(p), meta={"session_id": "S"})
    log.write(t=1.0, event="frame", raw_dx=12.5, box_x1=1, box_y1=2,
              box_x2=3, box_y2=4, face_w=2, confidence=0.9)
    log.close()
    df = pd.read_csv(p)
    assert df["raw_dx"].iloc[0] == 12.5
    assert df["confidence"].iloc[0] == 0.9


def test_auth_endpoints(monkeypatch):
    monkeypatch.setattr(fd, "INVIGILATOR_TOKEN", "INV_SECRET_123")
    monkeypatch.setattr(fd, "CANDIDATE_TOKEN", "CAND_SECRET_456")
    c = fd.app.test_client()
    # invigilator endpoints require the invigilator token
    assert c.get("/reset").status_code == 401
    assert c.get("/reset?token=INV_SECRET_123").status_code == 200
    assert c.get("/stop").status_code == 401
    assert c.get("/stop?token=INV_SECRET_123").status_code == 200
    # candidate-end requires the candidate token; the invigilator token must NOT work
    assert c.get("/candidate-end").status_code == 401
    assert c.get("/candidate-end?token=INV_SECRET_123").status_code == 401
    assert c.get("/candidate-end?token=CAND_SECRET_456").status_code == 200
    # the served page embeds the candidate token but never the invigilator token
    page = c.get("/").get_data(as_text=True)
    assert "CAND_SECRET_456" in page
    assert "INV_SECRET_123" not in page


def test_turn_cue_direction():
    """Lower confidence must mean MORE turn-like (oriented AUC > 0.5).

    Regression for the cue-direction bug: on synthetic data where turn frames
    have lower confidence than rest frames, the oriented cue
    ``inv_conf = 1 - confidence`` must score AUC > 0.5 against the turn target,
    and the raw (un-oriented) confidence must score < 0.5.
    """
    import turn_cues as tc
    rows = []
    for i in range(10):
        vid = f"v{i}"
        is_turn = i < 5                        # 5 yaw videos, 5 translation videos
        for f in range(20):
            yaw = 40.0 if (is_turn and f % 2 == 0) else 0.0
            conf = 0.40 if is_turn else 0.95   # lower confidence for turns
            rows.append(dict(user=f"u{i}", video=vid, frame=f, found=1,
                             face_w=50, confidence=conf,
                             dx=(30.0 if f % 2 == 0 else 0.0),
                             tx=(100.0 if (not is_turn and f % 2 == 0) else 0.0),
                             ty=0.0, tz=0.0,
                             yaw=yaw, roll=0.0, pitch=0.0))
    df = tc.build_cues(pd.DataFrame(rows))
    turn = (df["yaw_abs"] >= 20).to_numpy()
    neg = df["non_yaw"].to_numpy() & ~turn      # translation (rest/lean) negatives
    oriented = tc.auc(df.loc[turn, "inv_conf"], df.loc[neg, "inv_conf"])
    raw = tc.auc(df.loc[turn, "confidence"], df.loc[neg, "confidence"])
    assert oriented > 0.5, f"oriented inv_conf AUC should exceed 0.5, got {oriented}"
    assert raw < 0.5, f"raw confidence AUC should be below 0.5, got {raw}"


def _mk_video(dx_vals, yaw_vals, tx_rel_vals, fps=30.0):
    n = len(dx_vals)
    frames = [dict(t=i / fps, dx=dx_vals[i]) for i in range(n)]
    return dict(frames=frames, tx_rel=np.asarray(tx_rel_vals, float),
                yaw=np.asarray(yaw_vals, float), ref_w=50.0,
                user="u", video="v")


def test_episodes_contiguous_runs():
    import replay_upna as ru
    eps = ru._episodes([False, True, True, False, True, False])
    assert eps == [(1, 2), (4, 4)]
    assert ru._episodes([False, False]) == []


def test_episode_scoring_detection_and_delay():
    import replay_upna as ru
    n = 60
    dx = [0] * 30 + [100] * 30          # displacement only during the turn
    yaw = [0] * 30 + [40] * 30          # should-warn episode = frames 30..59
    v = _mk_video(dx, yaw, [0] * n)
    det, delay, fpm, n_ep = ru.score([v], 30.0, "fixed", None, 20.0)
    assert n_ep == 1
    assert det == 1.0                   # the single episode is detected
    assert fpm == 0.0                   # no warning on should-not-warn frames
    assert not np.isnan(delay) and delay >= 0.0


def test_episode_scoring_false_warning():
    import replay_upna as ru
    n = 60
    dx = [0] * 10 + [100] * 5 + [0] * 45   # spike while the head is at rest
    v = _mk_video(dx, [0] * n, [0] * n)
    det, _delay, fpm, n_ep = ru.score([v], 30.0, "fixed", None, 20.0)
    assert n_ep == 0                    # nothing should have warned
    assert fpm > 0.0                    # the rest-spike is a false warning


def test_load_videos_refuses_subsampled(tmp_path):
    import replay_upna as ru
    rows = [dict(video="v0", user="u", frame=f, dx=0.0, face_w=50,
                 confidence=0.9, found=1, tx=0.0, yaw=0.0)
            for f in range(0, 20, 2)]    # frame step 2 -> subsampled
    p = tmp_path / "sub.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    try:
        ru.load_videos(str(p), 30.0)
    except SystemExit:
        pass
    else:
        raise AssertionError("expected SystemExit for subsampled frames")


def test_video_typing_mixed_units():
    import benchmark_dataset as bd
    rows = []
    for f in range(10):
        flip = f % 2 == 0
        rows.append(dict(video="yaw", user="u", tx=0.0, ty=0.0, tz=0.0,
                         roll=0.0, yaw=(30.0 if flip else 0.0), pitch=0.0))
        rows.append(dict(video="trans", user="u", tx=(80.0 if flip else 0.0),
                         ty=0.0, tz=0.0, roll=0.0, yaw=0.0, pitch=0.0))
        rows.append(dict(video="mixed", user="u", tx=(80.0 if flip else 0.0),
                         ty=0.0, tz=0.0, roll=0.0,
                         yaw=(30.0 if flip else 0.0), pitch=0.0))
    detail = bd.video_type_detail(pd.DataFrame(rows)).set_index("video")["video_type"]
    assert detail["yaw"] == "yaw"        # degrees vs millimetres are normalised
    assert detail["trans"] == "tx"
    assert detail["mixed"] == "mixed"    # comparable ranges -> not single-axis


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))