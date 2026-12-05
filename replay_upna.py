"""
Rule-level replay of the horizontal-displacement rule on UPNA ground truth,
with a frozen development/test split (chosen on UPNA, applied to BU).

UPNA is 30 fps; run the frame CSV at --frame-step 1 so the smoothing / debounce /
flush keep their ~30 fps meaning (non-consecutive frame indices are refused).
Scoring is by episode (a contiguous should-warn segment is detected if a warning
fires within it; delay reported) and false warnings per minute of should-not-warn
time. Policy (stated, not fitted): warn if |Tx - Tx_start| > TX_LIM mm or
|yaw| > YAW_LIM deg; BU (unknown Tx unit) uses the yaw term only.

Usage: python replay_upna.py [--frames results_dataset/dataset_frames.csv]
       [--bu-frames results_bu/bu_frames.csv] [--out results_replay] [--fps 30]
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from face_detector import WARNING_LIMIT
from replay_sweep import FIXED_TAU_GRID, FRAC_GRID, replay

TX_LIMIT_MM = 60.0
YAW_LIMIT_DEG = 20.0
DETECT_WINDOW_S = 0.5      # a warning this long after an episode starts still counts
POLICY_GRID = [(30, 10), (50, 15), (70, 20), (90, 30)]   # (Tx mm, yaw deg)


def load_videos(frames_csv, fps):
    df = pd.read_csv(frames_csv)
    for c in ("dx", "face_w", "tx", "yaw", "frame"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = []
    bad = []
    for video, g in df.groupby("video"):
        g = g.sort_values("frame")
        # Refuse subsampled frames: the smoothing / debounce / flush are defined
        # per frame at 30 fps, so the frame index must be consecutive (step 1).
        fr = g["frame"].to_numpy()
        if len(fr) > 1 and not np.all(np.diff(fr) == 1):
            bad.append(video)
            continue
        tx0 = g["tx"].iloc[0]
        frames = [dict(t=float(r.frame) / fps,
                       dx=(None if pd.isna(r.dx) else float(r.dx)))
                  for r in g.itertuples()]
        found_w = g["face_w"].dropna()
        ref_w = float(found_w.iloc[0]) if len(found_w) else 64.0
        out.append(dict(frames=frames, tx_rel=g["tx"].to_numpy(float) - tx0,
                        yaw=g["yaw"].to_numpy(float), ref_w=ref_w,
                        vtype=(g["video_type"].iloc[0] if "video_type" in g else None),
                        user=g["user"].iloc[0], video=video))
    if bad:
        raise SystemExit(
            f"{len(bad)} video(s) have non-consecutive frame indices (subsampled); "
            f"the replay needs --frame-step 1. First few: {bad[:3]}")
    return out


def _episodes(should):
    """Contiguous True runs -> list of (start_idx, end_idx) inclusive."""
    eps, i, n = [], 0, len(should)
    while i < n:
        if should[i]:
            j = i
            while j + 1 < n and should[j + 1]:
                j += 1
            eps.append((i, j))
            i = j + 1
        else:
            i += 1
    return eps


def _video_stats(frames, wt, should):
    """Episode/false-warning counts for one video given a should-warn mask."""
    n_ep = n_det = 0
    delays = []
    false_warn = 0
    not_warn_sec = 0.0
    ts = [f["t"] for f in frames]
    for i in range(len(frames) - 1):
        if not should[i]:
            not_warn_sec += ts[i + 1] - ts[i]
    for t in wt:
        idx = np.searchsorted(ts, t, side="right") - 1
        if 0 <= idx < len(should) and not should[idx]:
            false_warn += 1
    for (a, b) in _episodes(should):
        n_ep += 1
        t0, t1 = ts[a], ts[b]
        hit = wt[(wt >= t0) & (wt <= t1 + DETECT_WINDOW_S)]
        if len(hit):
            n_det += 1
            delays.append(hit[0] - t0)
    return n_ep, n_det, delays, false_warn, not_warn_sec


def _should_mask(v, tx_lim, yaw_lim):
    if tx_lim is not None:
        return (np.abs(v["tx_rel"]) > tx_lim) | (np.abs(v["yaw"]) > yaw_lim)
    return np.abs(v["yaw"]) > yaw_lim


def score(videos, param, mode, tx_lim, yaw_lim):
    """Episode detection rate, mean delay, false warnings per minute."""
    n_ep = n_det = 0
    delays = []
    false_warn = 0
    not_warn_sec = 0.0
    for v in videos:
        frames = v["frames"]
        res = replay(frames, (0, 0, v["ref_w"], 0), mode=mode, param=param,
                     terminate_on_limit=False, warning_limit=WARNING_LIMIT)
        wt = np.array([w[0] for w in res["warnings"]], float)
        a, b, d, fw, nw = _video_stats(frames, wt, _should_mask(v, tx_lim, yaw_lim))
        n_ep += a; n_det += b; delays += d; false_warn += fw; not_warn_sec += nw
    det = n_det / n_ep if n_ep else float("nan")
    fpm = false_warn / (not_warn_sec / 60.0) if not_warn_sec else float("nan")
    return det, float(np.mean(delays)) if delays else float("nan"), fpm, n_ep


# Non-target axes: motion here is not a cheating cue, so any warning is false.
NT_AXES = ("ty", "tz", "roll", "pitch")


def axis_breakdown(videos, param, mode, tx_lim, yaw_lim):
    """Per-axis detection (Tx, yaw) and false warnings (Ty/Tz/roll/pitch).

    For the two target axes a video contributes episodes that *should* warn
    (detection rate + delay).  For the four non-target axes there is no
    should-warn episode, so every warning is a false warning and we report the
    false-warning rate per minute.  Videos whose dominant axis is 'mixed' are
    excluded (free movement, no single axis).
    """
    agg = {}   # axis -> [n_ep, n_det, delays, false_warn, not_warn_sec]

    def add(axis, a, b, d, fw, nw):
        s = agg.setdefault(axis, [0, 0, [], 0, 0.0])
        s[0] += a; s[1] += b; s[2] += d; s[3] += fw; s[4] += nw

    for v in videos:
        vt = v.get("vtype")
        if vt in (None, "mixed"):
            continue
        frames = v["frames"]
        res = replay(frames, (0, 0, v["ref_w"], 0), mode=mode, param=param,
                     terminate_on_limit=False, warning_limit=WARNING_LIMIT)
        wt = np.array([w[0] for w in res["warnings"]], float)
        if vt in ("tx", "yaw"):
            lim = tx_lim if vt == "tx" else yaw_lim
            if lim is None:
                continue
            should = (np.abs(v["tx_rel"]) > lim) if vt == "tx" \
                else (np.abs(v["yaw"]) > lim)
            add(vt, *_video_stats(frames, wt, should))
        elif vt in NT_AXES:
            # no should-warn episode on a non-target axis: all time is "rest"
            add(vt, *_video_stats(frames, wt, np.zeros(len(frames), bool)))
    rows = []
    for axis in ("tx", "yaw") + NT_AXES:
        if axis not in agg:
            continue
        n_ep, n_det, delays, fw, nw = agg[axis]
        rows.append(dict(
            axis=axis, n_episodes=n_ep, n_detected=n_det,
            detection_rate=(n_det / n_ep if n_ep else float("nan")),
            delay_s=(float(np.mean(delays)) if delays else float("nan")),
            false_warn_per_min=(fw / (nw / 60.0) if nw else float("nan"))))
    return pd.DataFrame(rows)


def subject_bootstrap(videos, param, mode, tx_lim, yaw_lim, n_boot=2000, seed=1):
    """Subject-level bootstrap CI for detection rate and false warnings/min.

    Resamples SUBJECTS (users) with replacement, not frames, because frames from
    one person are not independent.  Returns percentile 95% intervals.
    """
    rng = np.random.default_rng(seed)
    users = sorted({v["user"] for v in videos})
    by_user = {u: [v for v in videos if v["user"] == u] for u in users}
    dets, fpms = [], []
    for _ in range(n_boot):
        samp = []
        for _ in users:
            samp += by_user[users[rng.integers(len(users))]]
        d, _dl, f, _n = score(samp, param, mode, tx_lim, yaw_lim)
        dets.append(d); fpms.append(f)
    dets = np.asarray(dets, float); fpms = np.asarray(fpms, float)
    return dict(
        n_users=len(users), n_boot=n_boot,
        detection_rate=np.nanmean(dets),
        det_lo=np.nanpercentile(dets, 2.5), det_hi=np.nanpercentile(dets, 97.5),
        false_warn_per_min=np.nanmean(fpms),
        fpm_lo=np.nanpercentile(fpms, 2.5), fpm_hi=np.nanpercentile(fpms, 97.5))


def sweep(videos, mode, grid, tx_lim, yaw_lim):
    rows = []
    for p in grid:
        det, delay, fpm, n_ep = score(videos, p, mode, tx_lim, yaw_lim)
        rows.append(dict(mode=mode, param=p, detection_rate=det, delay_s=delay,
                         false_warn_per_min=fpm, n_episodes=n_ep))
    return pd.DataFrame(rows)


def loocv(videos, mode, grid, tx_lim, yaw_lim, max_fpm):
    """Pick the most sensitive param whose false-warning rate is <= max_fpm."""
    users = sorted({v["user"] for v in videos})
    rows = []
    for held in users:
        train = [v for v in videos if v["user"] != held]
        test = [v for v in videos if v["user"] == held]
        best_p, best_det, best_fpm = grid[0], -np.inf, np.inf
        for p in grid:
            det, _d, fpm, _n = score(train, p, mode, tx_lim, yaw_lim)
            if fpm <= max_fpm and det > best_det:
                best_det, best_p = det, p
            if fpm < best_fpm:                 # fallback: min false warnings
                best_fpm = fpm
        if best_det == -np.inf:                # nothing under the cap
            for p in grid:
                det, _d, fpm, _n = score(train, p, mode, tx_lim, yaw_lim)
                if fpm == best_fpm:
                    best_p = p
                    break
        det, delay, fpm, _n = score(test, best_p, mode, tx_lim, yaw_lim)
        rows.append(dict(mode=mode, held_out=held, param=best_p,
                         detection_rate=det, delay_s=delay, false_warn_per_min=fpm))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="UPNA rule-level replay (episodes, LOOCV)")
    ap.add_argument("--frames", default="results_dataset/dataset_frames.csv")
    ap.add_argument("--bu-frames", default="results_bu/bu_frames.csv")
    ap.add_argument("--out", default="results_replay")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--max-false-per-min", type=float, default=0.5,
                    help="cap on false warnings per minute when selecting tau")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if not os.path.isfile(args.frames):
        print(f"Frames file not found: {args.frames}. Run benchmark_dataset.py first.")
        return
    vids = load_videos(args.frames, args.fps)
    print(f"Loaded {len(vids)} UPNA videos @ {args.fps} fps "
          f"(policy: |Tx|>{TX_LIMIT_MM}mm or |yaw|>{YAW_LIMIT_DEG}deg).")

    sf = sweep(vids, "fixed", FIXED_TAU_GRID, TX_LIMIT_MM, YAW_LIMIT_DEG)
    sn = sweep(vids, "normalised", FRAC_GRID, TX_LIMIT_MM, YAW_LIMIT_DEG)
    sf.to_csv(os.path.join(args.out, "upna_sweep_fixed.csv"), index=False)
    sn.to_csv(os.path.join(args.out, "upna_sweep_normalised.csv"), index=False)

    lf = loocv(vids, "fixed", FIXED_TAU_GRID, TX_LIMIT_MM, YAW_LIMIT_DEG, args.max_false_per_min)
    ln = loocv(vids, "normalised", FRAC_GRID, TX_LIMIT_MM, YAW_LIMIT_DEG, args.max_false_per_min)
    pd.concat([lf, ln], ignore_index=True).to_csv(
        os.path.join(args.out, "upna_loocv.csv"), index=False)

    # policy sensitivity at the best fixed tau (most sensitive under the cap)
    under = sf[sf["false_warn_per_min"] <= args.max_false_per_min]
    if len(under):
        best_fixed = under.loc[under["detection_rate"].idxmax(), "param"]
    else:
        best_fixed = sf.loc[sf["false_warn_per_min"].idxmin(), "param"]
    pol = []
    for tx_l, yaw_l in POLICY_GRID:
        det, delay, fpm, n_ep = score(vids, best_fixed, "fixed", tx_l, yaw_l)
        pol.append(dict(tx_lim=tx_l, yaw_lim=yaw_l, param=best_fixed,
                        detection_rate=det, delay_s=delay, false_warn_per_min=fpm,
                        n_episodes=n_ep))
    pol = pd.DataFrame(pol)
    pol.to_csv(os.path.join(args.out, "upna_policy_sensitivity.csv"), index=False)

    # per-axis breakdown at the chosen tau: detection (Tx, yaw) + false warn
    # (Ty, Tz, roll, pitch) so a non-target axis cannot hide a false-warning cost.
    ax = axis_breakdown(vids, best_fixed, "fixed", TX_LIMIT_MM, YAW_LIMIT_DEG)
    ax.to_csv(os.path.join(args.out, "upna_axis_breakdown.csv"), index=False)
    print("\nPer-axis breakdown (tau=%g px):" % best_fixed)
    print(ax.round(3).to_string(index=False))

    # subject-level bootstrap CI (resample users, not frames)
    bs = subject_bootstrap(vids, best_fixed, "fixed", TX_LIMIT_MM, YAW_LIMIT_DEG)
    pd.DataFrame([bs]).to_csv(os.path.join(args.out, "upna_bootstrap.csv"), index=False)
    print("\nSubject-level bootstrap (tau=%g px): detection %.3f [%.3f, %.3f], "
          "false/min %.3f [%.3f, %.3f] (n_users=%d)" % (
              best_fixed, bs["detection_rate"], bs["det_lo"], bs["det_hi"],
              bs["false_warn_per_min"], bs["fpm_lo"], bs["fpm_hi"], bs["n_users"]))

    # frozen development/test split: freeze tau on ALL UPNA, apply to BU (yaw-only).
    # BU is reported PER SUBJECT only (7 subjects); no pooled BU claim is made.
    frozen = []
    if os.path.isfile(args.bu_frames):
        bu = load_videos(args.bu_frames, args.fps)
        for u in sorted({v["user"] for v in bu}):
            sub = [v for v in bu if v["user"] == u]
            det, delay, fpm, n_ep = score(sub, best_fixed, "fixed", None, YAW_LIMIT_DEG)
            frozen.append(dict(dataset="BU", subject=u, mode="fixed", param=best_fixed,
                               detection_rate=det, delay_s=delay,
                               false_warn_per_min=fpm, n_episodes=n_ep))
        print(f"Frozen UPNA tau={best_fixed} px -> BU (yaw-only), per subject.")
    pd.DataFrame(frozen).to_csv(os.path.join(args.out, "frozen_threshold_bu.csv"), index=False)

    # operating curve
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    for ax, s, name in zip(axes, (sf, sn), ("fixed tau (px)", "fraction of face width")):
        ax.plot(s["false_warn_per_min"], s["detection_rate"], "-o", markersize=3,
                color="#2b6cb0")
        ax.set_xlabel("False warnings per minute (should-not-warn time)")
        ax.set_ylabel("Episode detection rate")
        ax.set_title(f"UPNA replay: {name}", fontsize=9)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_upna_operating_curve.png"), dpi=300)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print("\n=== Fixed-tau sweep ==="); print(sf.round(3).to_string(index=False))
    print("\n=== Policy sensitivity (best tau) ==="); print(pol.round(3).to_string(index=False))
    if len(frozen):
        print("\n=== Frozen UPNA tau applied to BU ===")
        print(pd.DataFrame(frozen).round(3).to_string(index=False))
    print(f"\nFiles written to '{args.out}/'")


if __name__ == "__main__":
    main()