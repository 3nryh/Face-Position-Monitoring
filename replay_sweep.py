"""
Offline replay and threshold sweep for the face-position monitoring prototype.

The log-only recording mode (``python face_detector.py --eval author --record``)
writes raw per-frame dx, box, face width, confidence and timestamp, applying NO
warnings, smoothing, debounce or blind period. This script re-applies the exact
live decision logic to those frames, so any tolerance (fixed px or width fraction)
is evaluated on identical behaviour without re-running the camera.

Outputs (default results_replay/): sweep_overall.csv, sweep_by_condition.csv,
sweep_by_participant.csv, fig_threshold_curve.png.

Usage: python replay_sweep.py [--logs logs] [--out results_replay]
"""

import argparse
import ast
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import the live constants so the replay cannot silently drift from the app.
from face_detector import (
    ABSENT_DEBOUNCE,
    BLIND_PERIOD_S,
    DX_SMOOTH,
    FLUSH_FRAMES,
    TOLERANCE_PX,
    WARNING_LIMIT,
)

# Sweep grids (can be overridden on the command line).
FIXED_TAU_GRID = list(range(10, 61, 5))            # 10..60 px
# Normalised fraction of the reference face width.  Extended to 0.60 so the
# matched-strictness region (fixed 30 px is ~0.41-0.46 of a 65-74 px reference
# face) is inside the grid, not just the tighter-than-30-px region.
FRAC_GRID = [round(0.05 + 0.025 * i, 3) for i in range(23)]   # 0.05..0.60


# --------------------------------------------------------------------------
# Replay core (pure, unit-tested)
# --------------------------------------------------------------------------
def replay(frames: list, reference: tuple, mode: str = "fixed",
           param: float = TOLERANCE_PX, terminate_on_limit: bool = False,
           warning_limit: int = WARNING_LIMIT) -> dict:
    """Replay the live decision logic over raw per-frame data.

    Parameters
    ----------
    frames : list of dict
        Each frame has ``t`` (s) and ``dx`` (raw horizontal displacement in px,
        or ``None`` when no face was detected).  ``face_w`` is accepted but not
        required (the live code uses the reference width for the normalised
        tolerance).
    reference : tuple (x1, y1, x2, y2)
        The calibrated reference box.
    mode : "fixed" | "normalised"
    param : float
        tau in px (fixed) or fraction of reference width (normalised).
    terminate_on_limit : bool
        If True, stop replaying once ``warning_limit`` warnings are reached
        (normal web use).  Eval / recording sessions pass False.

    Returns
    -------
    dict with ``warnings`` (list of ``(t, type)``) and ``warning_count``.
    """
    ref_w = reference[2] - reference[0]
    eff_tol = param * ref_w if mode == "normalised" else float(param)

    warnings = []
    dx_hist = []
    absent_run = 0
    blind_until = -1.0
    flush = 0                  # frames to discard after a blind period (live code)

    for fr in frames:
        t = fr["t"]
        if t < blind_until:                # blind period: detector not running
            continue
        if flush > 0:                      # live code grabs/flushes stale frames
            flush -= 1                     # after the pause; discard them (no read)
            continue
        dx = fr.get("dx")
        if dx is None:                     # no face this frame
            absent_run += 1
            dx_hist.clear()
            deviation = "absent" if absent_run >= ABSENT_DEBOUNCE else None
        else:
            absent_run = 0
            dx_hist.append(dx)
            if len(dx_hist) > DX_SMOOTH:
                dx_hist.pop(0)
            dx_s = sum(dx_hist) / len(dx_hist)
            if dx_s < -eff_tol:
                deviation = "left"
            elif dx_s > eff_tol:
                deviation = "right"
            else:
                deviation = None

        if deviation:
            warnings.append((t, deviation))
            blind_until = t + BLIND_PERIOD_S
            flush = FLUSH_FRAMES
            if terminate_on_limit and len(warnings) >= warning_limit:
                break

    return {"warnings": warnings, "warning_count": len(warnings)}


def replay_to_trials(frames, trials, reference, mode, param, terminate_on_limit=False):
    """Replay one session and score each trial.

    ``trials`` is a DataFrame with at least ``t0``, ``t1``, ``condition``,
    ``expected`` and ``participant`` columns.  Returns a per-trial DataFrame
    with ``warned``, ``n_warnings``, ``delay_s`` and ``carryover``.
    """
    res = replay(frames, reference, mode=mode, param=param,
                 terminate_on_limit=terminate_on_limit)
    warns = res["warnings"]
    rows = []
    for _, tr in trials.iterrows():
        t0, t1 = tr["t0"], tr["t1"]
        in_win = [w for w in warns if t0 <= w[0] <= t1]
        carry = any((w[0] < t0) and (w[0] > t0 - BLIND_PERIOD_S) for w in warns)
        rows.append(dict(
            participant=tr["participant"], condition=tr["condition"],
            expected=int(tr["expected"]),
            warned=int(len(in_win) > 0), n_warnings=len(in_win),
            delay_s=(in_win[0][0] - t0) if in_win else np.nan,
            carryover=carry,
            warning_types=";".join(w[1] for w in in_win)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Loading recorded sessions
# --------------------------------------------------------------------------
def _parse_reference(detail):
    try:
        return tuple(float(v) for v in ast.literal_eval(detail))
    except (ValueError, SyntaxError):
        return None


def load_recordings(log_dir):
    """Load every log-only recording (a CSV that contains raw_dx frame rows).

    Returns a list of dicts: ``meta``, ``frames`` (list of {t, dx, face_w}),
    ``trials`` (DataFrame t0/t1/condition/expected/participant), ``reference``.
    """
    sessions = []
    for path in sorted(glob.glob(os.path.join(log_dir, "record_*.csv"))):
        df = pd.read_csv(path)
        if "raw_dx" not in df.columns:
            continue
        fr = df[df["event"] == "frame"]
        if "raw_dx" not in fr.columns or fr.empty:
            continue
        # reference box from the "calibrated" event
        ref = None
        cal = df[df["event"] == "calibrated"]
        if len(cal):
            ref = _parse_reference(str(cal["detail"].iloc[-1]))
        if ref is None:
            continue
        frames = [dict(t=float(r["t"]),
                       dx=(None if pd.isna(r["raw_dx"]) else float(r["raw_dx"])),
                       face_w=(None if "face_w" not in r or pd.isna(r["face_w"])
                               else float(r["face_w"])))
                  for _, r in fr.iterrows()]
        # trial windows
        starts = df[df["event"] == "trial_start"].sort_values("t")
        trows = []
        for _, r in starts.iterrows():
            end = df[(df["event"] == "trial_end") & (df["detail"] == r["detail"])]["t"]
            t1 = float(end.iloc[0]) if len(end) else float(r["t"]) + 7.0
            trows.append(dict(t0=float(r["t"]), t1=t1,
                              condition=r["condition"], expected=int(r["expected"]),
                              participant=r["participant"]))
        meta = {k: df[k].iloc[0] for k in ("session_id", "participant", "lighting",
                                           "seating") if k in df.columns}
        sessions.append(dict(meta=meta, frames=frames, trials=pd.DataFrame(trows),
                             reference=ref))
    return sessions


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------
def _rates(trial_df):
    """Return (detection_rate, false_warning_rate, precision) for a trial set."""
    pos = trial_df[trial_df["expected"] == 1]
    neg = trial_df[trial_df["expected"] == 0]
    sens = pos["warned"].mean() if len(pos) else float("nan")
    fwr = neg["warned"].mean() if len(neg) else float("nan")
    tp = int(pos["warned"].sum())
    fp = int(neg["warned"].sum())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    return sens, fwr, prec


def sweep(sessions, mode, grid, terminate_on_limit=False):
    """Run the replay for every parameter in ``grid`` and every session.

    Returns three DataFrames: overall, by-condition, by-participant.
    """
    overall, by_cond, by_part = [], [], []
    for param in grid:
        agg = []
        for s in sessions:
            tr = replay_to_trials(s["frames"], s["trials"], s["reference"],
                                  mode=mode, param=param,
                                  terminate_on_limit=terminate_on_limit)
            tr["lighting"] = s["meta"].get("lighting")
            tr["seating"] = s["meta"].get("seating")
            agg.append(tr)
        all_tr = pd.concat(agg, ignore_index=True)
        sens, fwr, prec = _rates(all_tr)
        overall.append(dict(mode=mode, param=param, trials=len(all_tr),
                            detection_rate=sens, false_warning_rate=fwr,
                            precision=prec))
        for cond, g in all_tr.groupby("condition"):
            s_, f_, p_ = _rates(g)
            by_cond.append(dict(mode=mode, param=param, condition=cond,
                                trials=len(g), detection_rate=s_,
                                false_warning_rate=f_, precision=p_))
        for part, g in all_tr.groupby("participant"):
            s_, f_, p_ = _rates(g)
            by_part.append(dict(mode=mode, param=param, participant=part,
                                trials=len(g), detection_rate=s_,
                                false_warning_rate=f_, precision=p_))
    return (pd.DataFrame(overall), pd.DataFrame(by_cond),
            pd.DataFrame(by_part))


def plot_threshold_curve(overall, by_cond, out_path, single=False):
    # Plot each tolerance mode on its own axes: fixed tau (px) and normalised
    # fraction of face width are different scales and must never be joined into
    # a single curve.
    modes = list(dict.fromkeys(overall["mode"]))     # preserve first-seen order
    n = max(len(modes), 1)
    fig, axes = plt.subplots(1, n, figsize=(6.0 * n, 4.2), squeeze=False)
    suffix = "  (single-session supplement)" if single else ""
    for ax, mode in zip(axes[0], modes):
        conds = sorted(by_cond[by_cond["mode"] == mode]["condition"].unique())
        colours = plt.cm.tab10(np.linspace(0, 1, max(len(conds), 1)))
        for cond, col in zip(conds, colours):
            g = by_cond[(by_cond["mode"] == mode) &
                        (by_cond["condition"] == cond)].sort_values("param")
            ax.plot(g["false_warning_rate"], g["detection_rate"], "-o",
                    color=col, label=cond, markersize=3)
        g = overall[overall["mode"] == mode].sort_values("param")
        ax.plot(g["false_warning_rate"], g["detection_rate"], "k--",
                label="overall", linewidth=2)
        ax.set_xlabel("False-warning rate (share of no-warn trials warned)")
        ax.set_ylabel("Detection rate (share of warn trials warned)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{mode} tolerance{suffix}\n(each point is one setting)",
                     fontsize=9)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Replay & threshold sweep on raw logs")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="results_replay")
    ap.add_argument("--terminate-on-limit", action="store_true",
                    help="apply the 3-warning session termination (normal web use)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sessions = load_recordings(args.logs)
    if not sessions:
        print(f"No log-only recordings with raw_dx found in '{args.logs}'.")
        print("Record one first:  python face_detector.py --eval author --record")
        print("Skipping threshold sweep (analyze_results.py results are unaffected).")
        return

    print(f"Loaded {len(sessions)} recorded session(s).")
    single = len(sessions) <= 1
    if single:
        print("Single session: the operating curve below is a single-session "
              "SUPPLEMENT, not a population estimate.")
    ov_f, bc_f, bp_f = sweep(sessions, "fixed", FIXED_TAU_GRID, args.terminate_on_limit)
    ov_n, bc_n, bp_n = sweep(sessions, "normalised", FRAC_GRID, args.terminate_on_limit)
    overall = pd.concat([ov_f, ov_n], ignore_index=True)
    by_cond = pd.concat([bc_f, bc_n], ignore_index=True)
    by_part = pd.concat([bp_f, bp_n], ignore_index=True)

    overall.to_csv(os.path.join(args.out, "sweep_overall.csv"), index=False)
    by_cond.to_csv(os.path.join(args.out, "sweep_by_condition.csv"), index=False)
    by_part.to_csv(os.path.join(args.out, "sweep_by_participant.csv"), index=False)
    plot_threshold_curve(overall, by_cond,
                         os.path.join(args.out, "fig_threshold_curve.png"),
                         single=single)

    pd.set_option("display.width", 200)
    print("\n=== Overall operating curve ===")
    print(overall.round(3).to_string(index=False))
    print(f"\nFiles written to '{args.out}/'")


if __name__ == "__main__":
    main()