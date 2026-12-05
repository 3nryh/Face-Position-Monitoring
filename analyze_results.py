"""
Turn evaluation logs (logs/eval_*.csv) into the tables and figures for the
Results section.  Nothing here is simulated: every number comes from the logs
written by `python face_detector.py --eval <ID>`.

Usage:  python analyze_results.py [--logs logs] [--out results]
"""

import argparse
import glob
import math
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAUSE_TOTAL_S = 3.0      # message (2 s) + pause (1 s): the detector is blind during this time
MIN_BOOTSTRAP_PARTICIPANTS = 5   # below this, report no bootstrap interval (too few people)


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """95 % Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_sessions(log_dir):
    frames, skipped = [], []
    for path in sorted(glob.glob(os.path.join(log_dir, "eval_*.csv"))):
        df = pd.read_csv(path)
        if not (df["event"] == "session_end").any() or \
           df.loc[df["event"] == "session_end", "detail"].iloc[-1] != "eval_complete":
            skipped.append(os.path.basename(path))
            continue
        frames.append(df)
    if not frames:
        raise SystemExit(f"No completed evaluation logs found in '{log_dir}'. "
                         f"Run face_detector.py --eval first. Skipped: {skipped}")
    return pd.concat(frames, ignore_index=True), skipped


def load_record_frames(log_dir):
    """Frame rows from log-only recordings (record_*.csv) for latency stats."""
    frames = []
    for path in sorted(glob.glob(os.path.join(log_dir, "record_*.csv"))):
        d = pd.read_csv(path)
        if "event" in d.columns:
            frames.append(d[d["event"] == "frame"])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_trials(df):
    rows = []
    for sid, s in df.groupby("session_id"):
        warns = s[s["event"] == "warning"]
        warn_t = warns["t"].to_numpy()
        warn_type = warns["detail"].astype(str).to_numpy()
        starts = s[s["event"] == "trial_start"].sort_values("t")
        for _, r in starts.iterrows():
            t0, t1 = r["t"], r["t"] + 7.0   # ACTION_S in face_detector.py
            # window end from the matching trial_end row
            end = s[(s["event"] == "trial_end") & (s["detail"] == r["detail"])]["t"]
            if len(end):
                t1 = float(end.iloc[0])
            in_win = (warn_t >= t0) & (warn_t <= t1)
            types = warn_type[in_win]
            carry = bool(((warn_t < t0) & (warn_t > t0 - PAUSE_TOTAL_S)).any())
            rows.append(dict(
                session_id=sid, participant=r["participant"], lighting=r["lighting"],
                seating=r["seating"], condition=r["condition"], expected=int(r["expected"]),
                n_warnings=int(in_win.sum()), warned=int(in_win.sum() > 0),
                delay_s=(warn_t[in_win][0] - t0) if in_win.any() else np.nan,
                duration_s=t1 - t0, carryover=carry,
                n_left=int((types == "left").sum()),
                n_right=int((types == "right").sum()),
                n_absent=int((types == "absent").sum())))
    return pd.DataFrame(rows)


def participant_bootstrap(trials, n_boot=10000, seed=1):
    """Resample PARTICIPANTS (not trials) because trials from one person are not independent."""
    rng = np.random.default_rng(seed)
    ids = trials["participant"].unique()
    groups = {p: g for p, g in trials.groupby("participant")}
    sens, spec = [], []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        t = pd.concat([groups[p] for p in pick])
        pos, neg = t[t["expected"] == 1], t[t["expected"] == 0]
        if len(pos) and len(neg):
            sens.append(pos["warned"].mean())
            spec.append(1 - neg["warned"].mean())
    f = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
    return f(sens), f(spec)


def overall_metrics(trials, n_part):
    """Confusion-matrix metrics for a trial subset (optionally excluding carryover).

    With a single participant the design is a demonstration, not a study: we
    report COUNTS only (trials with / without a warning) and suppress rates,
    Wilson intervals and the participant bootstrap, because a proportion from one
    person has no population to generalise to.
    """
    single_user = n_part < 2
    pos, neg = trials[trials["expected"] == 1], trials[trials["expected"] == 0]
    TP, FN = int(pos["warned"].sum()), int((1 - pos["warned"]).sum())
    FP, TN = int(neg["warned"].sum()), int((1 - neg["warned"]).sum())
    trials_with_warning = TP + FP
    trials_without_warning = FN + TN
    if single_user:
        nan = float("nan")
        return dict(
            TP=TP, FN=FN, FP=FP, TN=TN,
            trials_with_warning=trials_with_warning,
            trials_without_warning=trials_without_warning,
            sensitivity=nan, specificity=nan, precision=nan, F1=nan, accuracy=nan,
            sens_wilson_low=nan, sens_wilson_high=nan,
            spec_wilson_low=nan, spec_wilson_high=nan,
            sens_boot_low=nan, sens_boot_high=nan,
            spec_boot_low=nan, spec_boot_high=nan,
            median_detection_delay_s=pos["delay_s"].median(),
            trials_with_carryover=int(trials["carryover"].sum()))
    sens, spec = TP / max(TP + FN, 1), TN / max(TN + FP, 1)
    prec = TP / max(TP + FP, 1)
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else float("nan")
    acc = (TP + TN) / len(trials) if len(trials) else float("nan")
    if n_part >= MIN_BOOTSTRAP_PARTICIPANTS:
        (s_lo, s_hi), (p_lo, p_hi) = participant_bootstrap(trials)
    else:
        (s_lo, s_hi), (p_lo, p_hi) = (np.nan,) * 2, (np.nan,) * 2
    return dict(
        TP=TP, FN=FN, FP=FP, TN=TN,
        trials_with_warning=trials_with_warning,
        trials_without_warning=trials_without_warning,
        sensitivity=sens, specificity=spec,
        precision=prec, F1=f1, accuracy=acc,
        sens_wilson_low=wilson(TP, TP + FN)[0], sens_wilson_high=wilson(TP, TP + FN)[1],
        spec_wilson_low=wilson(TN, TN + FP)[0], spec_wilson_high=wilson(TN, TN + FP)[1],
        sens_boot_low=s_lo, sens_boot_high=s_hi, spec_boot_low=p_lo, spec_boot_high=p_hi,
        median_detection_delay_s=pos["delay_s"].median(),
        trials_with_carryover=int(trials["carryover"].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, skipped = load_sessions(args.logs)
    trials = build_trials(df)
    n_part = trials["participant"].nunique()
    print(f"\nSessions used: {df['session_id'].nunique()}  | participants: {n_part}  | "
          f"trials: {len(trials)}  | skipped incomplete: {len(skipped)}")
    env = df[df["event"] == "session_start"]["detail"].iloc[0]
    print(f"Environment (first session): {env}")

    # ---------------- per-condition table ---------------------------------
    single_user = n_part < 2
    rows = []
    for cond, g in trials.groupby("condition"):
        k, n = int(g["warned"].sum()), len(g)
        lo, hi = (float("nan"), float("nan")) if single_user else wilson(k, n)
        rows.append(dict(condition=cond, should_warn=int(g["expected"].iloc[0]), trials=n,
                         trials_with_warning=k, rate=k / n, ci_low=lo, ci_high=hi,
                         median_delay_s=g["delay_s"].median(),
                         iqr_delay_s=(g["delay_s"].quantile(.75) - g["delay_s"].quantile(.25))
                         if g["delay_s"].notna().any() else np.nan,
                         warnings_per_trial=g["n_warnings"].mean()))
    by_cond = pd.DataFrame(rows).sort_values(["should_warn", "condition"], ascending=[False, True])
    by_cond.to_csv(os.path.join(args.out, "table_by_condition.csv"), index=False)

    # ---------------- warning type (left / right / absent) by condition ----
    wt_rows = []
    for cond, g in trials.groupby("condition"):
        wt_rows.append(dict(
            condition=cond, should_warn=int(g["expected"].iloc[0]), trials=len(g),
            warnings=int(g["n_warnings"].sum()),
            left=int(g["n_left"].sum()), right=int(g["n_right"].sum()),
            absent=int(g["n_absent"].sum())))
    by_type = pd.DataFrame(wt_rows).sort_values(
        ["should_warn", "condition"], ascending=[False, True])
    by_type.to_csv(os.path.join(args.out, "table_warning_type_by_condition.csv"), index=False)

    # ---------------- overall confusion-matrix metrics --------------------
    overall = pd.DataFrame([overall_metrics(trials, n_part)])
    overall.to_csv(os.path.join(args.out, "table_overall.csv"), index=False)

    # same metrics with carryover trials removed (robustness check)
    no_carry = trials[~trials["carryover"]]
    overall_nc = pd.DataFrame([overall_metrics(no_carry, n_part)])
    overall_nc.to_csv(os.path.join(args.out, "table_overall_no_carryover.csv"), index=False)

    # false warnings per minute of "should NOT warn" time
    neg = trials[trials["expected"] == 0]
    neg_minutes = neg["duration_s"].sum() / 60
    fw_per_min = neg["n_warnings"].sum() / neg_minutes if neg_minutes else float("nan")

    # ---------------- by lighting / seating -------------------------------
    cond_rows = []
    for col in ("lighting", "seating"):
        for val, g in trials.groupby(col):
            p, n_ = g[g["expected"] == 1], g[g["expected"] == 0]
            cond_rows.append(dict(factor=col, level=val, trials=len(g),
                                  sensitivity=p["warned"].mean() if len(p) else np.nan,
                                  false_warning_trial_rate=n_["warned"].mean() if len(n_) else np.nan))
    pd.DataFrame(cond_rows).to_csv(os.path.join(args.out, "table_by_lighting_seating.csv"), index=False)

    # ---------------- per-participant -------------------------------------
    # Written with an explicit loop (not groupby.apply(include_groups=...)) so it
    # works on pandas < 2.2 and >= 2.2 alike.
    per_rows = []
    for part, g in trials.groupby("participant"):
        pos, neg = g[g["expected"] == 1], g[g["expected"] == 0]
        per_rows.append(dict(
            participant=part, trials=len(g),
            sensitivity=pos["warned"].mean() if len(pos) else np.nan,
            false_warning_trial_rate=neg["warned"].mean() if len(neg) else np.nan))
    per_p = pd.DataFrame(per_rows)
    per_p.to_csv(os.path.join(args.out, "table_per_participant.csv"), index=False)

    # ---------------- performance -----------------------------------------
    # Behavioural tables use eval_* logs; latency also includes record_* frames
    # (which carry capture->decision e2e_ms).
    rec = load_record_frames(args.logs)
    fr = pd.concat([df[df["event"] == "frame"], rec], ignore_index=True)
    proc = fr["proc_ms"].dropna()
    e2e = fr["e2e_ms"].dropna() if "e2e_ms" in fr.columns else pd.Series(dtype=float)
    fps_vals = []
    for _, s in fr.groupby("session_id"):
        d = np.diff(s["t"].to_numpy())
        d = d[(d > 0) & (d < 1.0)]            # drop the 3 s warning pauses
        if len(d):
            fps_vals.append(1.0 / d.mean())
    sysrows = df[df["event"] == "sys"]
    perf = pd.DataFrame([dict(
        frames=len(fr), proc_ms_mean=proc.mean(), proc_ms_sd=proc.std(),
        proc_ms_median=proc.median(), proc_ms_p95=proc.quantile(.95),
        e2e_ms_mean=e2e.mean() if len(e2e) else np.nan,
        e2e_ms_median=e2e.median() if len(e2e) else np.nan,
        e2e_ms_p95=e2e.quantile(.95) if len(e2e) else np.nan,
        fps_mean=np.mean(fps_vals) if fps_vals else np.nan,
        cpu_pct_mean=sysrows["cpu_pct"].mean() if len(sysrows) else np.nan,
        cpu_pct_max=sysrows["cpu_pct"].max() if len(sysrows) else np.nan,
        rss_mb_mean=sysrows["rss_mb"].mean() if len(sysrows) else np.nan,
        rss_mb_max=sysrows["rss_mb"].max() if len(sysrows) else np.nan)])
    perf.to_csv(os.path.join(args.out, "table_performance.csv"), index=False)

    # ---------------- figures (300 dpi) -----------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(by_cond))
    colours = ["#2b6cb0" if s else "#c05621" for s in by_cond["should_warn"]]
    yerr = None if single_user else [
        np.clip(by_cond["rate"] - by_cond["ci_low"], 0, None),
        np.clip(by_cond["ci_high"] - by_cond["rate"], 0, None)]
    ax.bar(x, by_cond["rate"], color=colours, yerr=yerr, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(by_cond["condition"], rotation=30, ha="right")
    ax.set_ylabel("Share of trials with ≥1 warning")
    ax.set_ylim(0, 1.05)
    ax.set_title("Blue: warning expected. Orange: no warning expected." +
                 ("" if single_user else " Bars: 95% Wilson CI"), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_warning_rate_by_condition.png"), dpi=300)
    plt.close(fig)

    # warning TYPE (left / right / absent) by condition, stacked
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    xt = np.arange(len(by_type))
    ax.bar(xt, by_type["left"], label="left", color="#2b6cb0")
    ax.bar(xt, by_type["right"], bottom=by_type["left"], label="right", color="#c05621")
    ax.bar(xt, by_type["absent"], bottom=by_type["left"] + by_type["right"],
           label="absent", color="#718096")
    ax.set_xticks(xt)
    ax.set_xticklabels(by_type["condition"], rotation=30, ha="right")
    ax.set_ylabel("Warnings in trial window")
    ax.set_title("Warning type by condition (left / right / absent)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_warning_type_by_condition.png"), dpi=300)
    plt.close(fig)

    # latency histogram: capture->decision (e2e) vs detector inference (proc)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bins = 40
    if len(e2e):
        ax.hist(e2e, bins=bins, alpha=0.6, color="#2b6cb0",
                label=f"capture→decision (median {e2e.median():.1f} ms)")
    if len(proc):
        ax.hist(proc, bins=bins, alpha=0.6, color="#c05621",
                label=f"detector inference (median {proc.median():.1f} ms)")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Frames")
    ax.set_title("Latency: capture-to-decision vs detector inference", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_latency_histogram.png"), dpi=300)
    plt.close(fig)

    # ---------------- console summary (copy into the paper) ----------------
    pd.set_option("display.width", 200)
    print("\n=== By condition ===");   print(by_cond.round(3).to_string(index=False))
    print("\n=== Overall ===");        print(overall.round(3).T.to_string(header=False))
    print(f"\nFalse warnings per minute of no-warning-expected time: {fw_per_min:.2f}")
    print("\n=== Performance ===");    print(perf.round(2).T.to_string(header=False))
    print(f"\nFiles written to '{args.out}/'")


if __name__ == "__main__":
    main()
