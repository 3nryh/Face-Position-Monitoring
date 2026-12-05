"""
Benchmark the pretrained detector and the horizontal-displacement rule on the
Boston University (BU) head-tracking database (external, git-ignored under
data/bu/). Research-only: frames and ground truth are NEVER archived; only
aggregate tables/figures are published.

Ground-truth ``*.dat`` layout: leading 1-based frame index, then tx ty tz rx ry rz
(degrees; rx=pitch, ry=yaw, rz=roll; first frame zero). No readme ships with the
data, so this was verified empirically; `--print-gt PATH` dumps per-column ranges.

Outputs (default results_bu/): bu_frames.csv, table_detector_baseline.csv,
table_dx_vs_pose.csv, table_detection_by_yaw_bin.csv, and the three figures.

Usage:
  python benchmark_bu.py --print-gt data/bu/uniform-light/jam1.dat
  python benchmark_bu.py [--data data/bu] [--out results_bu] [--frame-step 1]
"""

import argparse
import os

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import face_detector as fd
from benchmark_dataset import _corr, assign_video_types, detection_by_yaw_bin, dx_vs_pose_table

VIDEO_EXTS = (".avi", ".mp4", ".mov", ".m4v", ".mpg", ".mpeg")


# --------------------------------------------------------------------------
# Ground-truth parsing (explicit, self-verifying)
# --------------------------------------------------------------------------
def load_gt(path):
    """Return (n, 6) array of [tx, ty, tz, roll, yaw, pitch].

    BU ``*.dat`` ground truth is whitespace-separated with a leading 1-based
    frame index, then 6 values in the magnetic-sensor order
    ``tx ty tz  rx ry rz`` (rx=pitch, ry=yaw, rz=roll; rotations in degrees).
    The first frame has zero rotation (reference pose).  This layout was verified
    empirically (no readme ships with the data): the leading column is the frame
    index, columns 1-3 are translations, columns 4-6 are rotations, and the
    middle rotation column (ry/yaw) carries the largest range.
    """
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 7:                 # drop the leading frame-index column
        arr = arr[:, 1:]
    if arr.shape[1] < 6:
        raise SystemExit(f"{path}: expected >=6 columns, got {arr.shape[1]}")
    arr = arr[:, :6]
    tx, ty, tz, pitch, yaw, roll = (arr[:, i] for i in range(6))
    return np.column_stack([tx, ty, tz, roll, yaw, pitch])


def print_gt(path):
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr[None, :]
    print(f"{path}: shape={arr.shape}"
          + ("  (leading frame-index column present)" if arr.shape[1] == 7 else ""))
    for i in range(arr.shape[1]):
        col = arr[:, i]
        print(f"  col {i}: min={col.min():.3f} max={col.max():.3f} "
              f"mean={col.mean():.3f}")


# --------------------------------------------------------------------------
# Discovery / per-video processing
# --------------------------------------------------------------------------
def list_sequences(root):
    """Return [(subject, video_path, gt_path)] for sequences that have a .dat.

    Each BU sequence ships as ``name.avi`` + ``name.mov`` + ``name.dat``; the
    .avi is preferred and the .mov ignored to avoid double-counting. The subject
    is the leading alphabetic part of the filename (e.g. jam1..jam9 -> 'jam').
    """
    out = []
    for dirpath, _dirs, files in os.walk(root):
        names = {f.rsplit(".", 1)[0]: f for f in files}
        for base in sorted(names):
            gt = os.path.join(dirpath, base + ".dat")
            if not os.path.isfile(gt):
                continue
            avi = os.path.join(dirpath, base + ".avi")
            mov = os.path.join(dirpath, base + ".mov")
            video = avi if os.path.isfile(avi) else (mov if os.path.isfile(mov) else None)
            if video is None:
                continue
            subject = "".join(ch for ch in base if ch.isalpha()) or "user"
            vid = os.path.relpath(video, root)        # unique across lighting folders
            out.append((subject, video, gt, vid))
    return out


def process_video(model, user, mp4, gt_path, frame_step, video_id, frontal_deg=10.0):
    """Detect faces, then set the reference from an explicit frontal segment.

    Many BU sequences do not start frontal (the tracker often misses the face in
    the first frame and the initial orientation differs from ground truth), so
    the reference is NOT the first detected frame.  Instead it is the first
    sampled frame that is both detected and near-frontal (all ground-truth
    angles within ``frontal_deg``).  ``dx`` is measured from that reference; the
    chosen reference frame is reported.  Falls back to the first detected frame
    (with a warning) if no frontal frame exists.
    """
    pose = load_gt(gt_path)                                 # tx ty tz roll yaw pitch
    cap = cv2.VideoCapture(mp4)
    det = []
    idx = 0
    size = fd.FRAME_SIZE[0]
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step == 0 and idx < len(pose):
            small = cv2.resize(frame, (size, size))
            dets = fd.find_faces_conf(small, model)
            tx, ty, tz, roll, yaw, pitch = (float(v) for v in pose[idx])
            if dets:
                (x1, y1, x2, y2), conf = fd.MonitoringSession._pick_face_conf(dets)
                det.append(dict(frame=idx, found=1, x1=x1, y1=y1, x2=x2, y2=y2,
                                face_w=x2 - x1, confidence=conf,
                                cx=fd.box_centre_x((x1, y1, x2, y2)),
                                tx=tx, ty=ty, tz=tz, roll=roll, yaw=yaw, pitch=pitch))
            else:
                det.append(dict(frame=idx, found=0, x1="", y1="", x2="", y2="",
                                face_w="", confidence="", cx=None,
                                tx=tx, ty=ty, tz=tz, roll=roll, yaw=yaw, pitch=pitch))
        idx += 1
    cap.release()

    # explicit frontal reference: first detected frame with small GT angles
    ref = None
    for d in det:
        if d["found"] and max(abs(d["roll"]), abs(d["yaw"]), abs(d["pitch"])) <= frontal_deg:
            ref = d
            break
    if ref is None:                                   # fallback + warn
        for d in det:
            if d["found"]:
                ref = d
                break
        if ref is not None:
            print(f"  WARNING {os.path.basename(mp4)}: no frontal frame <= {frontal_deg} deg; "
                  f"using first detected frame {ref['frame']} as reference")
    ref_cx = ref["cx"] if ref else None
    ref_frame = ref["frame"] if ref else -1

    rows = []
    for d in det:
        rows.append(dict(user=user, video=video_id, frame=d["frame"],
                         found=d["found"], x1=d["x1"], y1=d["y1"], x2=d["x2"], y2=d["y2"],
                         face_w=d["face_w"], confidence=d["confidence"],
                         dx=(d["cx"] - ref_cx) if (d["found"] and ref_cx is not None) else "",
                         tx=d["tx"], ty=d["ty"], tz=d["tz"],
                         roll=d["roll"], yaw=d["yaw"], pitch=d["pitch"],
                         ref_frame=ref_frame))
    return rows


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="BU head-tracking benchmark")
    ap.add_argument("--print-gt", metavar="PATH",
                    help="dump a ground-truth file's shape and column ranges, then exit")
    ap.add_argument("--data", default=os.path.join(fd.BASE_DIR, "data", "bu"))
    ap.add_argument("--out", default="results_bu")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--users", type=int, default=0)
    ap.add_argument("--videos-per-user", type=int, default=0)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()

    if args.print_gt:
        print_gt(args.print_gt)
        return

    os.makedirs(args.out, exist_ok=True)
    frames_csv = os.path.join(args.out, "bu_frames.csv")
    numeric_cols = ("face_w", "confidence", "dx", "tx", "ty", "tz", "roll", "yaw", "pitch")

    if args.reuse and os.path.isfile(frames_csv):
        print(f"Reusing {frames_csv}")
        df = pd.read_csv(frames_csv)
        for c in numeric_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
    else:
        if not os.path.isdir(args.data):
            print(f"BU data not found: {args.data}")
            print("Download the BU head-tracking database (research-only) into data/bu/raw/.")
            return
        seqs = list_sequences(args.data)
        if args.users:
            keep = sorted({s[0] for s in seqs})[:args.users]
            seqs = [s for s in seqs if s[0] in keep]
        if args.videos_per_user:
            seen, lim = {}, []
            for s in seqs:
                seen[s[0]] = seen.get(s[0], 0) + 1
                if seen[s[0]] <= args.videos_per_user:
                    lim.append(s)
            seqs = lim
        print(f"Sequences: {len(seqs)}  frame-step={args.frame_step}")
        if seqs:
            print(f"First ground-truth file: {seqs[0][2]}")
            print_gt(seqs[0][2])
        model = fd.get_face_detector()
        all_rows = []
        for i, (user, mp4, gt, vid) in enumerate(seqs, 1):
            all_rows.extend(process_video(model, user, mp4, gt, args.frame_step, vid))
            if i % 10 == 0:
                print(f"  processed {i}/{len(seqs)} sequences")
        df = pd.DataFrame(all_rows)
        for c in numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df.to_csv(frames_csv, index=False)

    df["video_type"] = assign_video_types(df)
    print("Dominant-axis video counts:",
          df.groupby("video_type")["video"].nunique().to_dict())

    # detector baseline
    base_rows = []
    for user, g in df.groupby("user"):
        found = g[g["found"] == 1]
        base_rows.append(dict(scope=user, frames=len(g), detected=len(found),
                              detection_rate=len(found) / len(g) if len(g) else np.nan,
                              mean_conf=found["confidence"].mean() if len(found) else np.nan,
                              median_conf=found["confidence"].median() if len(found) else np.nan))
    found = df[df["found"] == 1]
    base_rows.append(dict(scope="OVERALL", frames=len(df), detected=len(found),
                          detection_rate=len(found) / len(df) if len(df) else np.nan,
                          mean_conf=found["confidence"].mean() if len(found) else np.nan,
                          median_conf=found["confidence"].median() if len(found) else np.nan))
    base = pd.DataFrame(base_rows)
    base.to_csv(os.path.join(args.out, "table_detector_baseline.csv"), index=False)

    pose = dx_vs_pose_table(df)
    pose.to_csv(os.path.join(args.out, "table_dx_vs_pose.csv"), index=False)
    yawbin = detection_by_yaw_bin(df)
    yawbin.to_csv(os.path.join(args.out, "table_detection_by_yaw_bin.csv"), index=False)

    # figures
    both = df[(df["found"] == 1) & df["dx"].notna() & df["yaw"].notna()]
    if len(both):
        samp = both if len(both) <= 4000 else both.sample(4000, random_state=1)
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
        axes[0].scatter(samp["tx"], samp["dx"], s=4, alpha=0.4, color="#2b6cb0")
        axes[0].axhline(0, color="k", linewidth=0.6)
        axes[0].set_xlabel("Ground-truth Tx (translation)")
        axes[0].set_ylabel("Horizontal face-box dx (px)")
        axes[0].set_title(f"dx vs Tx (r = {_corr(samp['dx'], samp['tx']):.2f})", fontsize=9)
        axes[1].scatter(samp["yaw"], samp["dx"], s=4, alpha=0.4, color="#c53030")
        axes[1].axhline(0, color="k", linewidth=0.6)
        axes[1].set_xlabel("Ground-truth yaw (deg)")
        axes[1].set_ylabel("Horizontal face-box dx (px)")
        axes[1].set_title(f"dx vs yaw (r = {_corr(samp['dx'], samp['yaw']):.2f})", fontsize=9)
        fig.suptitle("BU: horizontal face-box displacement vs head motion", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig_dx_vs_pose.png"), dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    b = base[base["scope"] != "OVERALL"]
    ax.bar(b["scope"], b["detection_rate"], color="#2b6cb0")
    ax.set_ylabel("Detection rate"); ax.set_ylim(0, 1.05)
    ax.set_title("Pretrained detector baseline on BU (per user)", fontsize=9)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_detection_by_user.png"), dpi=300)
    plt.close(fig)

    if len(yawbin):
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        ax.bar(yawbin["yaw_bin"], yawbin["detection_rate"], color="#2b6cb0")
        ax.set_xlabel("|yaw| bin (deg)"); ax.set_ylabel("Detection rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("BU: detection rate by |yaw| bin", fontsize=9)
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig_detection_by_yaw_bin.png"), dpi=300)
        plt.close(fig)

    pd.set_option("display.width", 200)
    print("\n=== Detector baseline ==="); print(base.round(3).to_string(index=False))
    print("\n=== dx vs pose ==="); print(pose.round(3).to_string(index=False))
    print("\n=== detection by |yaw| bin ==="); print(yawbin.round(3).to_string(index=False))
    print(f"\nFiles written to '{args.out}/'")


if __name__ == "__main__":
    main()