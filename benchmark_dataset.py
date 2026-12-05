"""
Benchmark the pretrained detector and the horizontal-displacement rule on the
UPNA head-pose database (external, git-ignored under data/). This is a BASELINE
and a characterisation of the core limit (a turn and a lean move the 2D box the
same way), NOT evidence for the method.

Frames are resized to 300x300 before detection (dx in rule-space). Ground-truth
``*_groundtruth3D.txt`` columns are Tx Ty Tz Roll Yaw Pitch (Tx col 0, Yaw col 4).
Videos are typed by dominant motion axis; dx is correlated with Tx and Yaw per
user and pooled; detection is reported per |yaw| bin.

Outputs (default results_dataset/): dataset_frames.csv, table_detector_baseline.csv,
table_dx_vs_pose.csv, table_detection_by_yaw_bin.csv, table_video_types.csv,
fig_dx_vs_pose.png, fig_detection_by_user.png, fig_detection_by_yaw_bin.png.
"""

import argparse
import glob
import os

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import face_detector as fd


# --------------------------------------------------------------------------
# Discovery / parsing
# --------------------------------------------------------------------------
def discover_root(data):
    """Find the directory that directly contains User_* folders."""
    if not os.path.isdir(data):
        raise SystemExit(f"Data path not found: {data}")
    for root, dirs, _files in os.walk(data):
        if any(d.lower().startswith("user_") for d in dirs):
            return root
    raise SystemExit(f"No User_* folders found under {data}")


def list_videos(root):
    """Return [(user, video_path, gt3d_path)] for every video."""
    out = []
    for user_dir in sorted(glob.glob(os.path.join(root, "User_*"))):
        user = os.path.basename(user_dir)
        for mp4 in sorted(glob.glob(os.path.join(user_dir, "*.mp4"))):
            gt = mp4[:-4] + "_groundtruth3D.txt"
            if os.path.isfile(gt):
                out.append((user, mp4, gt))
    return out


def load_pose(gt_path):
    """Ground-truth pose per frame.

    UPNA ``*_groundtruth3D.txt`` columns are ``Tx Ty Tz Roll Yaw Pitch``
    (translations in mm, rotations in degrees).  Returns an (n, 6) array.
    """
    arr = np.loadtxt(gt_path)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


# --------------------------------------------------------------------------
# Per-video processing
# --------------------------------------------------------------------------
def process_video(model, user, mp4, gt_path, frame_step):
    pose = load_pose(gt_path)
    cap = cv2.VideoCapture(mp4)
    rows = []
    ref_cx = None
    idx = 0
    size = fd.FRAME_SIZE[0]                     # 300 -> dx in 300-px space
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step == 0 and idx < len(pose):
            small = cv2.resize(frame, (size, size))   # match the live rule's space
            dets = fd.find_faces_conf(small, model)
            tx, ty, tz, roll, yaw, pitch = (float(v) for v in pose[idx][:6])
            if dets:
                (x1, y1, x2, y2), conf = fd.MonitoringSession._pick_face_conf(dets)
                cx = fd.box_centre_x((x1, y1, x2, y2))
                if ref_cx is None:
                    ref_cx = cx
                rows.append(dict(user=user, video=os.path.basename(mp4), frame=idx,
                                 found=1, x1=x1, y1=y1, x2=x2, y2=y2,
                                 face_w=x2 - x1, confidence=conf,
                                 dx=cx - ref_cx,
                                 tx=tx, ty=ty, tz=tz, roll=roll, yaw=yaw, pitch=pitch))
            else:
                rows.append(dict(user=user, video=os.path.basename(mp4), frame=idx,
                                 found=0, x1="", y1="", x2="", y2="", face_w="",
                                 confidence="", dx="",
                                 tx=tx, ty=ty, tz=tz, roll=roll, yaw=yaw, pitch=pitch))
        idx += 1
    cap.release()
    return rows


# --------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------
def _corr(a, b):
    """Pearson r, or NaN if either series is empty / constant."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 3 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def video_type_detail(df, margin=2.5):
    """Per-video dominant-axis typing table (the 'confusion' against structure).

    The UPNA ``readme.txt`` documents only the *filename* convention
    (``user_NN_video_NN``) and the ground-truth column order; it does **not**
    label which video number is which guided motion, so there is no external
    per-video label to score against.  We therefore type each video from its
    ground-truth ranges and expose every intermediate quantity so the typing
    can be audited by hand: per-axis peak-to-peak range, the median-normalised
    range, the top-two ratio, the assigned axis (or 'mixed'), and the user.
    """
    cols = ["tx", "ty", "tz", "roll", "yaw", "pitch"]
    rng = df.groupby("video")[cols].agg(lambda s: s.max() - s.min())
    scale = rng.median(axis=0).replace(0, np.nan)     # per-axis typical range
    nrng = (rng / scale).fillna(0.0)                  # unit-free; zero-range -> 0
    dom = nrng.idxmax(axis=1)
    ordered = np.sort(nrng.to_numpy(), axis=1)
    ratio = ordered[:, -1] / (ordered[:, -2] + 1e-9)
    dom = dom.where(pd.Series(ratio, index=rng.index) >= margin, "mixed")
    detail = rng.rename(columns={c: f"range_{c}" for c in cols})
    for c in cols:
        detail[f"nrange_{c}"] = nrng[c]
    detail["top2_ratio"] = ratio
    detail["video_type"] = dom
    detail["user"] = df.groupby("video")["user"].first()
    return detail.reset_index()


def assign_video_types(df, margin=2.5):
    """Label each video by its **dominant motion axis**, or 'mixed'.

    UPNA filenames carry no type label (see :func:`video_type_detail`).  A yaw
    threshold would select videos on the very variable we correlate (bias), so
    instead we take, per video, the ground-truth axis with the largest
    peak-to-peak range.  Because translations are in millimetres (hundreds) and
    rotations in degrees (tens), raw ranges are not comparable, so each axis's
    range is **normalised by its median range across videos** before
    comparison.  A video is 'mixed' (free movement) when the top normalised
    range is not at least ``margin`` times the second, and such videos are
    excluded from the per-axis analysis.  Guided single-axis videos yield ~10
    videos per axis.
    """
    detail = video_type_detail(df, margin)
    return df["video"].map(detail.set_index("video")["video_type"])


def dx_vs_pose_table(df):
    """Correlations of dx with Tx and Yaw: overall, per type, per user."""
    rows = []

    def add(scope, g):
        both = g[(g["found"] == 1) & g["dx"].notna() & g["yaw"].notna()]
        rows.append(dict(
            scope=scope, n_frames=len(both),
            corr_dx_tx=_corr(both["dx"], both["tx"]),
            corr_dx_yaw=_corr(both["dx"], both["yaw"]),
            corr_absdx_abstx=_corr(both["dx"].abs(), both["tx"].abs()),
            corr_absdx_absyaw=_corr(both["dx"].abs(), both["yaw"].abs())))

    add("OVERALL", df)
    for vtype, g in df.groupby("video_type"):
        if vtype == "mixed":                          # free movement: excluded
            continue
        add(f"axis={vtype}", g)
    for user, g in df.groupby("user"):
        add(f"user={user}", g)
    # pure-turn robustness: per-user correlation within each user's yaw-dominant
    # video (each user has exactly one), so the yaw result is not pooled-only.
    yaw_g = df[df["video_type"] == "yaw"]
    for user, g in yaw_g.groupby("user"):
        add(f"user={user}:yaw", g)
    return pd.DataFrame(rows)


def detection_by_yaw_bin(df, bins=(0, 5, 10, 20, 30, 45, 60, 90)):
    """Detection rate per |yaw| bin (face-loss-at-large-yaw check)."""
    yaw = df["yaw"].abs()
    edges = list(bins)
    idx = np.digitize(yaw, edges[1:-1], right=False)
    rows = []
    for b in range(len(edges) - 1):
        g = df[idx == b]
        if not len(g):
            continue
        rows.append(dict(yaw_bin=f"{edges[b]}-{edges[b + 1]}",
                         n_frames=len(g), detected=int(g["found"].sum()),
                         detection_rate=float(g["found"].mean())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="UPNA detector + dx-vs-pose benchmark")
    ap.add_argument("--data", default=os.path.join(fd.BASE_DIR, "data", "upna", "raw"))
    ap.add_argument("--out", default="results_dataset")
    ap.add_argument("--users", type=int, default=0, help="limit number of users (0 = all)")
    ap.add_argument("--videos-per-user", type=int, default=0, help="limit videos/user (0 = all)")
    ap.add_argument("--frame-step", type=int, default=1, help="process every Nth frame (1 = 30 fps timing)")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse an existing dataset_frames.csv instead of reprocessing")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames_csv = os.path.join(args.out, "dataset_frames.csv")
    numeric_cols = ("face_w", "confidence", "dx",
                    "tx", "ty", "tz", "roll", "yaw", "pitch")
    if args.reuse and os.path.isfile(frames_csv):
        print(f"Reusing {frames_csv}")
        df = pd.read_csv(frames_csv)
        for c in numeric_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "tx" not in df.columns:
            raise SystemExit("--reuse needs a dataset_frames.csv with pose columns; "
                             "re-run without --reuse.")
        root = "(reuse)"
        videos = []
    else:
        root = discover_root(args.data)
        videos = list_videos(root)
        if args.users:
            keep = sorted({v[0] for v in videos})[:args.users]
            videos = [v for v in videos if v[0] in keep]
        if args.videos_per_user:
            seen, lim = {}, []
            for v in videos:
                seen[v[0]] = seen.get(v[0], 0) + 1
                if seen[v[0]] <= args.videos_per_user:
                    lim.append(v)
            videos = lim
        print(f"Root: {root}\nVideos: {len(videos)}  frame-step={args.frame_step}")

        model = fd.get_face_detector()
        all_rows = []
        for i, (user, mp4, gt) in enumerate(videos, 1):
            all_rows.extend(process_video(model, user, mp4, gt, args.frame_step))
            if i % 10 == 0:
                print(f"  processed {i}/{len(videos)} videos")
        df = pd.DataFrame(all_rows)
        for c in numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # video dominant motion axis (largest ground-truth range per video)
    vdetail = video_type_detail(df)
    vdetail.to_csv(os.path.join(args.out, "table_video_types.csv"), index=False)
    df["video_type"] = df["video"].map(vdetail.set_index("video")["video_type"])
    # write the per-frame sample only after video_type is attached, so downstream
    # replays can read the axis label straight from the CSV.
    df.to_csv(frames_csv, index=False)
    type_counts = df.groupby("video_type")["video"].nunique().to_dict()
    print(f"Dominant-axis video counts: {type_counts}")
    print("Video typing (see table_video_types.csv):")
    print(vdetail[["user", "video", "video_type", "top2_ratio"]].to_string(index=False))

    # ---- detector baseline (per user + overall) --------------------------
    base_rows = []
    for user, g in df.groupby("user"):
        found = g[g["found"] == 1]
        base_rows.append(dict(scope=user, frames=len(g), detected=len(found),
                              detection_rate=len(found) / len(g) if len(g) else np.nan,
                              mean_conf=found["confidence"].mean() if len(found) else np.nan,
                              median_conf=found["confidence"].median() if len(found) else np.nan))
    tot = df
    found = tot[tot["found"] == 1]
    base_rows.append(dict(scope="OVERALL", frames=len(tot), detected=len(found),
                          detection_rate=len(found) / len(tot) if len(tot) else np.nan,
                          mean_conf=found["confidence"].mean() if len(found) else np.nan,
                          median_conf=found["confidence"].median() if len(found) else np.nan))
    base = pd.DataFrame(base_rows)
    base.to_csv(os.path.join(args.out, "table_detector_baseline.csv"), index=False)

    # ---- dx vs pose (Tx translation, Yaw rotation) -----------------------
    pose = dx_vs_pose_table(df)
    pose.to_csv(os.path.join(args.out, "table_dx_vs_pose.csv"), index=False)

    # ---- detection rate by |yaw| bin -------------------------------------
    yawbin = detection_by_yaw_bin(df)
    yawbin.to_csv(os.path.join(args.out, "table_detection_by_yaw_bin.csv"), index=False)

    # ---- figures (300 dpi) -----------------------------------------------
    both = df[(df["found"] == 1) & df["dx"].notna() & df["yaw"].notna()]
    if len(both):
        samp = both if len(both) <= 4000 else both.sample(4000, random_state=1)
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
        axes[0].scatter(samp["tx"], samp["dx"], s=4, alpha=0.4, color="#2b6cb0")
        axes[0].axhline(0, color="k", linewidth=0.6)
        axes[0].set_xlabel("Ground-truth Tx (mm, translation)")
        axes[0].set_ylabel("Horizontal face-box dx (px)")
        axes[0].set_title(f"dx vs Tx (r = {_corr(samp['dx'], samp['tx']):.2f})",
                          fontsize=9)
        axes[1].scatter(samp["yaw"], samp["dx"], s=4, alpha=0.4, color="#c53030")
        axes[1].axhline(0, color="k", linewidth=0.6)
        axes[1].set_xlabel("Ground-truth yaw (deg, rotation)")
        axes[1].set_ylabel("Horizontal face-box dx (px)")
        axes[1].set_title(f"dx vs yaw (r = {_corr(samp['dx'], samp['yaw']):.2f})",
                          fontsize=9)
        fig.suptitle("Horizontal face-box displacement vs ground-truth head motion",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig_dx_vs_pose.png"), dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    b = base[base["scope"] != "OVERALL"]
    ax.bar(b["scope"], b["detection_rate"], color="#2b6cb0")
    ax.set_ylabel("Detection rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Pretrained detector baseline on UPNA (per user)", fontsize=9)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_detection_by_user.png"), dpi=300)
    plt.close(fig)

    if len(yawbin):
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        ax.bar(yawbin["yaw_bin"], yawbin["detection_rate"], color="#2b6cb0")
        ax.set_xlabel("|yaw| bin (deg)")
        ax.set_ylabel("Detection rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Detection rate by |yaw| bin (face loss at large yaw)", fontsize=9)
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