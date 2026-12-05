"""
Offline turn-cue analysis (weakness-2), evaluated per dataset.

A "turn" frame is |yaw| >= theta (several theta reported, none chosen post hoc).
Two negative sets: lean (non-yaw guided videos) is the PRIMARY result (a turn and
a lean move the box the same way); rest (near-neutral) is a SANITY CHECK only
(turn-vs-rest AUC is trivially high because dx is zero at rest by construction).

Cues are oriented so HIGHER = more turn-like: |dx|/ref_w, 1-confidence,
1-width_ratio, not_found (strongest), combined. Lost-face frames are included.
Each cue is scored by AUC; the operating point is leave-one-user-out at 5% false
warnings on train negatives. Offline-evaluated, NOT deployed.

Usage:
  python turn_cues.py --frames results_dataset/dataset_frames.csv --dataset UPNA
  python turn_cues.py --frames results_bu/bu_frames.csv        --dataset BU
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_dataset import assign_video_types

THETAS = (10, 15, 20, 30)
FWR_TARGET = 0.05
TX_REST_MM = 20.0          # |Tx - Tx_start| below this (and small yaw) = rest
NOT_FOUND_WEIGHT = 5.0     # missing face dominates the combined score
CUES = ("abs_dx_norm", "inv_conf", "inv_width", "not_found", "combined")
Z_CUES = ("abs_dx_norm", "inv_conf", "inv_width")


def auc(pos, neg):
    """Mann-Whitney AUC with tie averaging."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos = pos[~np.isnan(pos)]
    neg = neg[~np.isnan(neg)]
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return float("nan")
    data = np.concatenate([pos, neg])
    order = np.argsort(data, kind="mergesort")
    s = data[order]
    ranks = np.empty(len(data), float)
    i = 0
    while i < len(data):
        j = i
        while j + 1 < len(data) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return (ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def build_cues(df):
    df = df.copy()
    for c in ("face_w", "confidence", "dx", "yaw", "tx"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    ref_w = df[df["found"] == 1].groupby("video")["face_w"].median()
    df["ref_w"] = df["video"].map(ref_w)
    df["abs_dx_norm"] = df["dx"].abs() / df["ref_w"]
    df["inv_conf"] = 1.0 - df["confidence"]
    df["inv_width"] = 1.0 - df["face_w"] / df["ref_w"]
    df["not_found"] = 1.0 - df["found"].astype(float)
    # Tx relative to the sequence start (UPNA Tx is absolute, not start-relative)
    tx0 = df.groupby("video")["tx"].transform("first")
    df["tx_rel"] = df["tx"] - tx0
    df["yaw_abs"] = df["yaw"].abs()
    df["video_type"] = assign_video_types(df)
    df["non_yaw"] = ~df["video_type"].isin(["yaw", "mixed"])
    return df


def _fit_z(train, col):
    mu, sd = train[col].mean(), train[col].std(ddof=0)
    return mu, (sd if sd else 1.0)


def evaluate(df, dataset):
    rows_auc, rows_tpr = [], []
    users = sorted(df["user"].unique())
    for theta in THETAS:
        turn = (df["yaw_abs"] >= theta).to_numpy()
        neg_sets = {
            "lean": (df["non_yaw"].to_numpy() & ~turn),
            "rest": (~turn) & (df["yaw_abs"].to_numpy() < theta)
                    & (df["tx_rel"].abs().to_numpy() < TX_REST_MM),
        }
        for cue in CUES:
            for neg_name, neg_mask in neg_sets.items():
                # AUC (pooled) + per-user AUC
                per_user = []
                for u in users:
                    g = df[df["user"] == u]
                    gt = (g["yaw_abs"] >= theta).to_numpy()
                    if neg_name == "lean":
                        nm = g["non_yaw"].to_numpy() & ~gt
                    else:
                        nm = (~gt) & (g["yaw_abs"].to_numpy() < theta) \
                             & (g["tx_rel"].abs().to_numpy() < TX_REST_MM)
                    if cue == "combined":
                        # per-user combined via train-fit z on other users
                        per_user.append(np.nan)   # filled below by LOOCV TPR
                        continue
                    per_user.append(auc(g.loc[gt, cue], g.loc[nm, cue]))
                per_user = [x for x in per_user if not np.isnan(x)]
                if cue == "combined":
                    continue
                rows_auc.append(dict(dataset=dataset, theta=theta, cue=cue,
                                     negset=neg_name, auc=auc(df.loc[turn, cue], df.loc[neg_mask, cue]),
                                     auc_user_mean=np.mean(per_user) if per_user else np.nan,
                                     auc_user_min=np.min(per_user) if per_user else np.nan,
                                     auc_user_max=np.max(per_user) if per_user else np.nan))
        # combined AUC + per-cue LOOCV TPR @ 5% FWR, per negative set
        for neg_name in neg_sets:
            comb_aucs = []
            tpr = {c: [] for c in CUES}
            fwr = {c: [] for c in CUES}
            for u in users:
                train = df[df["user"] != u]
                test = df[df["user"] == u]
                tr_turn = (train["yaw_abs"] >= theta).to_numpy()
                te_turn = (test["yaw_abs"] >= theta).to_numpy()
                if neg_name == "lean":
                    tr_neg = train["non_yaw"].to_numpy() & ~tr_turn
                    te_neg = test["non_yaw"].to_numpy() & ~te_turn
                else:
                    tr_neg = (~tr_turn) & (train["yaw_abs"].to_numpy() < theta) \
                             & (train["tx_rel"].abs().to_numpy() < TX_REST_MM)
                    te_neg = (~te_turn) & (test["yaw_abs"].to_numpy() < theta) \
                             & (test["tx_rel"].abs().to_numpy() < TX_REST_MM)
                # combined score: z from TRAIN, missing face weighted heavily
                ztr = np.zeros(len(train))
                zte = np.zeros(len(test))
                for c in Z_CUES:
                    mu, sd = _fit_z(train, c)
                    ztr += ((train[c] - mu) / sd).fillna(0).to_numpy()
                    zte += ((test[c] - mu) / sd).fillna(0).to_numpy()
                ztr += NOT_FOUND_WEIGHT * train["not_found"].to_numpy()
                zte += NOT_FOUND_WEIGHT * test["not_found"].to_numpy()
                comb_aucs.append(auc(zte[te_turn], zte[te_neg]))
                scores_tr = {c: train[c].fillna(0).to_numpy() for c in CUES[:-1]}
                scores_te = {c: test[c].fillna(0).to_numpy() for c in CUES[:-1]}
                scores_tr["combined"] = ztr
                scores_te["combined"] = zte
                for c in CUES:
                    neg_tr = scores_tr[c][tr_neg]
                    thr = np.quantile(neg_tr, 1 - FWR_TARGET) if len(neg_tr) else np.inf
                    tpr[c].append(np.mean(scores_te[c][te_turn] >= thr) if te_turn.any() else np.nan)
                    fwr[c].append(np.mean(scores_te[c][te_neg] >= thr) if te_neg.any() else np.nan)
            rows_auc.append(dict(dataset=dataset, theta=theta, cue="combined",
                                 negset=neg_name, auc=np.nanmean(comb_aucs),
                                 auc_user_mean=np.nanmean(comb_aucs),
                                 auc_user_min=np.nanmin(comb_aucs),
                                 auc_user_max=np.nanmax(comb_aucs)))
            for c in CUES:
                rows_tpr.append(dict(dataset=dataset, theta=theta, cue=c, negset=neg_name,
                                     tpr_mean=np.nanmean(tpr[c]), tpr_min=np.nanmin(tpr[c]),
                                     tpr_max=np.nanmax(tpr[c]), fwr_mean=np.nanmean(fwr[c])))
    return pd.DataFrame(rows_auc), pd.DataFrame(rows_tpr)


def main():
    ap = argparse.ArgumentParser(description="Offline turn-cue AUC analysis")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--dataset", default="UPNA")
    ap.add_argument("--out", default="results_cues")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = build_cues(pd.read_csv(args.frames))
    print(f"{args.dataset}: {df['video'].nunique()} videos "
          f"({df[df.video_type=='yaw']['video'].nunique()} yaw, "
          f"{df[df.video_type=='mixed']['video'].nunique()} mixed), {len(df)} frames")

    auc_df, tpr_df = evaluate(df, args.dataset)
    auc_df.to_csv(os.path.join(args.out, f"table_cues_auc_{args.dataset}.csv"), index=False)
    tpr_df.to_csv(os.path.join(args.out, f"table_cues_tpr_{args.dataset}.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    thetas = sorted(auc_df["theta"].unique())
    width = 0.2
    for k, cue in enumerate(CUES):
        vals = [auc_df[(auc_df.theta == t) & (auc_df.cue == cue) &
                       (auc_df.negset == "lean")]["auc"].values for t in thetas]
        vals = [float(v[0]) if len(v) else np.nan for v in vals]
        ax.bar(np.arange(len(thetas)) + (k - 2) * width, vals, width, label=cue)
    ax.axhline(0.5, color="k", linewidth=0.6)
    ax.set_xticks(np.arange(len(thetas)))
    ax.set_xticklabels([f"{t}deg" for t in thetas])
    ax.set_ylabel("AUC vs turn (negatives = lean)")
    ax.set_title(f"{args.dataset}: turn-cue AUC (oriented; lean negatives = PRIMARY)",
                 fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"fig_cues_auc_{args.dataset}.png"), dpi=300)
    plt.close(fig)

    # Sanity-check figure: turn vs rest (trivially high; not the headline).
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for k, cue in enumerate(CUES):
        vals = [auc_df[(auc_df.theta == t) & (auc_df.cue == cue) &
                       (auc_df.negset == "rest")]["auc"].values for t in thetas]
        vals = [float(v[0]) if len(v) else np.nan for v in vals]
        ax.bar(np.arange(len(thetas)) + (k - 2) * width, vals, width, label=cue)
    ax.axhline(0.5, color="k", linewidth=0.6)
    ax.set_xticks(np.arange(len(thetas)))
    ax.set_xticklabels([f"{t}deg" for t in thetas])
    ax.set_ylabel("AUC vs turn (negatives = rest)")
    ax.set_title(f"{args.dataset}: turn-cue AUC (rest negatives = SANITY CHECK)",
                 fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"fig_cues_auc_rest_{args.dataset}.png"), dpi=300)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print("\n=== AUC (negset=lean is PRIMARY; rest = sanity check) ===")
    print(auc_df.round(3).to_string(index=False))
    print("\n=== TPR @ 5% FWR (LOOCV) ==="); print(tpr_df.round(3).to_string(index=False))
    print(f"\nFiles written to '{args.out}/'")


if __name__ == "__main__":
    main()