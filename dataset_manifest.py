"""
Dataset summary + SHA-256 manifest (no data is copied or redistributed).

    python dataset_manifest.py [--data data] [--out results_datasets]

Walks ``data/upna/raw`` and ``data/bu/raw`` (if present) and writes:

  * ``manifest.csv``            one row per file: dataset, relpath, bytes, sha256
  * ``table_dataset_summary.csv`` per dataset: n_files, total_bytes, n_users,
                                n_videos, n_sequences

The manifest lets a reviewer verify the exact files a result was computed from
without the repository ever shipping the (face-containing) data itself.
"""

import argparse
import hashlib
import os

import pandas as pd

DATASETS = {
    "UPNA": os.path.join("upna", "raw"),
    "BU": os.path.join("bu", "raw"),
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def walk(root):
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            full = os.path.join(dirpath, name)
            yield full, os.path.relpath(full, root)


def main():
    ap = argparse.ArgumentParser(description="Dataset summary + SHA-256 manifest")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results_datasets")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, summary = [], []
    for ds, sub in DATASETS.items():
        root = os.path.join(args.data, sub)
        if not os.path.isdir(root):
            print(f"{ds}: not found at '{root}' — skipped.")
            continue
        n_files = total = 0
        n_videos = n_seq = 0
        media_dirs = set()
        for full, rel in walk(root):
            b = os.path.getsize(full)
            rows.append(dict(dataset=ds, relpath=rel, bytes=b, sha256=sha256(full)))
            n_files += 1
            total += b
            low = rel.lower()
            if low.endswith(".mp4"):
                n_videos += 1
                media_dirs.add(os.path.dirname(full))
            if low.endswith(".dat"):
                n_seq += 1
                media_dirs.add(os.path.dirname(full))
        # UPNA: one folder per user holds that user's videos; BU: one folder per
        # subject/lighting holds its sequences.  Report the media-parent count.
        n_users = len(media_dirs)
        summary.append(dict(dataset=ds, n_files=n_files, total_bytes=total,
                            n_users=n_users, n_videos=n_videos,
                            n_sequences=n_seq))
        print(f"{ds}: {n_files} files, {total/1e6:.1f} MB, "
              f"{n_users} top-level dirs, {n_videos} videos, {n_seq} sequences")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "manifest.csv"), index=False)
    pd.DataFrame(summary).to_csv(
        os.path.join(args.out, "table_dataset_summary.csv"), index=False)
    print(f"\nWrote manifest + summary to '{args.out}/'")


if __name__ == "__main__":
    main()