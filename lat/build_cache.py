"""Build the cached token bundles of one split: coarse-to-dense views (views) or shifted-grid phases (phases3).
python -m lat.build_cache KIND SPLIT --feat F --split_dir D --labels_train L --labels_valid V --out DIR"""
import argparse
import os
import time

from lat.phases import phases_bundle
from lat.splits import read_names
from lat.views import views_bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["views", "phases3"])
    ap.add_argument("split")
    ap.add_argument("--feat", required=True)
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--labels_train", required=True)
    ap.add_argument("--labels_valid", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t = time.time()
    names = read_names(os.path.join(a.split_dir, f"{a.split}.txt"))
    lab = a.labels_valid if a.split == "test" else a.labels_train
    path = os.path.join(a.out, f"{a.split}_{a.kind}.pt")
    b = (views_bundle if a.kind == "views" else phases_bundle)(a.feat, names, lab, path)
    print(a.kind, a.split, len(names), len(b["names"]), tuple(b["x"].shape), b["cost"].mean(0).tolist(),
          f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
