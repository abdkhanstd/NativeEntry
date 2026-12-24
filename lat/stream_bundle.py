"""Collect the token files of lat.stream_extract into one views bundle per split, in the format of lat.views, so that
lat.distill and lat.predict_heads read them from the cache.
python -m lat.stream_bundle --feats F --cache C --split_dir S --labels_train LT --labels_valid LV --splits dev,train"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from lat.data import GL_POOL, LABELS
from lat.splits import read_names

FACTORS = (4, 3, 2, 15, 1)  # 15: in-plane resampling to 1.5 mm


def main():
    ap = argparse.ArgumentParser()
    for k in ["feats", "cache", "split_dir", "labels_train", "labels_valid", "splits"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--factors", default=",".join(map(str, FACTORS)))
    a = ap.parse_args()
    factors = [int(f) for f in a.factors.split(",")]
    os.makedirs(a.cache, exist_ok=True)
    for sp in a.splits.split(","):
        lab = pd.read_csv(a.labels_valid if sp == "test" else a.labels_train).set_index("VolumeName")
        names = read_names(os.path.join(a.split_dir, f"{sp}.txt"))
        X, C = [], []
        for n in names:
            z = np.load(os.path.join(a.feats, n + ".npz"))
            r = list(z["reads"])
            i = [r.index(f) for f in factors]
            X.append(torch.from_numpy(z["tokens"][i]))
            C.append(torch.from_numpy(z["vox"][i] / np.prod(z["shape"])))
        y = torch.tensor(lab.loc[[n + ".nii.gz" for n in names], LABELS].values.astype(np.float32))
        b = {"names": names, "x": torch.stack(X), "cost": torch.stack(C), "y": y, "factors": factors, "grid": list(GL_POOL)}
        p = os.path.join(a.cache, f"{sp}_views_g{'x'.join(map(str, GL_POOL))}_f{''.join(map(str, factors))}.pt")
        torch.save(b, p)
        print(sp, tuple(b["x"].shape), b["cost"].mean(0).tolist(), p, flush=True)


if __name__ == "__main__":
    main()
