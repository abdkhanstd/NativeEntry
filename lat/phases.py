"""Shifted-grid coarse views of one frozen encoder, cached per split.
Phase 0 is glance{f} (grid offset 0, from the _mr features); phases 1..7 use the shifted grids of
extract_phases. Each phase is pooled to the same tokens as a view (lat.views._tokens)."""
import os

import numpy as np
import pandas as pd
import torch

from lat.data import LABELS
from lat.views import _tokens


def load_phases(feat_dir, names, label_csv, f=3, K=8):
    lab = pd.read_csv(label_csv).set_index("VolumeName")
    base = os.path.normpath(feat_dir)
    X, C, Y, keep = [], [], [], []
    for n in names:
        paths = [os.path.join(feat_dir, n + ".npz"), os.path.join(base + "_mr", n + ".npz"),
                 os.path.join(base + "_ph", n + ".npz")]
        if not all(os.path.exists(p) for p in paths) or n + ".nii.gz" not in lab.index:
            continue
        try:
            z, zm, zp = (np.load(p) for p in paths)
            dv = float(z["dense_vox"])
            toks = [_tokens(zm[f"glance{f}_map"], zm[f"glance{f}_max"])]
            cost = [float(zm[f"glance{f}_vox"]) / dv]
            for k in range(1, K):
                toks.append(_tokens(zp[f"phase{f}_{k}_map"], zp[f"phase{f}_{k}_max"]))
                cost.append(float(zp[f"phase{f}_{k}_vox"]) / dv)
        except Exception:  # a file still being written
            continue
        X.append(torch.stack(toks))
        C.append(torch.tensor(cost))
        Y.append(torch.tensor(lab.loc[n + ".nii.gz", LABELS].values.astype(np.float32)))
        keep.append(n)
    return {"names": keep, "x": torch.stack(X), "cost": torch.stack(C), "y": torch.stack(Y),
            "factors": [f"p{k}" for k in range(K)]}


def phases_bundle(feat_dir, names, label_csv, cache_path, f=3, K=8):
    if os.path.exists(cache_path):
        b = torch.load(cache_path, weights_only=False)
        if len(b["names"]) == len(names):
            return b
    b = load_phases(feat_dir, names, label_csv, f, K)
    tmp = f"{cache_path}.{os.getpid()}.tmp"
    torch.save(b, tmp)
    os.replace(tmp, cache_path)
    return b
