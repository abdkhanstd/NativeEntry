"""Whole-volume views of one frozen encoder at several down-sampling factors, cached per split.
A view is the encoder's last-stage map on the volume down-sampled by a factor f (f = 1 is the dense pass),
pooled to GL_POOL tokens plus one global max token. Its cost is its voxel count over the dense voxel count."""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lat.data import GL_POOL, LABELS

FACTORS = (8, 6, 4, 3, 2, 1)


def _tokens(m, mx, grid=GL_POOL):
    gp = F.adaptive_avg_pool3d(torch.from_numpy(m.astype(np.float32))[None], tuple(grid))[0].flatten(1).T
    return torch.cat([gp, torch.from_numpy(mx.astype(np.float32))[None]]).half()


def load_views(feat_dir, names, label_csv, factors=FACTORS, grid=GL_POOL):
    lab = pd.read_csv(label_csv).set_index("VolumeName")
    mr_dir = os.path.normpath(feat_dir) + "_mr"
    X, C, Y, keep = [], [], [], []
    for n in names:
        f, fm = os.path.join(feat_dir, n + ".npz"), os.path.join(mr_dir, n + ".npz")
        if not (os.path.exists(f) and os.path.exists(fm)) or n + ".nii.gz" not in lab.index:
            continue
        try:
            z, zm = np.load(f), np.load(fm)
            ok = "dense_map" in z and all(f"glance{fac}_map" in zm for fac in factors if fac > 2)
        except Exception:  # a file still being written
            ok = False
        if not ok:
            continue
        toks, cost = [], []
        for fac in factors:
            src, k = (z, "dense") if fac == 1 else (z, "glance") if fac == 2 else (zm, f"glance{fac}")
            toks.append(_tokens(src[f"{k}_map"], src[f"{k}_max"], grid))
            cost.append(float(src[f"{k}_vox"]) / float(z["dense_vox"]))
        X.append(torch.stack(toks))
        C.append(torch.tensor(cost))
        Y.append(torch.tensor(lab.loc[n + ".nii.gz", LABELS].values.astype(np.float32)))
        keep.append(n)
    return {"names": keep, "x": torch.stack(X), "cost": torch.stack(C), "y": torch.stack(Y),
            "factors": list(factors), "grid": list(grid)}


def views_bundle(feat_dir, names, label_csv, cache_path, factors=FACTORS, grid=GL_POOL):
    if os.path.exists(cache_path):
        b = torch.load(cache_path, weights_only=False, mmap=True)
        have = set(n for n in names if os.path.exists(os.path.join(feat_dir, n + ".npz"))
                   and os.path.exists(os.path.join(os.path.normpath(feat_dir) + "_mr", n + ".npz")))
        if b["factors"] == list(factors) and list(b.get("grid", GL_POOL)) == list(grid) and set(b["names"]) >= have:
            return b
    b = load_views(feat_dir, names, label_csv, factors, grid)
    tmp = f"{cache_path}.{os.getpid()}.tmp"
    torch.save(b, tmp)
    os.replace(tmp, cache_path)
    return b


READ_NAMES = ("ip3", "ip5", "crop2", "crop3")


def load_reads(reads_dir, dense_dir, names, label_csv, reads=READ_NAMES):
    """Tokens of the alternative reads of lat.extract_reads; cost is relative to the scan's dense voxel count."""
    lab = pd.read_csv(label_csv).set_index("VolumeName")
    X, C, Y, keep, ok = [], [], [], [], []
    for n in names:
        fr, fd = os.path.join(reads_dir, n + ".npz"), os.path.join(dense_dir, n + ".npz")
        if not (os.path.exists(fr) and os.path.exists(fd)) or n + ".nii.gz" not in lab.index:
            continue
        z, d = np.load(fr), np.load(fd)
        X.append(torch.stack([_tokens(z[f"{r}_map"], z[f"{r}_max"]) for r in reads]))
        C.append(torch.tensor([float(z[f"{r}_vox"]) / float(d["dense_vox"]) for r in reads]))
        Y.append(torch.tensor(lab.loc[n + ".nii.gz", LABELS].values.astype(np.float32)))
        ok.append(bool(z["lung_box_ok"]))
        keep.append(n)
    return {"names": keep, "x": torch.stack(X), "cost": torch.stack(C), "y": torch.stack(Y), "factors": list(reads),
            "lung_box_ok": torch.tensor(ok)}


def reads_bundle(reads_dir, dense_dir, names, label_csv, cache_path, reads=READ_NAMES):
    if os.path.exists(cache_path):
        b = torch.load(cache_path, weights_only=False)
        have = set(n for n in names if os.path.exists(os.path.join(reads_dir, n + ".npz")))
        if b["factors"] == list(reads) and set(b["names"]) >= have:
            return b
    b = load_reads(reads_dir, dense_dir, names, label_csv, reads)
    tmp = f"{cache_path}.{os.getpid()}.tmp"
    torch.save(b, tmp)
    os.replace(tmp, cache_path)
    return b
