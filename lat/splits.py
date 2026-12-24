"""Patient-level splits and cached tensor bundles."""
import os

import torch

from lat.data import load_split


def read_names(path):
    return [l.split("\t")[0].strip() for l in open(path) if l.strip()]


def bundle(feat_dir, names, label_csv, grid, cache_path, dense=True):
    if os.path.exists(cache_path):
        b = torch.load(cache_path, weights_only=False)
        if set(b["names"]) >= set(n for n in names if os.path.exists(os.path.join(feat_dir, n + ".npz"))):
            return b
    b = load_split(feat_dir, names, label_csv, grid, dense)
    tmp = f"{cache_path}.{os.getpid()}.tmp"
    torch.save(b, tmp)
    os.replace(tmp, cache_path)  # atomic: parallel runs never read a half-written cache
    return b


def subset(b, idx):
    out = {}
    for k, v in b.items():
        if torch.is_tensor(v) and v.shape[0] == len(b["names"]):
            out[k] = v[idx]
        elif k == "names":
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v
    return out
