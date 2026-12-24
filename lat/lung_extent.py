"""Lung extent of every stored scan from the Merlin coarse volume (HU < -400, components not touching the in-plane border,
those with at least 5% of the largest), and the anatomy zoom s = clip(L_ref / L, 0.75, 1.33) with mean s^3 = 1 on the
training scans. python -m lat.lung_extent --store DIR --train splits/train.txt --out zoom.json"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

VOX = 6.0 * 3.0 * 3.0  # mm^3, merlin_d2x3


def extent(path):
    hu = np.load(path).astype(np.float32) / 65535.0 * 2000.0 - 1000.0
    lab, n = ndimage.label(hu < -400, structure=np.ones((3, 3, 3)))
    if n == 0:
        return float("nan")
    edge = np.unique(np.concatenate([lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    size = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
    size[0] = 0
    size[edge] = 0
    if size.max() <= 0:
        return float("nan")
    keep = size >= 0.05 * size.max()
    return float((size[keep].sum() * VOX) ** (1 / 3))


def main():
    ap = argparse.ArgumentParser()
    for k in ["store", "train", "out"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    names = sorted(f[:-4] for f in os.listdir(a.store))
    with ProcessPoolExecutor(16) as ex:
        L = dict(zip(names, ex.map(extent, [os.path.join(a.store, n + ".npy") for n in names], chunksize=32)))
    tr = [l.split()[0] for l in open(a.train)]
    Lt = np.array([L[n] for n in tr if np.isfinite(L.get(n, np.nan))])
    lo, hi = np.log(0.3 * np.median(Lt)), np.log(3 * np.median(Lt))
    for _ in range(60):  # mean of clipped s^3 over training scans = 1
        mid = (lo + hi) / 2
        m = np.mean(np.clip(np.exp(mid) / Lt, 0.75, 1.33) ** 3)
        lo, hi = (lo, mid) if m > 1 else (mid, hi)
    Lref = float(np.exp((lo + hi) / 2))
    z = {n: (float(np.clip(Lref / v, 0.75, 1.33)) if np.isfinite(v) else 1.0) for n, v in L.items()}
    rng = np.random.default_rng(2212)
    perm = dict(zip(names, rng.permutation([z[n] for n in names]).tolist()))
    json.dump({"L_ref": Lref, "L": L, "zoom": z, "perm": perm}, open(a.out, "w"))
    s = np.array([z[n] for n in tr])
    print("L_ref", round(Lref, 1), "median L", round(float(np.median(Lt)), 1), "nan", sum(not np.isfinite(v) for v in L.values()),
          "s quantiles", np.round(np.quantile(s, [0, .1, .25, .5, .75, .9, 1]), 3), "clipped", float(np.mean((s <= .75) | (s >= 1.33))),
          "mean s^3", round(float(np.mean(s ** 3)), 4), flush=True)


if __name__ == "__main__":
    main()
