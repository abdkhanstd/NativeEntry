"""Detail against scale. A read (d, g): the volume is average-pooled by d (which fixes the information), then written on
the grid of factor g <= d by interpolation (which fixes the scale at which the encoder works and its cost).
Writes OUT/d{d}g{g}/NAME.npy (pooled tokens) for every stored scan."""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from lat.encoders import ENCODERS
from lat.fold import Loader, tokens


def regrid(v, d, g):
    if isinstance(d, tuple):  # (slice direction, in plane)
        d, g = (d[0], d[1], d[1]), (g[0], g[1], g[1])
        if d == g:
            return F.interpolate(v, size=tuple(round(n / k) for n, k in zip(v.shape[2:], d)), mode="area")
        s = [-int(-n // k) for n, k in zip(v.shape[2:], g)]
        c = F.avg_pool3d(v, tuple(int(k) for k in d), ceil_mode=True)
        u = F.interpolate(c, scale_factor=tuple(a / b for a, b in zip(d, g)), mode="trilinear", recompute_scale_factor=False)
        return u[:, :, :s[0], :s[1], :s[2]]
    if d == g and d != int(d):  # the volume itself resampled by a factor that is not whole
        return F.interpolate(v, size=tuple(round(n / d) for n in v.shape[2:]), mode="area")
    if d == g:
        return F.avg_pool3d(v, d, ceil_mode=True) if d > 1 else v
    s = [-int(-n // g) for n in v.shape[2:]]
    u = F.interpolate(F.avg_pool3d(v, d, ceil_mode=True), scale_factor=d / g, mode="trilinear", recompute_scale_factor=False)
    return u[:, :, :s[0], :s[1], :s[2]]


def main():
    ap = argparse.ArgumentParser()
    for k in ["vol", "model_dir", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--reads", default="8:1,4:2,8:2,8:4")
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    num = lambda t: tuple(map(float, t.split("x"))) if "x" in t else int(t) if "." not in t else float(t)
    reads = [tuple(map(num, r.split(":"))) for r in a.reads.split(",")]
    load, norm = ENCODERS[a.encoder]
    fwd, _, _ = load(a.model_dir)
    txt = lambda t: "x".join(f"{k:g}" for k in t) if isinstance(t, tuple) else str(t)
    name = {(d, g): f"d{txt(d)}g{txt(g)}" for d, g in reads}
    for q in reads:
        os.makedirs(os.path.join(a.out, name[q]), exist_ok=True)
    k, K = map(int, a.part.split("/"))
    last = os.path.join(a.out, name[reads[-1]])
    names = sorted(f[:-4] for f in os.listdir(a.vol) if f.endswith(".npy"))[k::K]
    names = [n for n in names if not os.path.exists(os.path.join(last, n + ".npy"))]
    t0 = time.time()
    with torch.no_grad():
        for n, v in zip(names, Loader(a.vol, names, norm)):
            for d, g in reads:
                with torch.autocast("cuda", dtype=torch.float16):
                    fm = fwd(regrid(v, d, g))
                np.save(os.path.join(a.out, name[d, g], n + ".npy"), tokens(fm.float()).half().cpu().numpy())
    print("done", len(names), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
