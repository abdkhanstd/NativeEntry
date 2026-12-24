"""Data-free probe of a frozen encoder. Procedural volumes (no scan, no label) are read at every read (d, g) of the
detail-scale grid, and the tokens of each read are compared with those of the full read.
python -m lat.probe_grid --encoder ctfm --model_dir M --reads 1:1,2:1,... --out O.json"""
import argparse
import json

import numpy as np
import torch

from lat.encoders import ENCODERS
from lat.fold import tokens
from lat.grid_reads import regrid
from lat.synth import pseudo_chest, pseudo_ct


def unexplained(X, R, fit, lam=0.1):  # share of R not explained by a ridge map from X (fitted on the volumes in fit)
    test = [i for i in range(len(X)) if i not in fit]
    x, r = X[fit].reshape(-1, X.shape[-1]).double(), R[fit].reshape(-1, R.shape[-1]).double()
    mx, mr = x.mean(0), r.mean(0)
    G = (x - mx).T @ (x - mx)
    W = torch.linalg.solve(G + lam * G.diagonal().mean() * torch.eye(len(G), dtype=G.dtype), (x - mx).T @ (r - mr))
    p, t = (X[test].double() - mx) @ W + mr, R[test].double()
    return (((p - t) ** 2).mean() / ((t - t.mean(0)) ** 2).mean()).item()


def main():
    ap = argparse.ArgumentParser()
    for k in ["model_dir", "reads", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--shape", default="64,256,256")
    ap.add_argument("--spacing", default="3,1,1")
    ap.add_argument("--gen", default="chest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--via", default="", help="merlin: pool in the Merlin window, then back to HU and the encoder's own preprocessing")
    a = ap.parse_args()
    num = lambda t: tuple(map(float, t.split("x"))) if "x" in t else int(t) if "." not in t else float(t)
    reads = [tuple(map(num, r.split(":"))) for r in a.reads.split(",")]
    load, norm = ENCODERS[a.encoder]
    pre, post = (lambda h: norm(h)), (lambda r: r)
    if a.via == "merlin":
        pre, post = ENCODERS["merlin"][1], (lambda r, n=norm: n(r * 2000.0 - 1000.0))
    fwd, _, _ = load(a.model_dir)
    gen = pseudo_chest if a.gen == "chest" else pseudo_ct
    shape, sp = [int(v) for v in a.shape.split(",")], [float(v) for v in a.spacing.split(",")]
    T = {r: [] for r in reads}
    with torch.no_grad():
        for i in range(a.n):
            v = pre(gen(shape, sp, 10 ** 6 * (a.seed + 1) + i))[None, None].float()
            for r in reads:
                with torch.autocast("cuda", dtype=torch.float16):
                    fm = fwd(post(regrid(v, *r)))
                T[r].append(tokens(fm.float()).cpu())
    T = {r: torch.stack(t) for r, t in T.items()}
    R, fit, out = T[reads[0]], list(range(a.n // 2)), {}
    for r in reads:
        X = T[r]
        out[f"{r[0]}:{r[1]}"] = {"U_lin": unexplained(X, R, fit), "U_direct": (((X - R) ** 2).mean() / ((R - R.mean(0)) ** 2).mean()).item()}
        print(r, {k: round(v, 3) for k, v in out[f"{r[0]}:{r[1]}"].items()}, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
