"""Data-free audit of existing heads. Procedural phantoms are read sharply and by cheaper reads (coarser grids, or a
coarse input through an entry network and the frozen deep stages); the frozen heads of the sharp read score both, and
the loss of rank agreement between their logits is the predicted loss of the heads. No scan and no label.
python -m lat.audit_heads --encoder ctfm --model_dir M --heads H --sharp 1.5:1.5 --d0 6 --runs R --items name=spec,... --out O.json
spec: g:D:G (a read of the grid kind) or e:run[+run] (entries in R/run/last.pt, scores averaged)."""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from lat.distill import infer
from lat.door import Split
from lat.encoders import ENCODERS
from lat.enter import load_entry
from lat.fold import load_head, tokens
from lat.grid_reads import regrid
from lat.synth import pseudo_chest, pseudo_ct


def main():
    ap = argparse.ArgumentParser()
    for k in ["model_dir", "heads", "sharp", "d0", "runs", "items", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--shape", default="96,288,288")
    ap.add_argument("--spacing", default="3,1,1")
    ap.add_argument("--gen", default="chest")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    num = lambda t: tuple(map(float, t.split("x"))) if "x" in t else int(t) if "." not in t else float(t)
    load, norm = ENCODERS[a.encoder]
    fwd, net, C = load(a.model_dir)
    d0 = num(a.d0)
    pool = (lambda v: F.avg_pool3d(v, (int(d0[0]), int(d0[1]), int(d0[1])), ceil_mode=True)) if isinstance(d0, tuple) else (lambda v: F.avg_pool3d(v, d0, ceil_mode=True))
    heads = [load_head(os.path.join(a.heads, f"glance_s{k}.pt"), C) for k in range(5)]
    reads = {}
    for it in a.items.split(","):
        name, spec = it.split("=")
        kind, rest = spec.split(":", 1)
        if kind == "g":
            d, g = map(num, rest.split(":"))
            reads[name] = [lambda v, d=d, g=g: fwd(regrid(v, d, g))]
        else:
            reads[name] = []
            for run in rest.split("+"):
                m, ck = load_entry(os.path.join(a.runs, run, "last.pt"))
                sp = Split(a.encoder, net, ck["args"]["door"])
                reads[name].append(lambda v, m=m, sp=sp: sp.deep(m.raw(m(sp.inp(pool(v))))))
    sd, sg = map(num, a.sharp.split(":"))
    gen = pseudo_chest if a.gen == "chest" else pseudo_ct
    shape, spc = [int(v) for v in a.shape.split(",")], [float(v) for v in a.spacing.split(",")]
    T = {"sharp": []} | {k: [[] for _ in f] for k, f in reads.items()}
    with torch.no_grad():
        for i in range(a.n):
            v = norm(gen(shape, spc, 10 ** 6 * (a.seed + 3) + i))[None, None].float()
            with torch.autocast("cuda", dtype=torch.float16):
                T["sharp"].append(tokens(fwd(regrid(v, sd, sg)).float()).cpu())
                for k, fs in reads.items():
                    for j, f in enumerate(fs):
                        T[k][j].append(tokens(f(v).float()).cpu())
    logit = lambda t: np.stack([infer(h, torch.stack(t)[:, None]).numpy() for h in heads])  # (5, n, 18)
    ref, out = logit(T["sharp"]), {}
    for k in reads:
        rk, sq = [], []
        for t in T[k]:
            L = logit(t)
            rk.append(np.mean([[1 - spearmanr(L[s, :, f], ref[s, :, f])[0] for f in range(ref.shape[2])] for s in range(5)]))
            sq.append(float(((L - ref) ** 2).mean() / ref.var(1).mean()))
        out[k] = {"rank_loss": float(np.mean(rk)), "sq": float(np.mean(sq))}
        print(k, {q: round(v, 4) for q, v in out[k].items()}, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
