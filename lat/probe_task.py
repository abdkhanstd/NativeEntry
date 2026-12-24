"""Data-free task probe of a frozen encoder. Procedural chest phantoms carry the patterns that were drawn into them; each
read (d, g) is scored by how well a linear classifier on its tokens finds these patterns in phantoms it was not fitted on.
python -m lat.probe_task --encoder ctfm --model_dir M --reads 1:1,2:1,... --out O.json"""
import argparse
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from lat.encoders import ENCODERS
from lat.fold import tokens
from lat.grid_reads import regrid
from lat.synth import pseudo_chest


def main():
    ap = argparse.ArgumentParser()
    for k in ["model_dir", "reads", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--shape", default="64,256,256")
    ap.add_argument("--spacing", default="3,1,1")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--via", default="", help="merlin: pool in the Merlin window, then back to HU and the encoder's own preprocessing")
    a = ap.parse_args()
    num = lambda t: tuple(map(float, t.split("x"))) if "x" in t else int(t) if "." not in t else float(t)
    reads = [tuple(map(num, r.split(":"))) for r in a.reads.split(",")]
    load, norm = ENCODERS[a.encoder]
    fwd, _, _ = load(a.model_dir)
    pre, post = (lambda h: norm(h)), (lambda r: r)
    if a.via == "merlin":
        pre, post = ENCODERS["merlin"][1], (lambda r, n=norm: n(r * 2000.0 - 1000.0))
    shape, sp = [int(v) for v in a.shape.split(",")], [float(v) for v in a.spacing.split(",")]
    F, L = {r: [] for r in reads}, []
    with torch.no_grad():
        for i in range(a.n):
            info = {}
            v = pre(pseudo_chest(shape, sp, 10 ** 6 * (a.seed + 1) + i, info=info))[None, None].float()
            L.append(info)
            for r in reads:
                with torch.autocast("cuda", dtype=torch.float16):
                    t = tokens(fwd(post(regrid(v, *r))).float())
                F[r].append(torch.cat([t[:-1].mean(0), t[-1]]).cpu().numpy())
    names = sorted(L[0])
    Y = np.array([[l[k] for k in names] for l in L])
    h = a.n // 2
    out = {"labels": names, "prevalence": Y.mean(0).round(3).tolist()}
    for r in reads:
        X = np.stack(F[r]).astype(np.float64)
        m, s = X[:h].mean(0), X[:h].std(0) + 1e-6
        X = (X - m) / s
        auc = {}
        for j, k in enumerate(names):
            if len(set(Y[:h, j])) < 2 or len(set(Y[h:, j])) < 2:
                continue
            clf = LogisticRegression(C=1.0, max_iter=3000).fit(X[:h], Y[:h, j])
            auc[k] = float(roc_auc_score(Y[h:, j], clf.decision_function(X[h:])))
        key = ":".join("x".join(f"{q:g}" for q in (z if isinstance(z, tuple) else (z,))) for z in r)
        out[key] = {"P": float(np.mean(list(auc.values()))), "auc": {k: round(v, 3) for k, v in auc.items()}}
        print(key, round(out[key]["P"], 4), out[key]["auc"], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
