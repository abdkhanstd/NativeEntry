"""Two-sided bootstrap p values (Holm over the held-out encoders) for the difference between detail loss and scale loss, and
the native read of Merlin against its full read with plain and distilled heads. usage: python -m lat.split_adjust ROOT OUT [B]"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lat.final_report import aucs
from lat.split_report import folder

HELD = ["voco", "mednet", "sybil", "suprem", "genesis", "fmcib"]


def boot(files, v, coef, B):
    """Point estimate, interval and p value of sum(coef * macro AUROC), patients and head seeds resampled as in lat.split_report."""
    P = []
    for f in files:
        z = np.load(f)
        P.append(z[v])
        y, names = z["y"], z["names"]
    pid = np.array(["_".join(re.split("_", n)[:2]) for n in names])
    U = np.unique(pid)
    ix = [np.where(pid == u)[0] for u in U]
    d = sum(c * np.mean([np.nanmean(aucs(y, p)) for p in q]) for c, q in zip(coef, P))
    rng, D = np.random.default_rng(1), []
    for _ in range(B):
        i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
        D.append(sum(c * np.mean([np.nanmean(aucs(y[i], q[s][i])) for s in rng.integers(0, len(q), 3)]) for c, q in zip(coef, P)))
    D = np.array(D)
    p = min(1.0, 2 * min((1 + (D <= 0).sum()) / (B + 1), (1 + (D >= 0).sum()) / (B + 1)))
    return {"diff": float(d), "lo": float(np.quantile(D, .025)), "hi": float(np.quantile(D, .975)), "p": float(p)}


def main(root, out, B=10000):
    B, jobs = int(B), {}
    for e in HELD:  # (x41 - x11) - (x44 - x41), positive if scale costs more
        jobs[e] = ([f"{folder(root, e, r, 'plain')}/own_test.npz" for r in ("x11", "d4g1", "d4g4")], "plain", (-1, 2, -1), B)
    for v in ("plain", "glance"):
        jobs[f"merlin_native_{v}"] = ([f"{root}/fold/final/{r}/own_test.npz" for r in ("m_15", "m_1")], v, (1, -1), B)
    with ProcessPoolExecutor(8) as ex:
        R = {k: f.result() for k, f in {k: ex.submit(boot, *j) for k, j in jobs.items()}.items()}
    m = 0.0
    for i, e in enumerate(sorted(HELD, key=lambda e: R[e]["p"])):
        m = max(m, min(1.0, R[e]["p"] * (len(HELD) - i)))
        R[e]["holm"] = m
    json.dump({"B": B, **R}, open(f"{out}/split_adjust.json", "w"), indent=1)
    for k, r in R.items():
        print(k, {a: round(b, 4) for a, b in r.items()}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
