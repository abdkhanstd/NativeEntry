"""Macro AUROC of the foveation bound (lat.foveate_oracle), share of the gap closed, and paired patient bootstrap."""
import glob
import json
import re
import sys

import numpy as np

from lat.final_report import aucs


def main(d, ref, v="glance", B=300):
    Z = [np.load(p) for p in sorted(glob.glob(d + "/part*.npz"))]
    names = np.concatenate([z["names"] for z in Z])
    r = np.load(ref)
    ix = [list(r["names"]).index(n) for n in names]
    y = r["y"][ix]
    P = {k.split("|", 1)[1]: np.concatenate([z[k] for z in Z], 1) for k in Z[0].files if k.startswith(v + "|")}
    m = lambda i, p: float(np.mean([np.nanmean(aucs(y[i], q[i])) for q in p]))
    al = np.arange(len(y))
    A = {k: m(al, p) for k, p in P.items()}
    G = A["1"] - A["0"]
    print(d, v, "scans", len(y), "entry", round(A["0"], 4), "sharp", round(A["1"], 4), "stored sharp heads", round(m(al, r[v][:, ix]), 4), "gap", round(G, 4))
    S = sorted({float(k.split("@")[1]) for k in A if "@" in k})
    for q in dict.fromkeys(k.split("@")[0] for k in A if "@" in k):
        print(f"  {q:7s}", " ".join(f"{s:g}: {A[f'{q}@{s:g}']:.4f} ({(A[f'{q}@{s:g}'] - A['0']) / G * 100:.0f}%)" for s in S))
    pid = np.array(["_".join(re.split("_", n)[:2]) for n in names])
    U = np.unique(pid)
    ixs = [np.where(pid == u)[0] for u in U]
    rng, D = np.random.default_rng(0), []
    W = ["0", "1", "errblk@0.1", "rand@0.1", "conblk@0.1"]
    for _ in range(B):
        i = np.concatenate([ixs[j] for j in rng.integers(0, len(U), len(U))])
        D.append([np.mean([np.nanmean(aucs(y[i], q[i])) for q in P[w][:2]]) for w in W])
    D = np.array(D)
    for a, b in ((1, 0), (2, 0), (2, 3), (4, 3)):
        x = D[:, a] - D[:, b]
        print(f"  {W[a]} - {W[b]}: {A[W[a]] - A[W[b]]:+.4f} [{np.quantile(x, .025):+.4f}, {np.quantile(x, .975):+.4f}]")
    json.dump({"auroc": A, "gap": G}, open(d + f"/eval_{v}.json", "w"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
