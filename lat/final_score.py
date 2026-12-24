"""Scores the predictions of lat.final_read. Run only after the plan is frozen.
--cmp "A-B,A-C:ni" : paired differences A minus B of the mean macro AUROC over heads (A, B = RUN[/read][@variant], several
runs joined with "+" are averaged: entry seeds). ":ni" tests non-inferiority with --margin. Patient bootstrap with
resampled heads, Holm over the list."""
import argparse
import json
import os
import re

import numpy as np
from scipy.stats import rankdata


def aucs(y, p):  # (N,L) -> per finding
    r, n1 = rankdata(p, axis=0), y.sum(0)
    n0 = len(y) - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n1 > 0) & (n0 > 0), ((r * y).sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--runs", default="", help="print these runs, same syntax")
    ap.add_argument("--cmp", default="")
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    keep, meta = {}, {}

    def load(k):  # -> list over runs of (seeds, N, L)
        if k not in keep:
            q, v = (k.split("@") + ["glance"])[:2]
            L = []
            for r in q.split("+"):
                run, read = (r.split("/") + ["own"])[:2]
                z = np.load(os.path.join(a.root, run, f"{read}_{a.split}.npz"))
                n = [str(t) for t in z["names"]]
                assert meta.setdefault("names", n) == n
                meta["y"] = z["y"].astype(np.float64)
                L.append(z[v])
            keep[k] = L
        return keep[k]
    cmp = [(c.split(":")[0].split("-"), c.endswith(":ni")) for c in a.cmp.split(",") if c]
    for k in [r for r in a.runs.split(",") if r] + [k for c, _ in cmp for k in c]:
        load(k)
    y = meta["y"]
    pat = np.array(["_".join(re.split("_", n)[:2]) for n in meta["names"]])
    U = np.unique(pat)
    ix = [np.where(pat == u)[0] for u in U]
    res = {"split": a.split, "scans": len(y), "patients": len(U), "runs": {}, "cmp": {}}
    for k, L in keep.items():
        f = np.array([[aucs(y, p) for p in r] for r in L])  # runs, seeds, findings
        m = np.nanmean(f, -1)
        res["runs"][k] = {"auroc": float(m.mean()), "sd_heads": float(m.std(1, ddof=1).mean()) if m.shape[1] > 1 else 0.0, "per_run": m.mean(1).tolist(), "per_finding": np.nanmean(f, (0, 1)).tolist()}
        print(f"{k:34s} {m.mean():.4f}  runs {np.round(m.mean(1), 4).tolist()}")
    if cmp:
        rng = np.random.default_rng(0)
        D = np.zeros((a.B, len(cmp)))
        for b in range(a.B):
            i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
            yb, val = y[i], {}
            for k in {k for c, _ in cmp for k in c}:
                L = keep[k]
                s = [np.nanmean(aucs(yb, L[r][rng.integers(len(L[r]))][i])) for r in rng.integers(0, len(L), max(3, len(L)))]
                val[k] = np.mean(s)
            D[b] = [val[c[0]] - val[c[1]] for c, _ in cmp]
        p = []
        for j, (c, ni) in enumerate(cmp):
            t = -a.margin if ni else 0.0
            one = (np.sum(D[:, j] <= t) + 1) / (a.B + 1)
            p.append(one if ni else min(1.0, 2 * min(one, (np.sum(D[:, j] >= t) + 1) / (a.B + 1))))
        o, adj, run = np.argsort(p), np.zeros(len(p)), 0.0
        for r, j in enumerate(o):
            run = max(run, min(1.0, (len(p) - r) * p[j]))
            adj[j] = run
        for j, (c, ni) in enumerate(cmp):
            d = res["runs"][c[0]]["auroc"] - res["runs"][c[1]]["auroc"]
            lo, hi = np.percentile(D[:, j], [2.5, 97.5])
            res["cmp"]["-".join(c)] = {"diff": d, "lo": float(lo), "hi": float(hi), "p": float(p[j]), "holm": float(adj[j]), "test": "non-inferiority" if ni else "two-sided"}
            print(f"{c[0]} - {c[1]}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {'NI ' if ni else ''}p {p[j]:.4f} Holm {adj[j]:.4f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
