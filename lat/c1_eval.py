"""Prospective test of the label-free scale rule (C1) and of the scale law: test AUROC of plain heads per grid against the
stored-statistics score, the effective rank, the documented spacing and the finest grid. The picks were locked before."""
import json
import re
import sys

import numpy as np
from scipy.stats import spearmanr

from lat.final_report import aucs

G = ["1", "1x1.5", "1.25", "1.5", "2", "3", "4"]
DOC = {"sybil": "1x1.5", "suprem": "1x1.5", "genesis": "1", "fmcib": "1"}
PICK = {"sybil": "1.25", "suprem": "2", "genesis": "4", "fmcib": "2"}
BETA = 0.071
geo = lambda g: float(np.prod([float(v) for v in (g.split("x") * 3)[:3]]) ** (1 / 3)) if "x" not in g else float((float(g.split("x")[0]) * float(g.split("x")[1]) ** 2) ** (1 / 3))


def main(root, split="test", B=500, encs=("sybil", "suprem", "genesis", "fmcib")):
    R, law = {}, []
    for e in encs:
        S = json.load(open(f"{root}/bncrop_{e}.json"))
        s = np.array([S["1:" + g]["hell"] for g in G])
        assert G[int(s.argmin())] == PICK[e], (e, G[int(s.argmin())])
        try:
            K = json.load(open(f"{root}/spec_{e}.json"))
            rk = G[int(np.argmin([K["d4g" + g]["rankme"] for g in G]))]
        except FileNotFoundError:
            rk = None
        P = {}
        for g in G:
            z = np.load(f"{root}/fin/{e}_d4g{g}/own_{split}.npz")
            P[g], y, names = z["plain"], z["y"], z["names"]
        A = np.array([np.mean([np.nanmean(aucs(y, p)) for p in P[g]]) for g in G])
        best = int(A.argmax())
        pid = np.array(["_".join(re.split("_", n)[:2]) for n in names])
        U = np.unique(pid)
        ix = [np.where(pid == u)[0] for u in U]
        rules = {"score": PICK[e], "rank": rk, "documented": DOC[e], "finest": "1"}
        rng, D = np.random.default_rng(0), {k: [] for k in rules}
        for _ in range(B):
            i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
            a = {g: np.nanmean(aucs(y[i], P[g].mean(0)[i])) for g in {G[best], *[v for v in rules.values() if v]}}
            for k, v in rules.items():
                if v:
                    D[k].append(a[G[best]] - a[v])
        R[e] = {"auroc": dict(zip(G, A.round(4).tolist())), "score": dict(zip(G, s.round(4).tolist())), "best": G[best],
                "spearman": float(spearmanr(s, A)[0]),
                "regret": {k: [v, round(float(A[best] - A[G.index(v)]), 4), *np.quantile(D[k], [.025, .975]).round(4).tolist()] for k, v in rules.items() if v}}
        pred = lambda c: 1 - BETA * np.array([np.log2(geo(g) / geo(c)) for g in G]) ** 2
        fit = lambda q: np.abs(A - (0.5 + (A.mean() - 0.5) * q / q.mean())).mean()
        R[e]["law_mae"] = {"law": float(fit(pred(PICK[e]))), "flat": float(fit(np.ones(7))), "finest": float(fit(pred("1")))}
        law.append(list(R[e]["law_mae"].values()))
        print(e, json.dumps(R[e]), flush=True)
    m = {k: float(np.mean([R[e]["regret"][k][1] for e in encs if k in R[e]["regret"]])) for k in ("score", "rank", "documented", "finest") if any(k in R[e]["regret"] for e in encs)}
    R["all"] = {"mean_regret": m, "hits": sum(R[e]["regret"]["score"][1] <= 0.005 for e in encs), "median_spearman": float(np.median([R[e]["spearman"] for e in encs])),
                "law_mae": dict(zip(("law", "flat", "finest"), np.mean(law, 0).round(4).tolist()))}
    print(json.dumps(R["all"]))
    json.dump(R, open(f"{root}/c1_{split}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3] or ["test"]), **({"encs": sys.argv[3].split(",")} if len(sys.argv) > 3 else {}))
