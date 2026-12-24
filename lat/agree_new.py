"""Agreement check on encoders that played no part in it (written rule: agreement first, AUROC afterwards).
choose: agreement of every read with the sharp read on the development scans, without labels, and token error -> choice.json
judge : AUROC of the existing heads on the development and test scans, bootstrap over patients, new heads."""
import argparse
import json
import os
import time

import numpy as np
from scipy.stats import rankdata, spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("what")
ap.add_argument("--root", required=True, help="folder with tok/, fin/, unch/")
ap.add_argument("--encoder", required=True)
ap.add_argument("--dev", default="splits/dev.txt")
a = ap.parse_args()
NETS = ("entry", "rest", "alone")
R = lambda p: np.apply_along_axis(rankdata, 0, p)
agree = lambda p, q: float(np.mean([np.corrcoef(p[:, j], q[:, j])[0, 1] for j in range(p.shape[1])]))
D = f"{a.root}/unch/{a.encoder}"
out = f"{a.root}/choice_{a.encoder}.json"
reads = sorted(f[:-8] for f in os.listdir(D) if f.endswith("_dev.npz"))


def probs(p):  # no labels are touched here
    z = np.load(p)
    return z["plain"], [str(n) for n in z["names"]]


if a.what == "choose":
    s, names = probs(f"{a.root}/fin/{a.encoder}_sharp/own_dev.npz")
    s = s.mean(0)
    order = np.random.default_rng(0).permutation(len(names))
    tok = lambda r: np.stack([np.load(f"{a.root}/tok/{a.encoder}/{r}/{n}.npy").astype(np.float32) for n in names])
    T = tok("s1x1.5")
    sd = T.std(0)
    sd = np.maximum(sd, 0.1 * np.median(sd)).clip(1e-4)
    res = {}
    for r in reads:
        p, m = probs(f"{D}/{r}_dev.npz")
        assert m == names
        p = p.mean(0)
        res[r] = {"agree": agree(R(p), R(s)), "agree100": agree(R(p[order[:100]]), R(s[order[:100]])), "token_error": float((((tok(r) - T) / sd) ** 2).mean())}
    best = lambda k, L, f=max: f(L, key=lambda r: res[r][k])
    c = {k: {"of three": best(k, NETS, f), "entry or rest": best(k, NETS[:2], f)} for k, f in (("agree", max), ("agree100", max), ("token_error", min))}
    json.dump({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "choice": c, "reads": res}, open(out, "w"), indent=1)
    print(json.dumps(c), json.dumps({r: {k: round(v, 4) for k, v in res[r].items()} for r in reads}))
else:
    J = json.load(open(out))
    res = J["reads"]

    def auc(p, y, w):  # weighted AUROC per finding, scores sorted once
        o = np.argsort(p, 0, kind="stable")
        v = []
        for j in range(y.shape[1]):
            q, l, ww = p[o[:, j], j], y[o[:, j], j], w[o[:, j]]
            neg = ww * (1 - l)
            c = np.cumsum(neg)
            _, i, k = np.unique(q, return_index=True, return_inverse=True)
            e = np.append(i[1:], len(q)) - 1
            lo, hi = np.where(i > 0, c[i - 1], 0), c[e]
            n1 = (ww * l).sum()
            v.append(((ww * l) * (lo[k] + hi[k]) / 2).sum() / (n1 * c[-1]) if n1 > 0 and c[-1] > 0 else np.nan)
        return float(np.nanmean(v))
    B = {}
    for t in ("dev", "test"):
        P = {}
        for r in reads:
            z = np.load(f"{D}/{r}_{t}.npz")
            P[r], y, names = z["plain"], z["y"].astype(float), [str(n) for n in z["names"]]
            res[r][t] = float(np.mean([auc(h, y, np.ones(len(y))) for h in P[r]]))
        g = np.unique(["_".join(n.split("_")[:2]) for n in names], return_inverse=True)[1]
        rng = np.random.default_rng(1)
        b = {r: [] for r in NETS}
        for _ in range(1000):
            w = np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1)[g].astype(float)
            for r in NETS:
                b[r].append(np.mean([auc(h, y, w) for h in P[r]]))
        for p, q in (("entry", "rest"), ("entry", "alone"), ("rest", "alone")):
            d = np.array(b[p]) - np.array(b[q])
            B[f"{p} - {q} {t}"] = [round(v, 5) for v in (res[p][t] - res[q][t], *np.percentile(d, [2.5, 97.5]))]
    sharp = np.load(f"{a.root}/fin/{a.encoder}_sharp/own_dev.npz")
    J["sharp_dev"] = float(np.mean([auc(h, sharp["y"].astype(float), np.ones(len(sharp["y"]))) for h in sharp["plain"]]))
    q = np.array([[res[r][k] for k in ("agree", "agree100", "token_error", "dev", "test")] for r in reads])
    J["rank correlation with test AUROC"] = {k: round(float(spearmanr(q[:, i], q[:, 4]).statistic) * (-1 if k == "token_error" else 1), 4) for i, k in enumerate(("agree", "agree100", "token_error", "dev AUROC with labels"))}
    J["differences"] = B
    J["new heads"] = {}
    for r in NETS:
        for t in ("dev", "test"):
            f = f"{a.root}/fin/{a.encoder}_{r}/own_{t}.npz"
            if os.path.exists(f):
                z = np.load(f)
                J["new heads"][f"{r} {t}"] = float(np.mean([auc(h, z["y"].astype(float), np.ones(len(z["y"]))) for h in z["plain"]]))
    json.dump(J, open(f"{a.root}/judge_{a.encoder}.json", "w"), indent=1)
    print(json.dumps({k: J[k] for k in ("choice", "rank correlation with test AUROC", "differences", "new heads", "sharp_dev")}, indent=1))
    for r in sorted(reads, key=lambda r: -res[r]["test"]):
        print(r, {k: round(v, 4) for k, v in res[r].items()})
