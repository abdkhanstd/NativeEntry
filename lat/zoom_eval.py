"""Pre-registered development decision for the anatomy-unit reads: macro AUROC (mean of the first three plain heads),
anatomy zoom vs fixed read vs permuted zoom, paired bootstrap over scans, and the gain by tertile of lung extent."""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score


def load(p):
    z = np.load(p)
    return list(z["names"]), z["y"], z["plain"][:3].mean(0)


def macro(y, P, ix):
    return np.mean([roc_auc_score(y[ix, j], P[ix, j]) for j in range(y.shape[1]) if 0 < y[ix, j].sum() < len(ix)])


S = os.path.join(os.environ.get("NE_ROOT", "work"), "")
Z = json.load(open(S + "runs/zoom.json"))
out = {}
for enc, fixed in [("c", "final/c_d6g1.5"), ("m", "final/m_d2x3g1x1.5")]:
    n0, y, F = load(S + fixed + "/own_dev.npz")
    R = {"fixed": F}
    for k in ["zoom", "perm"]:
        n, y2, P = load(S + f"final_z/{enc}_{k}/own_dev.npz")
        ix = [n.index(m) for m in n0]
        assert (y2[ix] == y).all()
        R[k] = P[ix]
    N = len(n0)
    allix = np.arange(N)
    A = {k: macro(y, P, allix) for k, P in R.items()}
    rng = np.random.default_rng(0)
    B = [rng.integers(0, N, N) for _ in range(2000)]
    def diff(a, b, ix=None):
        ix = allix if ix is None else ix
        d0 = macro(y, R[a], ix) - macro(y, R[b], ix)
        bs = np.array([macro(y, R[a], ix[b_]) - macro(y, R[b], ix[b_]) for b_ in (rng.integers(0, len(ix), (500, len(ix))) if len(ix) < N else B)])
        return [round(d0, 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]
    L = np.array([Z["L"][m] for m in n0])
    L = np.where(np.isfinite(L), L, np.nanmedian(L))
    t = np.quantile(L, [1 / 3, 2 / 3])
    terc = {f"T{i + 1}": np.where((L > ([-np.inf] + list(t))[i]) & (L <= (list(t) + [np.inf])[i]))[0] for i in range(3)}
    out[enc] = {"auroc": {k: round(v, 4) for k, v in A.items()}, "zoom-fixed": diff("zoom", "fixed"), "zoom-perm": diff("zoom", "perm"),
                "perm-fixed": diff("perm", "fixed"), "tertiles zoom-fixed (small, middle, large lungs)": {k: diff("zoom", "fixed", ix) for k, ix in terc.items()}}
    print(enc, json.dumps(out[enc]), flush=True)
json.dump(out, open(S + "final_z/zoom_dev.json", "w"), indent=1)
