"""Scale against detail on the four encoders of the scale-rule test (Sybil, SuPreM, Models Genesis, FMCIB), plain heads:
the detail step x(8,1) - x(4,1), the scale step x(4,4) - x(4,1), their difference, and the regret of each rule for the
grid. Patient bootstrap that also resamples head seeds, as in heldout_report. One encoder per process."""
import json
import re
import sys

import numpy as np

from lat.c1_eval import DOC, G, PICK
from lat.final_report import aucs


def main(root, e, split="test", B=1000):
    P = {}
    for r in ["d4g" + g for g in G] + ["d8g1", "d8g2", "d8g4"]:
        z = np.load(f"{root}/fin/{e}_{r}/own_{split}.npz")
        P[r], y, names = z["plain"], z["y"], z["names"]
    K = json.load(open(f"{root}/spec_{e}.json"))
    rules = {"score": PICK[e], "rank": G[int(np.argmin([K["d4g" + g]["rankme"] for g in G]))], "documented": DOC[e], "finest": "1"}
    pid = np.array(["_".join(re.split("_", n)[:2]) for n in names])
    U = np.unique(pid)
    ix = [np.where(pid == u)[0] for u in U]
    A = {r: float(np.mean([np.nanmean(aucs(y, p)) for p in P[r]])) for r in P}
    best = max(G, key=lambda g: A["d4g" + g])
    C = {"detail": ("d8g1", "d4g1"), "scale": ("d4g4", "d4g1"), "enlarge": ("d4g" + DOC[e], "d4g4"), **{"regret_" + k: ("d4g" + best, "d4g" + g) for k, g in rules.items()}}
    rng, D = np.random.default_rng(0), {k: [] for k in C}
    for _ in range(B):
        i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
        val = {r: np.mean([np.nanmean(aucs(y[i], P[r][s][i])) for s in rng.integers(0, len(P[r]), 3)]) for r in {r for c in C.values() for r in c}}
        for k, (a, b) in C.items():
            D[k].append(val[a] - val[b])
    D["detail_minus_scale"] = np.array(D["detail"]) - np.array(D["scale"])
    d = {k: A[a] - A[b] for k, (a, b) in C.items()}
    d["detail_minus_scale"] = d["detail"] - d["scale"]
    R = {"auroc": A, "variant": "plain", "seeds": len(P["d4g1"]), "best": best, "rules": rules,
         **{k: {"diff": d[k], "lo": float(np.quantile(D[k], .025)), "hi": float(np.quantile(D[k], .975))} for k in D}}
    json.dump(R, open(f"{root}/heldout4_{e}_{split}.json", "w"), indent=1)
    print(e, split, {k: round(v, 4) for k, v in A.items()}, *[f"\n  {k}: {R[k]['diff']:+.4f} [{R[k]['lo']:+.4f}, {R[k]['hi']:+.4f}]" for k in D], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
