"""The loss of an ordinary read pooled by 4, split into detail and scale by steps of equal size, for one encoder:
x(1,1) - x(4,1) removes the detail and keeps the grid, x(4,1) - x(4,4) keeps the information and coarsens the grid.
Also the two halves of the grid step (1 to 2, 2 to 4) and the detail step 4 to 8. Patient bootstrap with head seeds, all
steps of an encoder on the same resamples. All encoders use plain heads trained on 3,200 scans; with "distilled" CT-FM and
Merlin use their distilled heads trained on 6,400 scans. usage: python -m lat.split_report ROOT ENCODER OUT [split] [plain|distilled]"""
import json
import re
import sys

import numpy as np

from lat.final_report import aucs

STEPS = {"detail_1_4": ("x11", "d4g1"), "scale_1_4": ("d4g1", "d4g4"), "detail_4_8": ("d4g1", "d8g1"), "grid_1_2": ("d4g1", "d4g2"),
         "grid_2_4": ("d4g2", "d4g4"), "total": ("x11", "d4g4")}


def folder(root, e, r, heads):
    if e in ("ctfm", "merlin"):
        if heads == "plain":
            return f"{root}/r14/fin/{e}_{r}"
        return f"{root}/fold/final/{e[0]}_" + {"x11": "1", "d4g4": "4"}.get(r, r)
    if r == "x11":
        return f"{root}/x11/fin/{e}"
    return f"{root}/held/{e}_{r}" if e in ("voco", "mednet") else f"{root}/c1/fin/{e}_{r}"


def main(root, e, out, split="test", heads="plain", B=1000):
    v, P = "glance" if heads == "distilled" else "plain", {}
    for r in ("x11", "d4g1", "d4g2", "d4g4", "d8g1"):
        z = np.load(f"{folder(root, e, r, heads)}/own_{split}.npz")
        P[r], y, names = z[v], z["y"], z["names"]
    pid = np.array(["_".join(re.split("_", n)[:2]) for n in names])
    U = np.unique(pid)
    ix = [np.where(pid == u)[0] for u in U]
    A = {r: float(np.mean([np.nanmean(aucs(y, p)) for p in P[r]])) for r in P}
    rng, D = np.random.default_rng(0), {k: [] for k in STEPS}
    for _ in range(B):
        i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
        val = {r: np.mean([np.nanmean(aucs(y[i], P[r][s][i])) for s in rng.integers(0, len(P[r]), 3)]) for r in P}
        for k, (a, b) in STEPS.items():
            D[k].append(val[b] - val[a])  # negative = loss
    d = {k: A[b] - A[a] for k, (a, b) in STEPS.items()}
    for k, a, b in (("detail_minus_scale", "detail_1_4", "scale_1_4"), ("detail48_minus_grid12", "detail_4_8", "grid_1_2"), ("detail48_minus_grid24", "detail_4_8", "grid_2_4")):
        D[k], d[k] = np.array(D[a]) - np.array(D[b]), d[a] - d[b]
    R = {"auroc": A, "seeds": len(P["x11"]), **{k: {"diff": d[k], "lo": float(np.quantile(D[k], .025)), "hi": float(np.quantile(D[k], .975))} for k in D}}
    json.dump(R, open(f"{out}/split_{e}_{split}" + ("_distilled" if heads == "distilled" else "") + ".json", "w"), indent=1)
    print(e, split, {k: round(x, 4) for k, x in A.items()}, *[f"\n  {k}: {R[k]['diff']:+.4f} [{R[k]['lo']:+.4f}, {R[k]['hi']:+.4f}]" for k in D], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
