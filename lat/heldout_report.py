"""Detail and scale on four encoders (test set): macro AUROC of the reads x(d, g) with new heads, and the two steps
detail (8:1 - 4:1, same grid, less information) and scale (4:4 - 4:1, same information, coarser grid), with a patient
bootstrap that also resamples head seeds, as in final_report."""
import json
import os
import re
import sys

import numpy as np

from lat.final_report import aucs

READS = ["d4g1", "d8g1", "d4g2", "d8g2", "4", "d8g4"]
R = os.environ.get("NE_ROOT", "work")  # working folder with final/ (CT-FM, Merlin) and held/ (the other encoders)
ENC = {"ctfm": (R + "/final/c_{}", "glance"), "merlin": (R + "/final/m_{}", "glance"),
       "voco": (R + "/held/voco_{}", "plain"), "mednet": (R + "/held/mednet_{}", "plain")}


def main(out, B=1000):
    R = {}
    for e, (pat, v) in ENC.items():
        P = {}
        for r in READS:
            rr = r if e in ("ctfm", "merlin") or r != "4" else "d4g4"
            z = np.load(pat.format(rr) + "/own_test.npz")
            P[r], y, names = z[v], z["y"], z["names"]
        pid = np.array(["_".join(re.split("_", n)[:2]) for n in names])
        U = np.unique(pid)
        ix = [np.where(pid == u)[0] for u in U]
        A = {r: float(np.mean([np.nanmean(aucs(y, p)) for p in P[r]])) for r in READS}
        rng, D = np.random.default_rng(0), []
        for b in range(B):
            i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
            val = {r: np.mean([np.nanmean(aucs(y[i], P[r][s][i])) for s in rng.integers(0, len(P[r]), 3)]) for r in ("d4g1", "d8g1", "4")}
            D.append((val["d8g1"] - val["d4g1"], val["4"] - val["d4g1"]))
        D = np.array(D)
        st = lambda j, d: {"diff": d, "lo": float(np.quantile(D[:, j], 0.025)), "hi": float(np.quantile(D[:, j], 0.975))}
        R[e] = {"auroc": A, "detail": st(0, A["d8g1"] - A["d4g1"]), "scale": st(1, A["4"] - A["d4g1"]), "variant": v, "seeds": len(P["d4g1"])}
        print(e, {k: round(x, 4) for k, x in A.items()}, "detail", round(R[e]["detail"]["diff"], 4), "scale", round(R[e]["scale"]["diff"], 4), flush=True)
    json.dump(R, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
