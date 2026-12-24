"""merge: adds the new predictions to those of r21. agree: agreement with the sharp read on the external scans (no labels) of every depth, with the choice of both forms of the rule."""
import json, os, sys
import numpy as np
from scipy.stats import rankdata
W = os.path.join(os.environ.get('NE_WORK', 'work'), '')  # run folder; the names below it are those of our runs
P, D = W, W + "r58/"
S = ("basel", "val1", "val2")
if sys.argv[1] == "merge":
    for s in S:
        a, b = np.load(f"{P}r21/all_{s}.npz"), np.load(f"{D}new_{s}.npz")
        assert (a["names"] == b["names"]).all()
        np.savez_compressed(f"{D}all_{s}.npz", **{k: z[k] for z in (a, b) for k in z.files}); print(s, len(b.files), len(b["names"]))
    sys.exit()
R = lambda p: np.apply_along_axis(rankdata, 0, p)
O = {}
for s in S:
    z = np.load(f"{D}all_{s}.npz")
    for e, ref, L, cheap in (("CT-FM", "c_d1.5g1.5@glance", ["c_lad_5", "c_lad_4", "c_lad_3", "c_lad_0"], 3), ("Merlin", "m_15@glance", ["m_lad_3_36", "m_lad_3_24", "m_lad_3", "m_lad_0"], 3)):
        r = R(z[ref].mean(0)); A = {}
        for k in L + [L[0][:2] + "enlL", "c_e4swL" if e == "CT-FM" else "m_m24swL"]:
            q = R(z[k + "/unch@glance"].mean(0)); A[k] = float(np.mean([np.corrcoef(q[:, j], r[:, j])[0, 1] for j in range(r.shape[1])]))
        c = [next(k for k in M if A[k] >= max(A[q] for q in M) - 0.02) for M in (L, L[:cheap])]
        O[f"{e} {s}"] = {"agreement": A, "choice": c[0], "choice among cheaper depths": c[1]}; print(e, s, {k: round(v, 4) for k, v in A.items()}, c)
json.dump(O, open(D + "agree.json", "w"), indent=1)
