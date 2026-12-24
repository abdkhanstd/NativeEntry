"""NativeEntry on a third encoder (Sybil), scored by the plan in docs/test_plan.md: planned family of two tests on the
test scans (Holm, B = 10,000), secondary differences with B = 1,000. usage: python -m lat.syb_report DIR OUT.json
DIR/fin/READ/own_{split}.npz: new heads. DIR/unch/READ_{split}.npz: heads of the sharp read, unchanged."""
import json
import os
import re
import sys
import zlib

import numpy as np

from lat.final_report import ece
from lat.final_score import aucs

E = ["e0", "e1", "e2"]
READS = ["full", "sharp", "two", "coarse_enl", "coarse_own", "stu"]


def main(d, out):
    R = {}
    for sp in ("dev", "test"):
        P, y, names = {}, None, None
        for k in READS + E:
            for t, f in (("new", f"{d}/fin/{k}/own_{sp}.npz"), ("old", f"{d}/unch/{k}_{sp}.npz")):
                if os.path.exists(f):
                    z = np.load(f)
                    assert names is None or (z["names"] == names).all()
                    y, names, P[t, k] = z["y"].astype(float), z["names"], z["plain"]
        pid = np.array(["_".join(re.split("_", n)[:2]) for n in names])
        U, inv = np.unique(pid, return_inverse=True)
        ix = [np.where(inv == j)[0] for j in range(len(U))]
        runs = lambda t, k: [P[t, r] for r in (E if k == "entry" else [k])]
        mac = lambda p, i: np.nanmean(aucs(y[i], p[i]))
        full = np.arange(len(y))
        A = {f"{t}/{k}": float(np.mean([mac(p, full) for L in runs(t, k) for p in L])) for t in ("new", "old") for k in READS + ["entry"] if all((t, r) in P for r in (E if k == "entry" else [k]))}

        def diff(a, b, B):
            rng, La, Lb, D = np.random.default_rng(zlib.crc32(f"{a}|{b}".encode())), runs(*a), runs(*b), []
            for _ in range(B):
                i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
                pick = lambda L: np.mean([mac(L[r][rng.integers(len(L[r]))], i) for r in rng.integers(0, len(L), 3)])  # as lat.final_report
                D.append(pick(La) - pick(Lb))
            D, x = np.array(D), A["/".join(a)] - A["/".join(b)]
            return {"diff": x, "lo": float(np.quantile(D, .025)), "hi": float(np.quantile(D, .975)), "p_two": float(min(1, 2 * (min((D <= 0).sum(), (D >= 0).sum()) + 1) / (B + 1))),
                    "p_ni": float(((D <= -0.01).sum() + 1) / (B + 1)), "B": B}
        n, o = lambda k: ("new", k), lambda k: ("old", k)
        big = 10000 if sp == "test" else 1000
        C = {"T1 new entry - sharp (NI)": diff(n("entry"), n("sharp"), big), "T2 old entry - 2x": diff(o("entry"), o("two"), big)}
        for name, a, b in (("new entry - 2x", n("entry"), n("two")), ("new entry - alone", n("entry"), n("stu")), ("new entry - full", n("entry"), n("full")), ("new entry - coarse own", n("entry"), n("coarse_own")),
                           ("new entry - coarse enlarged", n("entry"), n("coarse_enl")), ("new coarse enlarged - sharp", n("coarse_enl"), n("sharp")), ("new 2x - sharp", n("two"), n("sharp")),
                           ("old entry - sharp", o("entry"), n("sharp")), ("old 2x - sharp", o("two"), n("sharp")), ("old alone - sharp", o("stu"), n("sharp")), ("old entry - alone", o("entry"), o("stu")),
                           ("old coarse own - sharp", o("coarse_own"), n("sharp")), ("old coarse enlarged - sharp", o("coarse_enl"), n("sharp"))):
            C[name] = diff(a, b, 1000)
        p = {"T1 new entry - sharp (NI)": C["T1 new entry - sharp (NI)"]["p_ni"], "T2 old entry - 2x": C["T2 old entry - 2x"]["p_two"]}
        h, m = {}, 0
        for r, k in enumerate(sorted(p, key=p.get)):
            m = max(m, min(1, p[k] * (2 - r)))
            h[k] = m
        q = {k: {"ece": float(np.mean([ece(y.ravel(), p.ravel()) for L in runs(*k.split("/")) for p in L]))} for k in ("new/entry", "new/sharp", "old/entry", "old/two")}
        ok = (h["T1 new entry - sharp (NI)"] < .05, h["T2 old entry - 2x"] < .05 and C["T2 old entry - 2x"]["diff"] > 0)
        R[sp] = {"auroc": A, "per_entry": {t: [float(np.mean([mac(p, full) for p in P[t, r]])) for r in E] for t in ("new", "old")}, "cmp": C, "holm": h, "quality": q, "T1": bool(ok[0]), "T2": bool(ok[1]), "transfers": bool(all(ok))}
        print(sp, {k: round(v, 4) for k, v in A.items()}, "\n", R[sp]["per_entry"], q)
        for k, v in C.items():
            print(f"  {k}: {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] p2={v['p_two']:.4f} pNI={v['p_ni']:.4f} B={v['B']}")
        print("  Holm", h, "T1", ok[0], "T2", ok[1], "TRANSFERS" if all(ok) else "does not transfer", flush=True)
    json.dump(R, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
