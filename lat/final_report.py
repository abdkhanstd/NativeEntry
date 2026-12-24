"""Everything the paper reports on the CT-RATE sets from the predictions of lat.final_read: families of tests, per finding
differences, calibration. To be run after the plan is frozen. python -m lat.final_report --root FINAL --split test --out O.json"""
import argparse
import json
import os
import re
import zlib

import numpy as np

from lat.final_score import aucs

CE, ME = "c_e4s_0+c_e4s_1+c_e4s_2", "m_m24s_0+m_m24s_1+m_m24s_2"
UN = lambda k: "+".join(r + "/unch" for r in k.split("+"))
FAM = {"primary": [(CE, "c_2", 0), (ME, "m_2", 0), (CE, "c_d1.5g1.5", 1), (ME, "m_15", 1)],
       "unchanged": [(UN(CE), "c_stus/unch", 0), (UN(CE), "c_d6g6/unch", 0), (UN(CE), "c_e4s_hnd/unch", 0),
                     (UN(ME), "m_stums/unch", 0), (UN(ME), "m_d2x3g2x3/unch", 0), (UN(ME), "m_m24s_hnd/unch", 0)]}
CF, MF = "c_e4syn+c_e4syn_1+c_e4syn_2", "m_m24syn+m_m24syn_1+m_m24syn_2"  # entries trained on procedural volumes only
DATAFREE = {"datafree": [(CF, CE, 1), (MF, ME, 1)]}
SF = "c_stusyn+c_stusyn_1+c_stusyn_2"  # stand-alone network (whole encoder replaced) trained on procedural volumes, three seeds
DF_SECOND = [(CF, CE, 0), (MF, ME, 0), (CF, "c_2", 0), (MF, "m_2", 0), (UN(CF), UN(CE), 0), (UN(MF), UN(ME), 0), (UN(CF), "c_d1.5g1.5", 0), (UN(MF), "m_15", 0),
             (SF, "c_stus", 0), (SF, CF, 0), (SF, CE, 0), (SF, "c_d1.5g1.5", 0), (SF, "c_1", 0), ("m_stumssyn", "m_stums", 0), ("m_stumssyn", ME, 0), ("m_stumssyn", "m_15", 0),
             (UN(SF), "c_stus/unch", 0), ("m_stumssyn/unch", "m_stums/unch", 0),
             ("c_e4syn2", CE, 0), ("m_m24syn2", ME, 0), ("c_e4syn2/unch", UN(CE), 0), ("m_m24syn2/unch", UN(ME), 0)]
PRE = {"c": [CE, "c_1", ["c_d1.5g1.5", "c_2", "c_3", "c_4", "c_d6g1.5", "c_d6g6", "c_d2g1", "c_d4g1", "c_d8g1", "c_d4g2", "c_d8g2", "c_d8g4", "c_stus", "c_ad2", "c_e4s_hnd", "c_e4s_deep", "c_e4s_lin", "c_e4s_c100", "c_e4m", "c_e42", "c_e5b"]],
       "m": [ME, "m_1", ["m_15", "m_2", "m_3", "m_4", "m_d2x3g1x1.5", "m_d2x3g2x3", "m_d4g1", "m_d8g1", "m_d4g2", "m_d8g2", "m_d8g4", "m_stums", "m_m24s_hnd", "m_m24s_c100", "m_m24b", "m_m24sL", "m_m30b", "m_m3"]]}


PLANNED = {"primary", "unchanged", "datafree", "jensen", "restore", "rivals"}
# rival that repairs the output of the frozen encoder's own coarse read (lat.restore)
RESTORE = {"restore": [(UN(CE), "c_rest/unch", 0), (UN(ME), "m_rest/unch", 0)]}
R_SECOND = [(CE, "c_rest", 0), (ME, "m_rest", 0), ("c_rest", "c_stus", 0), ("m_rest", "m_stums", 0), ("c_rest/unch", "c_stus/unch", 0), ("m_rest/unch", "m_stums/unch", 0),
            ("c_rest/unch", "c_d1.5g1.5", 0), ("m_rest/unch", "m_15", 0), ("c_rest", "c_2", 0), ("m_rest", "m_2", 0), ("c_rest/unch", "c_2/unch", 0), ("m_rest/unch", "m_2/unch", 0)]


def rivals(pick):
    """Fair rivals: every rival in the version (trained on crops or on whole scans) that is better on the development scans
    (lat.rival_pick). Planned family of four: existing heads, NativeEntry against {stand-alone, restorer} x {CT-FM, Merlin}."""
    plan, sec = [], []
    for e, E, sharp, two, w in (("c", CE, "c_d1.5g1.5", "c_2", "c_e4sw"), ("m", ME, "m_15", "m_2", "m_m24sw")):
        for r in ("alone", "rest"):
            u, o = pick[e][r]["unch"] + "/unch", pick[e][r]["own"]
            plan.append((UN(E), u, 0))
            sec += [(E, o, 0), (w + "/unch", u, 0), (w, o, 0), (u, sharp, 0), (o, sharp, 0), (u, two + "/unch", 0), (o, two, 0)]
            sec += [(UN(E), v + "/unch", 0) for v in pick[e][r]["versions"]] + [(E, v, 0) for v in pick[e][r]["versions"]]
        sec += [(pick[e]["rest"]["unch"] + "/unch", pick[e]["alone"]["unch"] + "/unch", 0), (pick[e]["rest"]["own"], pick[e]["alone"]["own"], 0)]
        sec += [(w + "/unch", UN(E), 0), (w, E, 0), (w + "/unch", sharp, 0), (w, sharp, 0), (w + "/unch", two + "/unch", 0), (w, two, 0)]
    return plan, list(dict.fromkeys(q for q in sec if q not in plan))


RD = lambda k, r: "+".join(x + "/" + r for x in k.split("+"))  # another read of the same runs
JENSEN = {"jensen": [(RD(CE, "jen"), UN(CE), 0), (RD(ME, "jen"), UN(ME), 0)]}
J_SECOND = [(RD(E, r), UN(E), 0) for E in (CE, ME) for r in ("jrnd", "jmean", "cas30s", "cas30e", "cas30r")] + \
           [(RD(E, "jen"), RD(E, r), 0) for E in (CE, ME) for r in ("jrnd", "jmean")] + [(RD(E, "cas30s"), RD(E, r), 0) for E in (CE, ME) for r in ("cas30e", "cas30r")] + \
           [(RD(CE, r), "c_d1.5g1.5", 0) for r in ("jen", "cas30s")] + [(RD(ME, r), "m_15", 0) for r in ("jen", "cas30s")] + \
           [(RD(CE, "jen"), "c_d1.5g1.5", 1), (RD(ME, "jen"), "m_15", 1), (RD(ME, "cas30s"), "m_15", 1)] + \
           [(e + "/jen", e + "/unch", 0) for e in ("c_e4s_0", "m_m24s_0", "c_e4syn", "m_m24syn")]


def ece(y, p, n=15):
    b = np.minimum((p * n).astype(int), n - 1)
    return sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(n) if (b == k).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--B_planned", type=int, default=10000, help="resamples for the planned families (primary, unchanged, datafree)")
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--only", default="", help="datafree: only the family of the data-free entries and its secondary comparisons")
    ap.add_argument("--pairs", default="", help="only these secondary comparisons, A-B,A-B,... (each pair has its own random stream, so the result is the same as in the full report)")
    ap.add_argument("--pick", default="", help="with --only rivals: the versions picked on the development scans (lat.rival_pick)")
    a = ap.parse_args()
    K, M = {}, {}

    def load(k, v="glance"):
        if (k, v) not in K:
            L = []
            for r in k.split("+"):
                run, read = (r.split("/") + ["own"])[:2]
                f = os.path.join(a.root, run, f"{read}_{a.split}.npz")
                if not os.path.exists(f):
                    return None
                z = np.load(f)
                n = [str(t) for t in z["names"]]
                assert M.setdefault("names", n) == n
                M["y"] = z["y"].astype(np.float64)
                if v not in z.files:
                    return None
                L.append(z[v])
            K[k, v] = L
        return K[k, v]
    load("c_1")
    cmp = [(f, A, B, "glance", "glance", ni) for f, q in FAM.items() for A, B, ni in q]
    for e, (E, full, others) in PRE.items():
        cmp += [("second", E, o, "glance", "glance", 0) for o in [full] + others] + [("second", E, o, "plain", "plain", 0) for o in (full, f"{e}_2", "c_d1.5g1.5" if e == "c" else "m_15")]
        cmp += [("second", E, full, "glance", "plain", 0), ("second", UN(E), E, "glance", "glance", 0), ("second", UN(E), "c_d1.5g1.5" if e == "c" else "m_15", "glance", "glance", 0)]
        cmp += [("second", UN(E), o + "/unch", "glance", "glance", 0) for o in others] + [("second", UN(E), o, "plain", "plain", 0) for o in ("c_d1.5g1.5" if e == "c" else "m_15",)]
    c0, m0 = [("second", A, B, "glance", "glance", 0) for A, B in (("c_2", "c_1"), ("c_d1.5g1.5", "c_1"), ("c_d8g1", "c_1"), ("c_d8g1", "c_2"))], [("second", A, B, "glance", "glance", 0) for A, B in (("m_2", "m_1"), ("m_15", "m_1"), ("m_d8g1", "m_1"), ("m_d8g1", "m_2"), ("m_d2x3g2x3", "m_d2x3g1x1.5"), ("m_d2x3g1x1.5", "m_15"))]
    c0 += [("second", r + "/unch", "c_d1.5g1.5", "glance", "glance", 0) for r in ("c_2", "c_stus", "c_d6g6", "c_d6g1.5", "c_e4s_hnd")] + [("second", A, B, "glance", "glance", 0) for A, B in (("c_d8g1", "c_d8g4"), ("c_d4g1", "c_4"), ("c_d8g4", "c_1"), ("c_4", "c_1"), ("c_d4g1", "c_1"), ("c_d6g1.5", "c_d6g6"))]
    m0 += [("second", r + "/unch", "m_15", "glance", "glance", 0) for r in ("m_2", "m_stums", "m_d2x3g2x3", "m_m24s_hnd")] + [("second", A, B, "glance", "glance", 0) for A, B in (("m_d8g1", "m_d8g4"), ("m_d4g1", "m_4"), ("m_d8g4", "m_1"), ("m_4", "m_1"), ("m_d4g1", "m_1"))]
    if a.only == "jensen":
        FAM.clear()
        FAM.update(JENSEN)
        cmp = [("jensen", A, B, "glance", "glance", ni) for A, B, ni in JENSEN["jensen"]] + [("second", A, B, "glance", "glance", ni) for A, B, ni in J_SECOND]
        c0, m0 = [], []
    if a.pairs:
        FAM.clear()
        cmp = [("second", *q.split("-"), "glance", "glance", 0) for q in a.pairs.split(",")]
        c0, m0 = [], []
    if a.only == "restore":
        FAM.clear()
        FAM.update(RESTORE)
        cmp = [("restore", A, B, "glance", "glance", ni) for A, B, ni in RESTORE["restore"]] + [("second", A, B, "glance", "glance", ni) for A, B, ni in R_SECOND]
        c0, m0 = [], []
    if a.only == "rivals":
        plan, sec = rivals(json.load(open(a.pick)))
        FAM.clear()
        FAM["rivals"] = plan
        cmp = [("rivals", A, B, "glance", "glance", ni) for A, B, ni in plan] + [("second", A, B, "glance", "glance", ni) for A, B, ni in sec]
        c0, m0 = [], []
    if a.only == "datafree":
        FAM.clear()
        FAM.update(DATAFREE)
        cmp = [("datafree", A, B, "glance", "glance", ni) for A, B, ni in DATAFREE["datafree"]] + [("second", A, B, "glance", "glance", ni) for A, B, ni in DF_SECOND]
        c0, m0 = [], []
    cmp = [c for c in cmp + c0 + m0 if load(c[1], c[3]) is not None and load(c[2], c[4]) is not None]
    y = M["y"]
    pat = np.array(["_".join(re.split("_", n)[:2]) for n in M["names"]])
    U = np.unique(pat)
    ix = [np.where(pat == u)[0] for u in U]
    F, R = {}, {"split": a.split, "scans": len(y), "patients": len(U), "runs": {}, "cmp": [], "prev": y.mean(0).tolist()}
    for (k, v), L in K.items():
        f = np.array([[aucs(y, p) for p in r] for r in L])
        F[k, v] = f
        m = np.nanmean(f, -1)
        q = [p for r in L for p in r]
        R["runs"][f"{k}@{v}"] = {"auroc": float(m.mean()), "sd": float(m.std(1, ddof=1).mean()), "per_run": m.mean(1).tolist(), "per_finding": np.nanmean(f, (0, 1)).tolist(),
                                 "ens": float(np.nanmean(aucs(y, np.mean([p.mean(0) for p in L], 0)))),
                                 "brier": float(np.mean([((p - y) ** 2).mean() for p in q])), "ece": float(np.mean([ece(y.ravel(), p.ravel()) for p in q]))}
    # bootstrap per comparison, with its own random stream (seeded by the pair), so that adding or removing other
    # comparisons cannot change it: patients with all their scans, entries and heads drawn with replacement,
    # the same resamples for both reads of a pair; planned families get B_planned resamples, the others B
    D, S = [], []
    for fam, A, B, va, vb, ni in cmp:
        nb = a.B_planned if fam in PLANNED else a.B
        rng = np.random.default_rng([zlib.crc32(f"{A}@{va}|{B}@{vb}".encode()), 0])
        LA, LB, d_ = K[A, va], K[B, vb], np.zeros((nb, y.shape[1]))
        for b in range(nb):
            i = np.concatenate([ix[q] for q in rng.integers(0, len(U), len(U))])
            yb = y[i]
            d_[b] = (np.mean([aucs(yb, LA[r][rng.integers(len(LA[r]))][i]) for r in rng.integers(0, len(LA), 3)], 0)
                     - np.mean([aucs(yb, LB[r][rng.integers(len(LB[r]))][i]) for r in rng.integers(0, len(LB), 3)], 0))
        D.append(d_)
        S.append(np.nanmean(d_, -1))
    P = []
    for j, (fam, A, B, va, vb, ni) in enumerate(cmp):
        t, d = (-a.margin if ni else 0.0), F[A, va].mean((0, 1)) - F[B, vb].mean((0, 1))
        nb = len(S[j])
        one = (np.sum(S[j] <= t) + 1) / (nb + 1)
        p = one if ni else min(1.0, 2 * min(one, (np.sum(S[j] >= t) + 1) / (nb + 1)))
        P.append({"family": fam, "a": f"{A}@{va}", "b": f"{B}@{vb}", "ni": ni, "diff": float(np.nanmean(d)), "lo": float(np.percentile(S[j], 2.5)), "hi": float(np.percentile(S[j], 97.5)), "p": float(p), "B": nb,
                  "per_finding": [[float(d[k]), *map(float, np.nanpercentile(D[j][:, k], [2.5, 97.5]))] for k in range(len(d))]})
    for fam in FAM:
        q = [c for c in P if c["family"] == fam]
        run = 0.0
        for r, c in enumerate(sorted(q, key=lambda c: c["p"])):
            run = max(run, min(1.0, (len(q) - r) * c["p"]))
            c["holm"] = run
    R["cmp"] = P
    json.dump(R, open(a.out, "w"))
    for k, v in sorted(R["runs"].items(), key=lambda t: t[0]):
        print(f"{k:44s} {v['auroc']:.4f} ens {v['ens']:.4f} brier {v['brier']:.4f} ece {v['ece']:.4f}")
    for c in P:
        print(f"{c['family']:9s} {c['a']} - {c['b']}: {c['diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] p {c['p']:.4f}" + (f" holm {c['holm']:.4f}{' NI' if c['ni'] else ''}" if "holm" in c else ""))


if __name__ == "__main__":
    main()
