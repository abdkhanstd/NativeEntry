"""Score the saved heads on the external effusion scans (docs/external_test_plan.md). No training, no tuning.
python -m lat.external_eval --feats DIR --labels labels.csv --runs DIR --encoder ctfm --out O.npz      (probabilities)
python -m lat.external_eval --stats ctfm.npz merlin.npz --labels labels.csv --out O.json               (statistics)"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np
import torch

from lat.data import LABELS

F2 = ["Pleural effusion", "Pericardial effusion"]
HEADS = {"ctfm": {"P1": (["rm1_s*"], "base@1"), "P2": (["rm2_s*"], "base@2"), "G2": (["wkf2_s*", "kf2_s[234]"], "kdfeat@2"),
                  "C2": (["selfkf2_s*"], "kdfeat@2"), "Cs2": (["rself2_s*"], "kd@2"), "K2": (["rm2_s*"], "kd@2")},
         "merlin": {"P1": (["mer_s*"], "base@1"), "P2": (["mer_s*"], "base@2"), "G2": (["mer_s*"], "kdfeat@2"),
                    "C2": (["mec_s*"], "kdfeat@2"), "Cs2": (["mec_s*"], "kd@2"), "K2": (["mer_s*"], "kd@2")},
         "merlin150": {"P15": (["mef_s*"], "base@150"), "G15": (["mef_s*"], "kdfeat@150")}}  # read at factor 1.5, post hoc


def predict(a):
    from lat.distill import infer, view
    from lat.train_views import ViewFusion
    names = [r["name"] for r in csv.DictReader(open(a.labels)) if r["kept"] == "1"]
    X = []
    for n in names:  # one file at a time: large sets exceed the limit of open files otherwise
        with np.load(os.path.join(a.feats, n + ".npz")) as z:
            X.append(z["tokens"])
            fac = [int(f) for f in z["reads"]]
    b = {"names": names, "x": torch.from_numpy(np.stack(X)), "factors": fac,
         "cost": torch.ones(len(names), len(fac)), "y": torch.zeros(len(names), len(LABELS))}
    out = {"names": np.array(names)}
    for h, (pats, key) in HEADS[a.encoder].items():
        ck = sorted(p for q in pats for p in glob.glob(os.path.join(a.runs, q, key + ".pt")))
        assert len(ck) == 5, (h, ck)
        P = []
        for p in ck:
            c = torch.load(p, map_location="cuda", weights_only=False)
            m = ViewFusion(1, C=c.get("C", 512), d=c["d"], drop=c["drop"], fusion="late", grid=tuple(c.get("grid", (4, 6, 6)))).cuda()
            m.load_state_dict(c["state"])
            P.append(torch.sigmoid(infer(m, view(b, c["factor"])).float()).cpu().numpy())
        out[h] = np.stack(P).astype(np.float32)
    np.savez_compressed(a.out, **out)
    print(a.encoder, len(names), list(out), flush=True)


def wauc(y, p, w):  # AUROC under case weights w (B, N); ties count one half
    u, g = np.unique(p, return_inverse=True)
    n = len(u)
    pos = np.stack([np.bincount(g, r * y, n) for r in w])
    neg = np.stack([np.bincount(g, r * (1 - y), n) for r in w])
    below = np.cumsum(neg, 1) - neg
    return (pos * (below + neg / 2)).sum(1) / np.maximum(pos.sum(1) * neg.sum(1), 1e-9)


def stats(a):
    lab = {r["name"]: r for r in csv.DictReader(open(a.labels)) if r["kept"] == "1"}
    D = {}
    for f in a.stats:
        e = os.path.basename(f).split(".")[0].split("_")[-1]
        D[e] = np.load(f)
    names = [str(n) for n in next(iter(D.values()))["names"]]
    N, sets = len(names), {}
    if "pleural_ml" in lab[names[0]]:  # segmented volumes
        ml = np.array([[float(lab[n]["pleural_ml"]), float(lab[n]["pericardial_ml"])] for n in names])
        sets = {f"ml{t}": (F2, (ml > 0 if t == 0 else ml >= t).astype(float)) for t in (5, 0, 10, 25)}
    else:  # one 0/1 column per finding; findings with at least 20 positive scans are scored
        F = [f for f in LABELS if f in lab[names[0]]]
        Y = np.array([[float(lab[n][f]) for f in F] for n in names])
        k = [i for i in range(len(F)) if 20 <= Y[:, i].sum() <= N - 20]
        sets = {"main": ([F[i] for i in k], Y[:, k])}
    w = np.vstack([np.ones(N), np.random.default_rng(1).multinomial(N, np.full(N, 1 / N), 1000)]).astype(float)
    res = {"n": N}
    for key, (FS, Y) in sets.items():
        J = [LABELS.index(f) for f in FS]
        R = {"positives": dict(zip(FS, Y.sum(0).astype(int).tolist()))}
        S, E, PF = {}, {}, {}
        for e, d in D.items():
            for h in (k for k in d.files if k != "names"):
                A = np.stack([[wauc(Y[:, k], d[h][s][:, j], w) for k, j in enumerate(J)] for s in range(5)])  # (5, 2, B+1)
                pick = np.random.default_rng(sum(map(ord, e + h))).integers(0, 5, (1001, 5))
                pick[0] = np.arange(5)
                at = lambda q: q[pick, np.arange(1001)[:, None]].mean(1)
                S[f"{e}:{h}"] = at(A.mean(1))
                PF[f"{e}:{h}"] = [at(A[:, k]) for k in range(len(J))]
                E[f"{e}:{h}"] = np.mean([wauc(Y[:, k], d[h].mean(0)[:, j], w) for k, j in enumerate(J)], 0)
        ci = lambda v: [float(v[0]), *(float(q) for q in np.percentile(v[1:], [2.5, 97.5]))]

        def test(v, m=0.0):  # normal p for difference (two-sided), or for non-inferiority at margin m (one-sided)
            z = (v[0] + m) / v[1:].std()
            return float(0.5 * math.erfc(z / math.sqrt(2))) if m else float(math.erfc(abs(z) / math.sqrt(2)))

        R["auroc"] = {k: {"single": ci(S[k]), "ens": ci(E[k]), **{f: ci(PF[k][i]) for i, f in enumerate(FS)}} for k in S}
        R["diff"] = {}
        for e in D:
            for u, v in (("G2", "P2"), ("G2", "P1"), ("P2", "P1"), ("G2", "C2"), ("G2", "Cs2"), ("K2", "P2"), ("C2", "P2"),
                         ("G15", "P15"), ("G15", "P1"), ("P15", "P1"), ("G15", "G2")):
                x, y = f"{e}:{u}", f"{e}:{v}"
                if x not in S or y not in S:
                    continue
                q = {"single": ci(S[x] - S[y]), "p": test(S[x] - S[y]), "ens": ci(E[x] - E[y]), "p_ens": test(E[x] - E[y]),
                     **{f: ci(PF[x][i] - PF[y][i]) for i, f in enumerate(FS)}}
                if v == "P1":
                    q["p_ni_0.01"], q["p_ni_0.01_ens"] = test(S[x] - S[y], .01), test(E[x] - E[y], .01)
                R["diff"][f"{e}:{u}-{v}"] = q
        res[key] = R
    first = next(iter(sets))
    ps = sorted((res[first]["diff"][f"{e}:G2-P2"]["p"], e) for e in D)
    adj, run = {}, 0.0
    for i, (p, e) in enumerate(ps):
        run = max(run, min(1.0, p * (len(ps) - i)))
        adj[e] = run
    res["holm_primary"] = adj
    json.dump(res, open(a.out, "w"), indent=1)
    r = res[first]
    print(N, r["positives"], "Holm", adj)
    for k, v in r["auroc"].items():
        print(k, {q: round(x[0], 3) for q, x in v.items()})
    for k, v in r["diff"].items():
        print(k, {q: ([round(t, 4) for t in x] if isinstance(x, list) else round(x, 4)) for q, x in v.items()})


def main():
    ap = argparse.ArgumentParser()
    for k in ["feats", "runs", "encoder"]:
        ap.add_argument(f"--{k}")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", nargs="+")
    a = ap.parse_args()
    stats(a) if a.stats else predict(a)


if __name__ == "__main__":
    main()
