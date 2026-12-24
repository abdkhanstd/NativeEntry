"""Outside scans for the entries: apply the final heads, then statistics per set and over the mean of the sets.
python -m lat.external_new predict --feats NEW --labels labels.csv --final FINAL --jobs RUN=folder,RUN/unch=folder:HEADRUN --out P.npz
python -m lat.external_new stats --sets basel=P.npz:labels.csv,... --cmp "A-B,A-C:ni" --out O.json
A run name is RUN, RUN/unch (heads of another read, unchanged), @plain for the plain heads, "+" joins entry seeds."""
import argparse
import csv
import json
import os

import numpy as np
import torch

from lat.data import LABELS
from lat.external_eval import F2, wauc


def names_of(p):
    return [r["name"] for r in csv.DictReader(open(p)) if r["kept"] == "1"]


def predict(a):
    from lat.distill import infer
    from lat.fold import load_head
    names, out = names_of(a.labels), {}
    for j in a.jobs.split(","):
        run, f = j.split("=")
        f, h = (f.split(":") + [run])[:2]
        t = torch.from_numpy(np.stack([np.load(os.path.join(a.feats, f, n + ".npy")) for n in names]))[:, None]
        for v in ("plain", "glance"):
            ck = [os.path.join(a.final, h, f"{v}_s{s}.pt") for s in range(5)]
            if not all(map(os.path.exists, ck)):
                continue
            out[f"{run}@{v}"] = np.stack([torch.sigmoid(infer(load_head(p, t.shape[-1]), t)).numpy() for p in ck]).astype(np.float32)
    np.savez_compressed(a.out, names=np.array(names), **out)
    print(len(names), list(out), flush=True)


def truth(p, names):
    lab = {r["name"]: r for r in csv.DictReader(open(p)) if r["kept"] == "1"}
    if "pleural_ml" in lab[names[0]]:
        return F2, np.array([[float(lab[n]["pleural_ml"]) >= 5, float(lab[n]["pericardial_ml"]) >= 5] for n in names]).astype(float)
    F = [f for f in LABELS if f in lab[names[0]]]
    Y = np.array([[float(lab[n][f]) for f in F] for n in names])
    k = [i for i in range(len(F)) if 20 <= Y[:, i].sum() <= len(names) - 20]
    return [F[i] for i in k], Y[:, k]


def stats(a):
    cmp = [(c.split(":")[0].split("-"), c.endswith(":ni")) for c in a.cmp.split(",")]
    key = lambda k: k if "@" in k else k + "@glance"
    runs, B, V, res = sorted({key(k) for c, _ in cmp for k in c} | {key(k) for k in a.runs.split(",") if k}), a.B, {}, {"sets": {}, "mean": {}}
    for q in a.sets.split(","):
        s, f, lab = q.split("=")[0], *q.split("=")[1].rsplit(":", 1)
        z = np.load(f)
        names = [str(n) for n in z["names"]]
        FS, Y = truth(lab, names)
        J, N = [LABELS.index(f) for f in FS], len(names)
        rng = np.random.default_rng(1)
        w = np.vstack([np.ones(N), rng.multinomial(N, np.full(N, 1 / N), B)]).astype(float)
        V[s] = {}
        for k in runs:
            r, v = k.split("@")
            parts = r.split("+")
            suf = "/unch" if parts[-1].endswith("/unch") else ""
            A = np.array([[np.mean([wauc(Y[:, i], h[:, j], w) for i, j in enumerate(J)], 0) for h in z[f"{p.replace('/unch', '')}{suf}@{v}"]] for p in parts])  # runs, heads, B+1
            g = np.random.default_rng(sum(map(ord, k)) + len(s))
            n = max(3, len(parts))
            m = A[g.integers(0, len(parts), (n, B + 1)), g.integers(0, 5, (n, B + 1)), np.arange(B + 1)].mean(0)
            m[0] = A[..., 0].mean()
            V[s][k] = m
        res["sets"][s] = {"n": N, "findings": dict(zip(FS, Y.sum(0).astype(int).tolist())), "auroc": {k: float(m[0]) for k, m in V[s].items()}}
    V["mean"] = {k: np.mean([V[s][k] for s in res["sets"]], 0) for k in runs}
    res["mean"]["auroc"] = {k: float(m[0]) for k, m in V["mean"].items()}
    for s, d in V.items():
        out, p = {}, []
        for c, ni in cmp:
            x = d[key(c[0])] - d[key(c[1])]
            t, b = (-a.margin if ni else 0.0), x[1:]
            one = (np.sum(b <= t) + 1) / (B + 1)
            p.append(float(one if ni else min(1.0, 2 * min(one, (np.sum(b >= t) + 1) / (B + 1)))))
            out["-".join(c) + (":ni" if ni else "")] = {"diff": float(x[0]), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), "p": p[-1]}
        run = 0.0
        for r, j in enumerate(np.argsort(p)):
            run = max(run, min(1.0, (len(p) - r) * p[j]))
            list(out.values())[j]["holm"] = run
        (res["mean"] if s == "mean" else res["sets"][s])["cmp"] = out
        print(s, {k: round(float(v[0]), 4) for k, v in d.items()})
        for k, v in out.items():
            print("  ", k, f"{v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] p {v['p']:.4f} holm {v['holm']:.4f}")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["predict", "stats"])
    for k in ["feats", "labels", "final", "jobs", "sets", "cmp"]:
        ap.add_argument(f"--{k}")
    ap.add_argument("--runs", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    predict(a) if a.what == "predict" else stats(a)
