"""Heads on any read given as tokens (a folder of NAME.npy, or a factor of the cached views), paper's recipe.
Scans: the training scans present in --have (so that all reads use the same scans) and the development scans."""
import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from lat.common import macro_auroc
from lat.distill import fit, infer


def main():
    ap = argparse.ArgumentParser()
    for k in ["read", "have", "train_views", "dev_views", "teacher", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--variants", default="plain,glance")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=2400)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr, dv = (torch.load(p, weights_only=False, mmap=True) for p in (a.train_views, a.dev_views))
    have = {f.rsplit(".", 1)[0] for f in os.listdir(a.have)}
    perm = np.random.default_rng(2027).permutation(len(tr["names"]))[:a.n]
    ti, di = [int(i) for i in perm if tr["names"][i] in have], [i for i, n in enumerate(dv["names"]) if n in have]
    if os.path.isdir(a.read):
        x, xd = (torch.from_numpy(np.stack([np.load(os.path.join(a.read, b["names"][i] + ".npy")) for i in ids])) for b, ids in ((tr, ti), (dv, di)))
    else:
        k = list(tr["factors"]).index(int(a.read))
        x, xd = tr["x"][ti][:, k], dv["x"][di][:, k]
    y, yd = tr["y"][ti], dv["y"][di]
    T = torch.load(a.teacher, weights_only=False)
    assert T["names"] == tr["names"]
    soft, th = torch.sigmoid(T["logit"][ti]), T["hidden"][ti]
    h = SimpleNamespace(d=256, drop=0.2, lr=3e-4, wd=0.05, epochs=40, bs=64, alpha=0.5, T=1.0, beta=1.0, grid="")
    res = {"read": a.read, "n": len(ti), "dev": len(di)}
    for var in a.variants.split(","):
        b, ps = [], []
        for s in map(int, a.seeds.split(",")):
            m, best = fit(h, s, x[:, None], y, xd[:, None], yd, **(dict(soft=soft, thid=th) if var == "glance" else {}))
            b.append(round(best, 4)), ps.append(torch.sigmoid(infer(m, xd[:, None])).numpy())
            torch.save({"state": m.state_dict(), "d": 256, "drop": 0.2, "C": x.shape[-1]}, os.path.join(a.out, f"{var}_s{s}.pt"))
        res.update({var: round(float(np.mean(b)), 4), var + "_seeds": b, var + "_ens": round(macro_auroc(yd.numpy(), np.mean(ps, 0)), 4)})
        np.savez_compressed(os.path.join(a.out, f"dev_{var}.npz"), p=np.stack(ps).astype(np.float32), y=yd.numpy(), names=np.array([dv["names"][i] for i in di]))
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(a.out, "res.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
