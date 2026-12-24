"""Final runs for one read: heads on all training scans (paper's recipe, model selection on the development scans), then
their probabilities on every split. Nothing but the development AUROC is computed or printed here; lat.final_score scores
the saved predictions once the plan is frozen.
--read : folder(s) of NAME.npy separated by ":" (first folder that has the scan wins), or a factor of the cached views.
--apply : also use the trained heads unchanged on these other reads, NAME=folder[:folder],...
--heads : do not train, take the heads of this folder (for --apply with heads trained earlier)."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

from lat.common import macro_auroc
from lat.distill import fit, infer
from lat.fold import load_head

SPLITS = ["dev", "cal", "confirm", "test"]


def main():
    ap = argparse.ArgumentParser()
    for k in ["views", "teacher", "out"]:
        ap.add_argument(f"--{k}", required=True, help="views: path with {} for the split")
    ap.add_argument("--read", default="")
    ap.add_argument("--apply", default="")
    ap.add_argument("--heads", default="")
    ap.add_argument("--variants", default="plain,glance")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--splits", default=",".join(SPLITS), help="splits to predict (development always first)")
    ap.add_argument("--proj", default="", help="projection file of lat.psp: tokens -> mu + (t - mu) P P^T")
    ap.add_argument("--train_every", type=int, default=1, help="train on every k-th training scan (plain recipe only)")
    ap.add_argument("--train_list", default="", help="train on the scans of this file only (plain recipe only)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    SP = a.splits.split(",")
    B = {s: torch.load(a.views.format(s), weights_only=False, mmap=True) for s in ["train"] + SP}
    ex = ThreadPoolExecutor(8)
    keep = {l.split()[0] for l in open(a.train_list)} if a.train_list else None
    pick = [i for i, n in enumerate(B["train"]["names"]) if keep is None or n in keep][::a.train_every]

    PJ = torch.load(a.proj) if a.proj else None

    def toks(read, s):
        t = toks0(read, s)
        if PJ is None:
            return t
        m, P = PJ["mu"], PJ["P"]
        return (m + ((t.float() - m) @ P) @ P.T).to(t.dtype)

    def toks0(read, s):
        b = B[s]
        if not os.path.isdir(read.split(":")[0]):
            return b["x"][pick if s == "train" else slice(None), list(b["factors"]).index(int(read))].clone()

        def one(n):
            for d in read.split(":"):
                p = os.path.join(d, n + ".npy")
                if os.path.exists(p):
                    return np.load(p)
            return None
        names = [b["names"][i] for i in pick] if s == "train" else b["names"]
        t = list(ex.map(one, names))
        miss = [n for n, v in zip(names, t) if v is None]
        if miss:
            raise SystemExit(f"{len(miss)} scans of {s} missing in {read}: {miss[:5]}")
        return torch.from_numpy(np.stack(t))
    seeds, variants = [int(s) for s in a.seeds.split(",")], a.variants.split(",")
    h = SimpleNamespace(d=256, drop=0.2, lr=3e-4, wd=0.05, epochs=40, bs=64, alpha=0.5, T=1.0, beta=1.0, grid="")
    src = a.heads or a.out
    if not a.heads:
        T = torch.load(a.teacher, weights_only=False)
        assert T["names"] == B["train"]["names"] and (len(pick) == len(T["names"]) or variants == ["plain"])
        x, y, xd, yd = toks(a.read, "train"), B["train"]["y"][pick], toks(a.read, "dev"), B["dev"]["y"]
        x, y, xd = x.cuda(), y.cuda(), xd.cuda()  # same batches, no copies during training
        soft, thid = torch.sigmoid(T["logit"]).cuda(), T["hidden"].cuda()
        res = {"read": a.read, "n": len(x)}
        t0 = time.time()
        for v in variants:
            b = []
            for s in seeds:
                kw = dict(soft=soft, thid=thid) if v == "glance" else {}
                m, best = fit(h, s, x[:, None], y, xd[:, None], yd, **kw)
                b.append(round(best, 4))
                print(v, s, b[-1], round(time.time() - t0), "s", flush=True)
                torch.save({"state": m.state_dict(), "d": 256, "drop": 0.2, "C": x.shape[-1]}, os.path.join(a.out, f"{v}_s{s}.pt"))
            res[v] = [round(float(np.mean(b)), 4), b]
            print(json.dumps(res), flush=True)
        json.dump(res, open(os.path.join(a.out, "res.json"), "w"), indent=1)
        del x, y, xd, soft, thid, T
        torch.cuda.empty_cache()
    jobs = ([("own", a.read)] if not a.heads else []) + [tuple(r.split("=")) for r in a.apply.split(",") if r]
    for name, read in jobs:
        for s in SP:
            t, out = toks(read, s)[:, None], {}
            for v in variants:
                out[v] = np.stack([torch.sigmoid(infer(load_head(os.path.join(src, f"{v}_s{k}.pt"), t.shape[-1]), t)).numpy() for k in seeds]).astype(np.float32)
            np.savez_compressed(os.path.join(a.out, f"{name}_{s}.npz"), names=np.array(B[s]["names"]), y=B[s]["y"].numpy(), **out)
            if s == "dev":
                print(name, {v: round(float(np.mean([macro_auroc(B[s]["y"].numpy(), p) for p in out[v]])), 4) for v in variants}, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
