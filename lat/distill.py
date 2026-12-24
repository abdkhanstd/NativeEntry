"""Privileged-resolution distillation: a head reads one coarse view at test time, but is trained with the
dense (full-resolution) view as privileged information that exists only for training scans.
Teacher: dense-view heads cross-fitted over K folds of the training set, so every training scan gets soft
targets and hidden tokens from a teacher that never saw its labels.
Student variants: base (labels only), kd (labels + soft targets), feat (labels + alignment of hidden tokens
to the teacher's), kdfeat (both), kd_in (soft targets from in-sample dense heads, for comparison), ls (label smoothing toward 0.5),
lsp (label smoothing toward each finding's training prevalence), shuf (teacher soft targets permuted across scans
within each finding, which keeps their distribution and removes their per-scan structure).
--train_n N uses the first N scans of a fixed permutation of the training split (nested subsets).
--tfrac q trains each teacher fold head on a random fraction q of the scans outside the fold (a weaker teacher).
--shared_init starts every teacher fold head from the same initial weights, --save_heads keeps the fold heads.
stage teacher : writes OUT/teacher.pt
stage student : writes OUT/s{seed}/{variant}.npz (test probabilities), {variant}.pt (head weights) and results.json"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from lat.common import macro_auroc
from lat.splits import read_names
from lat.train_views import ViewFusion
from lat.data import GL_POOL
from lat.views import FACTORS, READ_NAMES, reads_bundle, views_bundle


def load(a, split):
    lab = a.labels_valid if split == "test" else a.labels_train
    names = read_names(os.path.join(a.split_dir, f"{split}.txt"))
    if getattr(a, "source", "views") == "reads":
        rn = tuple(a.reads_names.split(",")) if getattr(a, "reads_names", "") else READ_NAMES
        cache = f"{split}_reads.pt" if rn == READ_NAMES else f"{split}_reads_{'_'.join(rn)}.pt"
        b = reads_bundle(a.reads_feat, a.feat, names, lab, os.path.join(a.cache, cache), reads=rn)
    else:
        grid, vf = grid_of(a), view_factors_of(a)
        tag = "" if grid == tuple(GL_POOL) and vf == FACTORS else f"_g{'x'.join(map(str, grid))}_f{''.join(map(str, vf))}"
        b = views_bundle(a.feat, names, lab, os.path.join(a.cache, f"{split}_views{tag}.pt"), factors=vf, grid=grid)
    if split == "train" and getattr(a, "train_n", 0):
        idx = torch.from_numpy(np.random.default_rng(2027).permutation(len(b["names"]))[:a.train_n])
        b = {"names": [b["names"][i] for i in idx.tolist()], "x": b["x"][idx], "y": b["y"][idx], "cost": b["cost"][idx],
             "factors": b["factors"]}
    return b


def grid_of(a):  # token grid of the head (default GL_POOL = 4x6x6, plus one max token)
    return tuple(int(v) for v in a.grid.split(",")) if getattr(a, "grid", "") else tuple(GL_POOL)


def view_factors_of(a):  # factors kept in the views bundle (all by default)
    return tuple(int(v) for v in a.view_factors.split(",")) if getattr(a, "view_factors", "") else FACTORS


def view(b, f):  # f: an int factor of the views bundle, or the name of an alternative read
    i = list(b["factors"]).index(f)
    return b["x"][:, i:i + 1]


def hid(model, x):  # x (B,1,T,C) -> hidden tokens (B,T,d)
    return model.enc(model.embed(x).flatten(0, 1))


@torch.no_grad()
def infer(model, x, bs=256, hidden=False):
    model.eval()
    lo, hs = [], []
    for i in range(0, len(x), bs):
        h = hid(model, x[i:i + bs].cuda())
        lo.append(model.read(h).float().cpu())
        if hidden:
            hs.append(h.half().cpu())
    return (torch.cat(lo), torch.cat(hs)) if hidden else torch.cat(lo)


def fit(a, seed, x, y, xd, yd, soft=None, thid=None):
    torch.manual_seed(seed)
    model = ViewFusion(1, C=x.shape[-1], d=a.d, drop=a.drop, fusion="late", grid=grid_of(a)).cuda()
    proj = torch.nn.Linear(a.d, a.d).cuda() if thid is not None else None
    params = list(model.parameters()) + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    N = len(x)
    steps = a.epochs * math.ceil(N / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    best, state, yd = -1, None, yd.numpy()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, a.bs):
            idx = perm[i:i + a.bs]
            h = hid(model, x[idx].cuda())
            logit = model.read(h).float()
            yb = y[idx].cuda()
            loss = F.binary_cross_entropy_with_logits(logit, yb)
            if soft is not None:
                kd = F.binary_cross_entropy_with_logits(logit / a.T, soft[idx].cuda())
                loss = (1 - a.alpha) * loss + a.alpha * kd
            if thid is not None:
                th = thid[idx].cuda().float()
                loss = loss + a.beta * F.mse_loss(F.layer_norm(proj(h.float()), (a.d,)), F.layer_norm(th, (a.d,)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        s = macro_auroc(yd, torch.sigmoid(infer(model, xd)).numpy())
        if s > best:
            best, state = s, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, best


def teacher(a):
    tr, dev, te = load(a, "train"), load(a, "dev"), load(a, "test")
    x, y, xd, xt = view(tr, a.tfactor), tr["y"], view(dev, a.tfactor), view(te, a.tfactor)
    N, L = y.shape
    logit = torch.zeros(N, L)
    hidden = torch.zeros(N, x.shape[2], a.d, dtype=torch.half)
    test_p = []
    folds_rng = np.random.default_rng(a.fold_seed)
    folds = torch.from_numpy(folds_rng.permutation(N) % a.K)
    for k in range(a.K):
        t0 = time.time()
        m = folds != k
        mt = m.clone()
        if a.tfrac < 1:  # weaker teacher: train on a random fraction of the scans outside the fold
            out_idx = torch.nonzero(m).flatten()
            keep = np.random.default_rng(7 + k + 1000 * a.fold_seed).permutation(len(out_idx))[:int(round(a.tfrac * len(out_idx)))]
            mt = torch.zeros_like(m)
            mt[out_idx[torch.from_numpy(keep)]] = True
        seed = 100 if a.shared_init else 100 + k + 1000 * a.fold_seed  # shared_init: every fold head starts from the same weights
        model, best = fit(a, seed, x[mt], y[mt], xd, dev["y"])
        if a.save_heads:
            torch.save({"state": model.state_dict(), "d": a.d, "drop": a.drop, "C": x.shape[-1], "factor": a.tfactor, "fold": k,
                        "fold_seed": a.fold_seed, "grid": list(grid_of(a))}, os.path.join(a.out, a.teacher[:-3] + f"_head{k}.pt"))
        lo, hs = infer(model, x[~m], hidden=True)
        logit[~m], hidden[~m] = lo, hs
        test_p.append(torch.sigmoid(infer(model, xt)).numpy())
        print(f"fold {k} dev {best:.4f} test {macro_auroc(te['y'].numpy(), test_p[-1]):.4f} {time.time() - t0:.0f}s",
              flush=True)
    tp = np.mean(test_p, 0)
    print("teacher oof train", macro_auroc(y.numpy(), torch.sigmoid(logit).numpy()),
          "fold-ensemble test", macro_auroc(te["y"].numpy(), tp), flush=True)
    torch.save({"logit": logit, "hidden": hidden, "folds": folds, "names": tr["names"], "test_p": tp},
               os.path.join(a.out, a.teacher))


def student(a):
    tr, dev, te = load(a, "train"), load(a, "dev"), load(a, "test")
    T = torch.load(os.path.join(a.out, a.teacher), weights_only=False)
    assert T["names"] == tr["names"]
    soft = torch.sigmoid(T["logit"] / a.T)
    out = os.path.join(a.out, a.tag or f"s{a.seed}")
    os.makedirs(out, exist_ok=True)
    res_path = os.path.join(out, "results.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for f in [int(v) if v.isdigit() else v for v in a.factors.split(",")]:
        x, xd, xt = view(tr, f), view(dev, f), view(te, f)
        for var in a.variants.split(","):
            key = f"{var}@{f}"
            if key in res:
                continue
            t0 = time.time()
            if var == "kd_in":  # soft targets from dense heads that were trained on these same scans
                ls = []
                for s in range(3):
                    ck = torch.load(os.path.join(a.indense, f"single1_s{s}", "model.pt"), map_location="cuda", weights_only=False)
                    m = ViewFusion(1, d=a.d, drop=a.drop, fusion="late", grid=grid_of(a)).cuda()
                    m.load_state_dict(ck["state"])
                    ls.append(infer(m, view(tr, 1)))
                sv = torch.sigmoid(torch.stack(ls).mean(0) / a.T)
            elif var == "ls":  # label smoothing with the teacher's mean absolute deviation from the labels
                eps = float((soft - tr["y"]).abs().mean()) * 2
                sv = tr["y"] * (1 - eps) + eps / 2
            elif var == "lsp":  # smoothing toward each finding's prevalence, same mean deviation as the teacher
                yy = tr["y"]
                prior = yy.mean(0, keepdim=True)
                eps = float((soft - yy).abs().mean()) / float((yy * (1 - prior) + (1 - yy) * prior).mean())
                sv = yy * (1 - eps) + eps * prior
            elif var == "shuf":  # teacher targets permuted across scans within each finding
                g = torch.Generator().manual_seed(4242 + a.seed)
                sv = torch.stack([soft[torch.randperm(len(soft), generator=g), j] for j in range(soft.shape[1])], 1)
            else:
                sv = soft if var in ("kd", "kdfeat") else None
            th = T["hidden"] if var in ("feat", "kdfeat") else None
            model, best = fit(a, a.seed, x, tr["y"], xd, dev["y"], soft=sv, thid=th)
            p = torch.sigmoid(infer(model, xt)).numpy()
            np.savez_compressed(os.path.join(out, f"{key}.npz"), p=p.astype(np.float16))
            torch.save({"state": {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                        "factor": f, "variant": var, "seed": a.seed, "d": a.d, "drop": a.drop, "C": x.shape[-1],
                        "grid": list(grid_of(a))},
                       os.path.join(out, f"{key}.pt"))
            res[key] = {"dev": best, "test": macro_auroc(te["y"].numpy(), p), "time": time.time() - t0}
            print(key, json.dumps(res[key]), flush=True)
            json.dump(res, open(res_path, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["teacher", "student"])
    for k in ["feat", "cache", "split_dir", "labels_train", "labels_valid", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--indense", default="", help="runs dir holding single1_s{0,1,2} (for kd_in)")
    ap.add_argument("--factors", default="3")
    ap.add_argument("--variants", default="base,kd,feat,kdfeat")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--tfactor", type=int, default=1, help="teacher view factor (1 = dense, privileged)")
    ap.add_argument("--fold_seed", type=int, default=0)
    ap.add_argument("--teacher", default="teacher.pt", help="teacher file name in --out")
    ap.add_argument("--tag", default="", help="student output folder name (default s{seed})")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--source", default="views", choices=["views", "reads"], help="student input (teacher: views)")
    ap.add_argument("--reads_feat", default="", help="feature dir of lat.extract_reads (only to build the cache)")
    ap.add_argument("--reads_names", default="", help="comma list of reads in --reads_feat (default ip3,ip5,crop2,crop3)")
    ap.add_argument("--train_n", type=int, default=0, help="use the first N scans of a fixed permutation of train")
    ap.add_argument("--tfrac", type=float, default=1.0, help="teacher fold heads train on this fraction of their scans")
    ap.add_argument("--shared_init", action="store_true", help="all teacher fold heads start from the same initial weights")
    ap.add_argument("--save_heads", action="store_true", help="save every teacher fold head next to the teacher file")
    ap.add_argument("--grid", default="", help="token grid of the head, e.g. 4,12,12 (default 4,6,6)")
    ap.add_argument("--view_factors", default="", help="factors kept in the views bundle, e.g. 2,1 (default all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    teacher(a) if a.stage == "teacher" else student(a)


if __name__ == "__main__":
    main()
