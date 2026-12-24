"""Any-subset fusion of whole-volume views at several scales of one frozen encoder.

One head serves every subset of views: it is trained on random view subsets, so a single model gives
an answer after each acquired view (anytime inference) without retraining per budget.
fusion=late  : a shared per-view reader gives label logits per view; the answer is their masked mean
fusion=early : the tokens of all acquired views are read jointly by one transformer
Writes per-case probabilities for every view subset on dev, cal and test (npz) and a training log."""
import argparse
import itertools
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lat.common import macro_auroc
from lat.data import GL_POOL, map_centres
from lat.model import Fourier3D, dec_layer, enc_layer
from lat.splits import read_names
from lat.phases import phases_bundle
from lat.views import FACTORS, views_bundle


class ViewFusion(nn.Module):
    def __init__(self, V, C=512, d=256, heads=4, L_enc=2, L_dec=2, n_labels=18, drop=0.1, fusion="late", grid=GL_POOL):
        super().__init__()
        self.V, self.fusion = V, fusion
        gpos = np.concatenate([map_centres(tuple(grid)), np.full((1, 3), .5, np.float32)])
        self.register_buffer("gpos", torch.from_numpy(gpos), persistent=False)
        tt = torch.zeros(len(gpos), dtype=torch.long)
        tt[-1] = 1
        self.register_buffer("tt", tt, persistent=False)
        self.inp = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, d))
        self.pos = Fourier3D(d)
        self.scale = nn.Embedding(V, d)
        self.ttype = nn.Embedding(2, d)
        self.enc = nn.TransformerEncoder(enc_layer(d, heads, drop), L_enc)
        self.dec = nn.TransformerDecoder(dec_layer(d, heads, drop), L_dec)
        self.q = nn.Parameter(torch.randn(n_labels, d) * .02)
        self.norm = nn.LayerNorm(d)
        self.w = nn.Parameter(torch.randn(n_labels, d) * .02)
        self.b = nn.Parameter(torch.zeros(n_labels))

    def embed(self, x):  # (B,V,T,C) -> (B,V,T,d)
        v = torch.arange(self.V, device=x.device)
        return (self.inp(x.float()) + self.pos(self.gpos) + self.ttype(self.tt)
                + self.scale(v)[None, :, None])

    def read(self, mem, pad=None):
        q = self.q[None].expand(mem.shape[0], -1, -1)
        h = self.dec(q, mem, memory_key_padding_mask=pad)
        return (self.norm(h) * self.w).sum(-1) + self.b

    def forward(self, x, m, per_view=False):
        """x (B,V,T,C), m (B,V) bool (True = view acquired). Returns fused logits (B,L)."""
        B, V, T, _ = x.shape
        e = self.embed(x)
        if self.fusion == "late":
            h = self.enc(e.flatten(0, 1))
            lv = self.read(h).view(B, V, -1)  # per-view logits
            w = m.float()[..., None]
            fused = (lv * w).sum(1) / w.sum(1).clamp_min(1)
            return (fused, lv) if per_view else fused
        pad = (~m).repeat_interleave(T, 1)
        h = self.enc(e.flatten(1, 2), src_key_padding_mask=pad)
        return self.read(h, pad)


def all_subsets(V):
    return [s for r in range(1, V + 1) for s in itertools.combinations(range(V), r)]


@torch.no_grad()
def subset_probs(model, b, subsets, bs=128):
    """Probabilities (S,N,L) for every subset of views."""
    model.eval()
    N, V = b["x"].shape[:2]
    out = np.zeros((len(subsets), N, b["y"].shape[1]), np.float32)
    for i in range(0, N, bs):
        x = b["x"][i:i + bs].cuda()
        if model.fusion == "late":
            _, lv = model(x, torch.ones(len(x), V, dtype=torch.bool, device="cuda"), per_view=True)
            for k, s in enumerate(subsets):
                out[k, i:i + bs] = torch.sigmoid(lv[:, list(s)].mean(1)).float().cpu().numpy()
        else:
            for k, s in enumerate(subsets):
                m = torch.zeros(len(x), V, dtype=torch.bool, device="cuda")
                m[:, list(s)] = True
                out[k, i:i + bs] = torch.sigmoid(model(x, m)).float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--labels_train", required=True)
    ap.add_argument("--labels_valid", required=True)
    ap.add_argument("--source", default="views", help="views (several scales) or phases3 (shifted grids at 3x)")
    ap.add_argument("--fusion", default="late", choices=["late", "early"])
    ap.add_argument("--views", default="", help="subset of factors to use, e.g. 4,2 (default: all)")
    ap.add_argument("--p_keep", type=float, default=0.5)
    ap.add_argument("--aux", type=float, default=1.0, help="late fusion: weight of the per-view losses")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    data = {}
    for s in ["train", "dev", "cal", "test"]:
        lab = a.labels_valid if s == "test" else a.labels_train
        names = read_names(os.path.join(a.split_dir, f"{s}.txt"))
        if a.source == "views":
            data[s] = views_bundle(a.feat, names, lab, os.path.join(a.cache, f"{s}_views.pt"))
        else:
            data[s] = phases_bundle(a.feat, names, lab, os.path.join(a.cache, f"{s}_{a.source}.pt"),
                                    f=int(a.source[len("phases"):]))
    allf = [str(f) for f in data["train"]["factors"]]
    keep = list(range(len(allf))) if not a.views else [allf.index(f) for f in a.views.split(",")]
    for s in data:
        data[s]["x"] = data[s]["x"][:, keep]
        data[s]["cost"] = data[s]["cost"][:, keep]
    factors = [allf[i] for i in keep]
    tr, dev = data["train"], data["dev"]
    N, V = tr["x"].shape[:2]
    if a.train_frac < 1:
        idx = np.sort(np.random.default_rng(a.seed).choice(N, int(round(N * a.train_frac)), replace=False))
        tr = {"x": tr["x"][idx], "y": tr["y"][idx]}
        N = len(idx)
    model = ViewFusion(V, d=a.d, drop=a.drop, fusion=a.fusion).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * math.ceil(N / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    gen = torch.Generator(device="cuda").manual_seed(a.seed)
    subsets = all_subsets(V)
    yd = dev["y"].numpy()
    best, best_ep, log, t0 = -1, -1, [], time.time()
    for ep in range(a.epochs):
        model.train()
        perm, tot = torch.randperm(N), 0
        for i in range(0, N, a.bs):
            idx = perm[i:i + a.bs]
            x, y = tr["x"][idx].cuda(), tr["y"][idx].cuda()
            m = torch.rand(len(idx), V, generator=gen, device="cuda") < a.p_keep
            m[torch.arange(len(idx)), torch.randint(0, V, (len(idx),), generator=gen, device="cuda")] = True
            if a.fusion == "late":
                fused, lv = model(x, m, per_view=True)
                loss = F.binary_cross_entropy_with_logits(fused.float(), y)
                if a.aux > 0:
                    pv = F.binary_cross_entropy_with_logits(lv.float(), y[:, None].expand_as(lv), reduction="none")
                    loss = loss + a.aux * (pv.mean(-1) * m).sum() / m.sum()
            else:
                loss = F.binary_cross_entropy_with_logits(model(x, m).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        pd_ = subset_probs(model, dev, subsets)
        detail = {",".join(str(factors[v]) for v in s): macro_auroc(yd, pd_[k]) for k, s in enumerate(subsets)}
        score = float(np.mean(list(detail.values())))
        log.append({"epoch": ep, "train_loss": tot / N, "dev_mean": score,
                    "dev_single": {str(f): detail[str(f)] for f in factors},
                    "dev_all": detail[",".join(str(f) for f in factors)], "time": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best, best_ep = score, ep
            torch.save({"state": model.state_dict(), "args": vars(a), "factors": factors},
                       os.path.join(a.out, "model.pt"))
    json.dump({"best_dev": best, "best_epoch": best_ep, "log": log}, open(os.path.join(a.out, "log.json"), "w"))
    ck = torch.load(os.path.join(a.out, "model.pt"), map_location="cuda", weights_only=False)
    model.load_state_dict(ck["state"])
    store = {"subsets": np.array([",".join(str(factors[v]) for v in s) for s in subsets]),
             "factors": np.array(factors)}
    for s in ["dev", "cal", "test"]:
        store[f"{s}_p"] = subset_probs(model, data[s], subsets).astype(np.float16)
        store[f"{s}_y"] = data[s]["y"].numpy().astype(np.int8)
        store[f"{s}_cost"] = data[s]["cost"].numpy()
        store[f"{s}_names"] = np.array(data[s]["names"])
    np.savez_compressed(os.path.join(a.out, "preds.npz"), **store)
    k = len(subsets) - 1
    print("best", best, "epoch", best_ep, "test all views", macro_auroc(store["test_y"], store["test_p"][k].astype(np.float32)))


if __name__ == "__main__":
    main()
