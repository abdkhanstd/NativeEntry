"""Detail folding: a very small front-end writes sub-cell detail into the intensities of a coarse volume, so that a
frozen encoder can read it. The front-end starts as exact average pooling and is trained through the encoder.

Arms (--arm): coarse (the front-end sees the cell mean only), fold (the front-end sees every voxel of the cell).
Modes (--mode): self (task-free: front-end and translator --trans lower the share of the frozen encoder's own
full-resolution representation that cannot be predicted from its coarse read),
task (labels and cross-fitted teacher, plus the match with weight --gamma; the head --init is trained along).
The saved heads --init (trained on the average-pooled read) and --init_full (trained on the full-resolution read)
only monitor the training in mode self.
"""
import argparse
import json
import math
import os
import threading
import queue
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lat.common import macro_auroc
from lat.data import GL_POOL
from lat.encoders import ENCODERS
from lat.fold_translate import Translator
from lat.train_views import ViewFusion

MAP_POOL = (4, 12, 12)


class Fold(nn.Module):
    """x (1,1,Z,Y,X) in [0,1] -> coarse volume: cell mean + bounded residual computed from the voxels of the cell."""

    def __init__(self, f, w=32, bound=0.15, detail=True, gain=10.0, ctx=1):
        super().__init__()
        self.f, self.bound, self.detail, self.gain = f, bound, detail, gain
        self.enc = nn.Conv3d(f ** 3 + 1, w, 1)
        self.mix = nn.ModuleList([nn.Sequential(nn.GELU(), nn.Conv3d(w, w, 3, padding=1, groups=w), nn.Conv3d(w, w, 1))
                                  for _ in range(ctx)])
        self.out = nn.Conv3d(w, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        f = self.f
        m = F.avg_pool3d(x, f, ceil_mode=True)
        Z, Y, X = x.shape[-3:]
        p = F.pad(x, (0, -X % f, 0, -Y % f, 0, -Z % f), mode="replicate")
        B, _, Z, Y, X = p.shape
        d = p.view(B, Z // f, f, Y // f, f, X // f, f).permute(0, 2, 4, 6, 1, 3, 5).flatten(1, 3)
        d = (d - m) * self.gain  # detail of the cell around its mean
        if not self.detail:
            d = torch.zeros_like(d)
        h = self.enc(torch.cat([d, 2 * m - 0.6], 1))
        for b in self.mix:
            h = h + b(h)
        return m + self.bound * torch.tanh(self.out(F.gelu(h)))


def tokens(fm):  # (1,C,z,y,x) -> (T,C), same pooling as the cached reads
    g = F.adaptive_avg_pool3d(F.adaptive_avg_pool3d(fm, MAP_POOL), GL_POOL)[0].flatten(1).T
    return torch.cat([g, fm.amax(dim=(2, 3, 4))])


def load_front(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["args"]
    fr = Fold(c["f"], c["w"], c["bound"], detail=c["arm"] == "fold", ctx=c["ctx"]).cuda().eval()
    fr.load_state_dict(ck["front"])
    return fr


class Loader:
    """Reads volumes from shared memory ahead of time and moves them to the GPU."""

    def __init__(self, vol, names, norm, ahead=12, threads=4):
        self.q, self.norm, self.names = [queue.Queue(ahead // threads) for _ in range(threads)], norm, names
        for t in range(threads):
            threading.Thread(target=self._run, args=(vol, names[t::threads], self.q[t]), daemon=True).start()

    @staticmethod
    def _run(vol, names, q):
        for n in names:
            q.put(torch.from_numpy(np.load(os.path.join(vol, n + ".npy"))).pin_memory())

    def __iter__(self):
        for i in range(len(self.names)):
            yield self.norm(self.q[i % len(self.q)].get().cuda(non_blocking=True).float())[None, None]


def load_head(path, C):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    h = ViewFusion(1, C=C, d=ck["d"], drop=ck["drop"], fusion="late").cuda().eval()
    h.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    return h


def read(head, t):  # (B,T,C) -> logits
    return head.read(head.enc(head.embed(t[:, None]).flatten(0, 1))).float()


def main():
    ap = argparse.ArgumentParser()
    for k in ["vol", "model_dir", "init", "teacher", "train_views", "dev_views", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--init_full", required=True)
    ap.add_argument("--trans", required=True, help="translator trained on the average-pooled read (lat.fold_translate)")
    ap.add_argument("--lr_trans", type=float, default=2e-4)
    ap.add_argument("--mode", default="self", choices=["self", "task"])
    ap.add_argument("--arm", default="fold", choices=["coarse", "fold"])
    ap.add_argument("--f", type=int, default=4)
    ap.add_argument("--w", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=1)
    ap.add_argument("--bound", type=float, default=0.15)
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr_head", type=float, default=3e-5)
    ap.add_argument("--lr_front", type=float, default=2e-3)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=1.0, help="weight of the match to the full-resolution tokens")
    ap.add_argument("--cap", type=int, default=0, help="train on the first CAP of the available scans only (diagnosis)")
    ap.add_argument("--dev_n", type=int, default=0, help="monitor on the first DEV_N development scans")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    load, norm = ENCODERS[a.encoder]
    fwd, _, C = load(a.model_dir)
    head, head1 = load_head(a.init, C), load_head(a.init_full, C)
    front = Fold(a.f, a.w, a.bound, detail=a.arm == "fold", ctx=a.ctx).cuda()
    tr = torch.load(a.train_views, weights_only=False, mmap=True)
    dv = torch.load(a.dev_views, weights_only=False, mmap=True)
    T = torch.load(a.teacher, weights_only=False)
    assert T["names"] == tr["names"]
    perm = np.random.default_rng(2027).permutation(len(tr["names"]))[:a.n]
    perm = np.array([i for i in perm if os.path.exists(os.path.join(a.vol, tr["names"][i] + ".npy"))])
    perm = perm[:a.cap] if a.cap else perm
    i1 = list(tr["factors"]).index(1)
    full = tr["x"][torch.from_numpy(perm)][:, i1].float()  # cached full-resolution tokens of the frozen encoder
    tk_ = torch.load(a.trans, map_location="cpu", weights_only=False)
    assert tk_["f"] == a.f
    mu, sd = tk_["mu"], tk_["sd"]
    trans = Translator(C, full.shape[1], layers=tk_["layers"]).cuda()
    trans.load_state_dict(tk_["state"])
    full = ((full - mu) / sd).half()
    y, soft = tr["y"][torch.from_numpy(perm)], torch.sigmoid(T["logit"])[torch.from_numpy(perm)]
    names = [tr["names"][i] for i in perm]
    di = [i for i, n in enumerate(dv["names"]) if os.path.exists(os.path.join(a.vol, n + ".npy"))]
    di = di[:a.dev_n] if a.dev_n else di
    dn, dy = [dv["names"][i] for i in di], dv["y"][di].numpy()
    dfull = (dv["x"][di][:, list(dv["factors"]).index(1)].float() - mu) / sd
    dvar = ((dfull - dfull.mean(0)) ** 2).mean((0, 1)).cuda()  # per channel
    mu, sd = mu.cuda(), sd.cuda()
    print(len(names), "train", len(dn), "dev", sum(p.numel() for p in front.parameters()), "front-end parameters", flush=True)

    def encode(v):
        with torch.autocast("cuda", dtype=torch.float16):
            fm = fwd(front(v))
        return tokens(fm.float())

    @torch.no_grad()
    def evaluate():
        head.eval()
        trans.eval()
        lo, l1, mt, rs = [], [], [], []
        for j, v in enumerate(Loader(a.vol, dn, norm)):
            if j < 40:
                rs.append((front(v) - F.avg_pool3d(v, a.f, ceil_mode=True)).abs().mean().item() * 3072)
            t = encode(v)
            s = trans(t[None])
            mt.append(((s[0] - dfull[j].cuda()) ** 2).mean(0) / dvar)
            lo.append(read(head, t[None]).cpu())
            l1.append(read(head1, s * sd + mu).cpu())
        p, p1 = torch.sigmoid(torch.cat(lo)).numpy(), torch.sigmoid(torch.cat(l1)).numpy()
        return {"dev": macro_auroc(dy, p), "dev_fullhead": macro_auroc(dy, p1), "unexplained": torch.stack(mt).mean().item(), "residual_hu": float(np.mean(rs))}

    groups = [{"params": front.parameters(), "lr": a.lr_front, "weight_decay": 0.0},
              {"params": trans.parameters(), "lr": a.lr_trans, "weight_decay": 0.05}]
    if a.mode == "task":
        groups.append({"params": head.parameters(), "lr": a.lr_head, "weight_decay": 0.05})
    opt = torch.optim.AdamW(groups)
    steps = a.epochs * math.ceil(len(names) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    log = [{"epoch": 0, **evaluate()}]
    print(json.dumps(log[-1]), flush=True)
    rng = np.random.default_rng(a.seed)
    scale = 1024.0  # fixed loss scale for the half-precision backward pass through the encoder
    for ep in range(1, a.epochs + 1):
        t0, order = time.time(), rng.permutation(len(names))
        trans.train(a.lr_trans > 0)
        if a.mode == "task":
            head.train()
        it, agg, skipped, n = iter(Loader(a.vol, [names[i] for i in order], norm)), np.zeros(3), 0, 0
        for s in range(0, len(order), a.bs):
            idx = torch.from_numpy(order[s:s + a.bs])
            opt.zero_grad(set_to_none=True)
            if a.mode == "self":  # scans are independent: backward one at a time
                l1 = l2 = torch.zeros(())
                l3 = 0.0
                for j in idx:
                    li = F.mse_loss(trans(encode(next(it))[None])[0], full[j].cuda().float()) / len(idx)
                    (li * scale).backward()
                    l3 += li.item()
            else:
                tk = torch.stack([encode(next(it)) for _ in idx])
                leaf = tk.detach().requires_grad_()
                z = read(head, leaf)
                l1 = F.binary_cross_entropy_with_logits(z, y[idx].cuda())
                l2 = F.binary_cross_entropy_with_logits(z, soft[idx].cuda())
                l3 = F.mse_loss(trans(leaf), full[idx].cuda().float())
                ((1 - a.alpha) * l1 + a.alpha * l2 + a.gamma * l3).backward()
                l3 = l3.item()
                tk.backward(leaf.grad * scale)
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            for q in [*front.parameters(), *(trans.parameters() if a.mode == "self" else [])]:
                if q.grad is not None:
                    q.grad /= scale
            torch.nn.utils.clip_grad_norm_(trans.parameters(), 1.0)
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(front.parameters(), 1.0)):
                skipped += 1
                for q in front.parameters():
                    q.grad = None
            opt.step()
            sched.step()
            agg += [float(l1), float(l2), l3]
            n += 1
        log.append({"epoch": ep, **evaluate(), "bce": agg[0] / n, "kd": agg[1] / n, "tok": agg[2] / n,
                    "skipped": skipped, "time": round(time.time() - t0)})
        print(json.dumps(log[-1]), flush=True)
        json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "log.json"), "w"), indent=1)
        torch.save({"front": front.state_dict(), "head": head.state_dict(), "trans": trans.state_dict(), "args": vars(a), "log": log[-1]},
                   os.path.join(a.out, "last.pt"))


if __name__ == "__main__":
    main()
