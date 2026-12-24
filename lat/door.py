"""Side door into a frozen 3D encoder. In 3D the first stages of an encoder hold very few weights and take most of the
compute. The volume is folded without loss (every cell of s x s x s voxels becomes one position with s^3 channels), a very
small network maps it to the input of a deep stage, and the deep stages of the frozen encoder run unchanged.
Training needs no labels: the small network matches the skipped stages at the door (--w_door) and, through the frozen
deep stages, the encoder's own full-resolution tokens (--w_tok)."""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lat.common import macro_auroc
from lat.encoders import ENCODERS
from lat.fold import Loader, load_head, read, tokens


class Split:
    """A frozen encoder cut in front of stage `door`: skipped(x) and deep(h); skipped then deep equals the encoder."""

    def __init__(self, name, net, door):
        """door: stage number, or "stage.k" = after k residual blocks of that stage."""
        self.name = name
        stage, k = (int(v) for v in (str(door) + ".0").split(".")[:2])
        if name == "ctfm":  # stage 3, 4, 5: stride 4, 8, 16
            L, n = net.layers, len(net.layers)
            a = [net.conv_init]
            for i in range(stage - 1):
                a += [L[i]["blocks"], L[i]["downsample"]]
            a += list(L[stage - 1]["blocks"])[:k]
            b = list(L[stage - 1]["blocks"])[k:]
            for i in range(stage - 1, n):
                b += list(L[i]["blocks"]) if i >= stage else []
                b += [L[i]["downsample"]] if i < n - 1 else []
            self.stride, self.C = (2 ** (stage - 1),) * 3, 32 * 2 ** (stage - 1)
        elif name == "mednet":  # stage 2, 3 = layer2, layer3: stride 4, 8 (layer3 and layer4 are dilated, stride 1)
            L = [net.layer1, net.layer2, net.layer3, net.layer4]

            class Stem(nn.Module):
                def forward(s, x):
                    return net.maxpool(net.relu(net.bn1(net.conv1(x))))
            a = [Stem(), *L[:stage - 1]]
            b = [m for q in L[stage - 1:] for m in q]
            self.stride, self.C = (4 * 2 ** (stage - 2),) * 3, 256 * 2 ** (stage - 2)
        elif name == "voco":  # stage 2, 3, 4: after layers1, layers2, layers3 (patch merging included): stride 4, 8, 16
            st = [(net.layers1c[0], net.layers1[0]), (net.layers2c[0], net.layers2[0]), (net.layers3c[0], net.layers3[0]), (net.layers4c[0], net.layers4[0])]

            class Embed(nn.Module):
                def forward(s, x):
                    return net.pos_drop(net.patch_embed(x))

            class Out(nn.Module):
                def forward(s, x):
                    return net.proj_out(x, True)
            a = [Embed(), *[m for q in st[:stage - 1] for m in q]]
            b = [*[m for q in st[stage - 1:] for m in q], Out()]
            self.stride, self.C = (2 ** stage,) * 3, 48 * 2 ** (stage - 1)
        elif name == "sybil01":  # stage 2, 3, 4 = layer2, layer3, layer4 (ResNet-18): before layer3 the stride is 2 x 4 x 4; 5: after layer4
            a, b = list(net)[:stage + 1], [m for q in list(net)[stage + 1:] for m in q]
            self.stride, self.C = (2 ** (stage - 2), 2 ** (stage - 1), 2 ** (stage - 1)), 64 * 2 ** (stage - 2)
        elif name in ("genesis", "suprem"):  # stage 2, 3, 4 = down_tr128, down_tr256, down_tr512: stride 2, 4, 8; 5: after down_tr512
            class Conv(nn.Module):
                def __init__(s, q):
                    super().__init__()
                    s.q = q

                def forward(s, x):
                    return torch.relu(s.q.bn1(s.q.conv1(x)))
            m = [[*[Conv(q) for q in getattr(net, n).ops], *([nn.MaxPool3d(2)] if n != "down_tr512" else [])] for n in ("down_tr64", "down_tr128", "down_tr256", "down_tr512")]
            a, b = [q for v in m[:stage - 1] for q in v], [q for v in m[stage - 1:] for q in v]
            self.stride, self.C = (2 ** (min(stage, 4) - 1),) * 3, 64 * 2 ** (stage - 2)
        else:  # merlin: stage 2, 3, 4 = layer2, layer3, layer4
            L = [net.layer1, net.layer2, net.layer3, net.layer4]

            class First(nn.Module):
                def forward(s, x):
                    return net.maxpool(net.relu(net.bn1(net.conv1(x.expand(-1, 3, -1, -1, -1)))))
            a = [First(), *L[:stage - 1], *list(L[stage - 1])[:k]]
            b = [*list(L[stage - 1])[k:], *[m for q in L[stage:] for m in q]]
            q = stage - 2 + (k > 0)  # the first block of a stage halves the grid and doubles the channels
            self.stride, self.C = (2 ** (q + 1), 4 * 2 ** q, 4 * 2 ** q), 256 * 2 ** q
        self.a, self.b = nn.Sequential(*a), nn.Sequential(*b)

    def inp(self, x):  # axes of the encoder
        if self.name == "voco":  # VoCo reads (R, A, S)
            return x.flip(3, 4).permute(0, 1, 4, 3, 2)
        if self.name in ("genesis", "suprem"):  # the U-Nets read (x, y, z)
            return (x.flip(3, 4) if self.name == "suprem" else x).permute(0, 1, 4, 3, 2)
        return x.flip(3, 4).transpose(3, 4) if self.name == "merlin" else x

    def skipped(self, x):
        return self.a(self.inp(x))

    def deep(self, h, ckpt=False):
        for m in self.b:
            h = checkpoint(m, h, use_reentrant=False) if ckpt else m(h)
        if self.name == "voco":
            return h.permute(0, 1, 4, 3, 2).flip(3, 4)
        if self.name in ("genesis", "suprem"):
            h = h.permute(0, 1, 4, 3, 2)
            return h.flip(3, 4) if self.name == "suprem" else h
        return h.transpose(3, 4).flip(3, 4) if self.name == "merlin" else h


def fold_voxels(x, s):  # (B,1,Z,Y,X) -> (B, sz*sy*sx, Z/sz, Y/sy, X/sx), no information lost
    x = F.pad(x, (0, -x.shape[4] % s[2], 0, -x.shape[3] % s[1], 0, -x.shape[2] % s[0]), mode="replicate")
    B, _, Z, Y, X = x.shape
    return x.view(B, Z // s[0], s[0], Y // s[1], s[1], X // s[2], s[2]).permute(0, 2, 4, 6, 1, 3, 5).flatten(1, 3)


class Block(nn.Module):
    def __init__(self, w, h):
        super().__init__()
        self.c1, self.c2 = nn.Conv3d(w, h, 3, padding=1), nn.Conv3d(h, w, 1)
        self.g = nn.Parameter(torch.full((1, w, 1, 1, 1), 0.1))

    def forward(self, x):
        y = x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-4)
        return x + self.g * self.c2(F.gelu(self.c1(y)))


class Door(nn.Module):
    """Folded voxels -> input of a deep stage. cfg: one (width, hidden, blocks) per grid, each grid 2x coarser."""

    def __init__(self, stride, C, cfg, pooled=False):
        super().__init__()
        k = 2 ** (len(cfg) - 1)
        self.s = tuple(v // k for v in stride)  # fold of the first grid
        self.pooled = pooled  # control: the cell mean instead of the voxels of the cell
        L, c = [nn.Conv3d(1 if pooled else math.prod(self.s), cfg[0][0], 1)], cfg[0][0]
        for i, (w, h, n) in enumerate(cfg):
            if i:
                L.append(nn.Conv3d(c, w, 2, stride=2))
            L += [Block(w, h) for _ in range(n)]
            c = w
        self.net, self.out = nn.Sequential(*L), nn.Conv3d(c, C, 1)
        self.register_buffer("mu", torch.zeros(1, C, 1, 1, 1))  # channel statistics of the door (filled before training)
        self.register_buffer("sd", torch.ones(1, C, 1, 1, 1))

    def forward(self, x, size=None):  # x in encoder axes; returns standardised door features
        x = (x - 0.25) * 4
        h = fold_voxels(x, self.s)
        if self.pooled:
            h = h.mean(1, keepdim=True)
        for m in self.net:
            if isinstance(m, nn.Conv3d) and m.stride[0] == 2:  # same rounding as the encoder
                h = F.pad(h, (0, h.shape[4] % 2, 0, h.shape[3] % 2, 0, h.shape[2] % 2), mode="replicate")
            h = m(h)
        return self.out(h)

    def raw(self, z):
        return z * self.sd + self.mu


CFG = {"ctfm3": "128:64:3", "ctfm4": "96:48:2,256:64:4", "ctfm5": "64:32:2,192:64:3,512:192:4",
       "merlin2": "128:64:3", "merlin3": "96:48:2,256:64:4", "merlin4": "64:32:2,192:64:3,512:192:4"}


def parse(c):
    return [tuple(int(v) for v in p.split(":")) for p in c.split(",")]


def load_door(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    d = Door(ck["stride"], ck["C"], parse(ck["cfg"]), ck["args"]["pooled"]).cuda().eval()
    d.load_state_dict(ck["state"])
    return d, ck


def gflops(fn, *x):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn(*x)
    return fc.get_total_flops() / 1e9


def main():
    ap = argparse.ArgumentParser()
    for k in ["vol", "model_dir", "init_full", "stats", "train_views", "dev_views", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--door", default="4")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--pre", type=int, default=1, help="average-pool the volume by this factor first (a coarser read through the door)")
    ap.add_argument("--pooled", action="store_true", help="control: the door sees the cell means only")
    ap.add_argument("--blur", type=int, default=1, help="target: the encoder's read of the volume pooled by this factor and enlarged back")
    ap.add_argument("--target_dir", default="", help="tokens of the target read, one NAME.npy per scan (default: cached views)")
    ap.add_argument("--w_door", type=float, default=1.0)
    ap.add_argument("--w_tok", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dev_n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    load, norm = ENCODERS[a.encoder]
    fwd, net, C = load(a.model_dir)
    sp = Split(a.encoder, net, a.door)
    cfg = a.cfg or CFG[f"{a.encoder}{a.door}"]
    door = Door(sp.stride, sp.C, parse(cfg), a.pooled).cuda()
    tr, dv = (torch.load(p, weights_only=False, mmap=True) for p in (a.train_views, a.dev_views))
    Fa = list(tr["factors"])
    perm = np.random.default_rng(2027).permutation(len(tr["names"]))[:a.n]
    ti = [int(i) for i in perm if os.path.exists(os.path.join(a.vol, tr["names"][i] + ".npy"))]
    di = [i for i, n in enumerate(dv["names"]) if os.path.exists(os.path.join(a.vol, n + ".npy"))]
    di = di[:a.dev_n] if a.dev_n else di
    names, dn, dy = [tr["names"][i] for i in ti], [dv["names"][i] for i in di], dv["y"][di].numpy()
    ck = torch.load(a.stats, map_location="cpu", weights_only=False)  # token statistics of the target read
    mu, sd = ck["mu"].cuda(), ck["sd"].cuda()
    if a.target_dir:
        rt, rd = (torch.from_numpy(np.stack([np.load(os.path.join(a.target_dir, n + ".npy")) for n in ns])) for ns in (names, dn))
        mu, sd = rt.float().mean(0).cuda(), rt.float().std(0).clamp_min(1e-4).cuda()
    else:
        rt, rd = tr["x"][ti][:, Fa.index(a.pre)], dv["x"][di][:, Fa.index(a.pre)]
    y, yd = ((z.cuda().float() - mu) / sd for z in (rt, rd))
    dvar = ((yd - yd.mean(0)) ** 2).mean((0, 1))
    head = load_head(a.init_full, C)
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)

    def pre(v):
        return F.avg_pool3d(v, a.pre, ceil_mode=True) if a.pre > 1 else v

    def blur(v):  # what the skipped stages of the target read see
        if a.blur == 1:
            return v
        s = v.shape[2:]
        return F.interpolate(F.avg_pool3d(v, a.blur, ceil_mode=True), scale_factor=a.blur, mode="trilinear")[:, :, :s[0], :s[1], :s[2]]

    def crop(shape, size=(96, 192, 192), g=32):  # a block of whole encoder cells
        o = []
        for n, s in zip(shape, size):
            s = min(s, n)
            o.append((int(torch.randint(0, (n - s) // g + 1, (1,))) * g, s))
        return o
    with torch.no_grad(), amp():  # channel statistics at the door
        m1, m2, k = 0, 0, 0
        for v in Loader(a.vol, names[:24], norm):
            h = sp.skipped(blur(pre(v)).half()).float()
            m1, m2, k = m1 + h.mean((0, 2, 3, 4)).double(), m2 + (h ** 2).mean((0, 2, 3, 4)).double(), k + 1
        door.mu[:] = (m1 / k).view(1, -1, 1, 1, 1).float()
        door.sd[:] = (m2 / k - (m1 / k) ** 2).clamp_min(1e-8).sqrt().view(1, -1, 1, 1, 1).float()
        z = torch.randn(1, 1, 112 // a.pre, 352 // a.pre, 352 // a.pre, device="cuda")
        full = gflops(fwd, torch.randn(1, 1, 112, 352, 352, device="cuda"))
        hz = door(sp.inp(z))
        assert hz.shape == sp.skipped(z).shape, (hz.shape, sp.skipped(z).shape)
        cost = {"full": full, "door": gflops(door, sp.inp(z)), "deep": gflops(sp.deep, hz)}
        cost["share"] = (cost["door"] + cost["deep"]) / full
        e = (sp.deep(sp.skipped(z)) - fwd(z)).abs().max().item()
    print(len(names), "train", len(dn), "dev", sum(p.numel() for p in door.parameters()), "weights", json.dumps(cost), "split error", e, flush=True)

    @torch.no_grad()
    def evaluate():
        door.eval()
        lo, un = [], []
        for j, v in enumerate(Loader(a.vol, dn, norm)):
            with amp():
                fm = sp.deep(door.raw(door(sp.inp(pre(v)))))
            t = tokens(fm.float())
            un.append(((((t - mu) / sd) - yd[j]) ** 2).mean(0) / dvar)
            lo.append(read(head, t[None]).cpu())
        return {"fullhead": macro_auroc(dy, torch.sigmoid(torch.cat(lo)).numpy()), "unexplained": torch.stack(un).mean().item()}

    ref = macro_auroc(dy, torch.sigmoid(torch.cat([read(head, rd[i:i + 100].cuda().float()).cpu() for i in range(0, len(di), 100)])).detach().numpy())
    print("unchanged head on the target read", round(ref, 4), flush=True)
    opt = torch.optim.AdamW(door.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps = a.epochs * math.ceil(len(names) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    rng, log, scale, m = np.random.default_rng(a.seed), [], 256.0, 32
    for ep in range(1, a.epochs + 1):
        t0, order, agg, bad = time.time(), rng.permutation(len(names)), [], 0
        door.train()
        for k, v in enumerate(Loader(a.vol, [names[i] for i in order], norm)):
            x = sp.inp(pre(v))
            xt = sp.inp(blur(pre(v))) if a.blur > 1 else x
            with amp():
                z = door(x)
                loss, ld, lt = 0, torch.zeros(()), torch.zeros(())
                if a.w_door:
                    c = crop(x.shape[2:], (min(96, 192 // a.pre), 192, 192))
                    with torch.no_grad():
                        sl = tuple(slice(o, o + s) for o, s in c)
                        h = sp.a(xt[(slice(None), slice(None)) + sl])
                    st, q = sp.stride, [(0 if o == 0 else m // s0, (n if o + n >= N else n - m)) for (o, n), s0, N in zip(c, sp.stride, x.shape[2:])]
                    ii = [(b, e if e == n else e) for (b, e), (o, n) in zip(q, c)]
                    tg = tuple(slice(b, math.ceil(e / s0)) for (b, e), s0 in zip(ii, st))  # inside the block, away from cut borders
                    pr = tuple(slice(o // s0 + b, o // s0 + math.ceil(e / s0)) for (b, e), (o, n), s0 in zip(ii, c, st))
                    h = ((h.float() - door.mu) / door.sd)[(slice(None), slice(None)) + tg]
                    ld = F.mse_loss(z.float()[(slice(None), slice(None)) + pr], h)
                    loss = loss + a.w_door * ld
                if a.w_tok:
                    fm = sp.deep(door.raw(z), ckpt=True)
                    with torch.autocast("cuda", enabled=False):
                        lt = F.mse_loss((tokens(fm.float()) - mu) / sd, y[order[k]])
                    loss = loss + a.w_tok * lt
            (loss * scale / a.bs).backward()
            agg.append((float(ld), float(lt)))
            if (k + 1) % a.bs == 0 or k + 1 == len(order):
                for p in door.parameters():
                    p.grad /= scale
                if torch.isfinite(torch.nn.utils.clip_grad_norm_(door.parameters(), 1.0)):
                    opt.step()
                else:
                    bad += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
            if (k + 1) % 400 == 0:
                print(f"  {ep} {k + 1} door {np.mean([g[0] for g in agg[-400:]]):.4f} tok {np.mean([g[1] for g in agg[-400:]]):.4f} {time.time() - t0:.0f}s", flush=True)
        r = {"epoch": ep, "door": float(np.mean([g[0] for g in agg])), "tok": float(np.mean([g[1] for g in agg])), "bad": bad, **evaluate(), "time": round(time.time() - t0)}
        log.append(r)
        print(json.dumps(r), flush=True)
        torch.save({"state": door.state_dict(), "stride": sp.stride, "C": sp.C, "cfg": cfg, "args": vars(a), "cost": cost, "log": log}, os.path.join(a.out, "last.pt"))
        json.dump({"args": vars(a), "cost": cost, "ref": ref, "log": log}, open(os.path.join(a.out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
