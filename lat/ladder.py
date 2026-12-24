"""One entry network with several handover depths. The trunk of NativeEntry (lat.enter) predicts the features at its cut. Below
it, residual blocks (and a halving where the grid asks for it) predict the features at a later cut, and learned steps back to
finer grids predict those at an earlier cut and, at depth 0, a sharpened volume. The frozen encoder takes over at any of them,
early for fidelity, late for cost. Trained once without labels: every step draws one depth, all predictions on the way to it
are compared with the features of the sharp read, and the frozen stages behind the drawn depth give the two terms after the cut.

A read at depth Q is written RUN/last.pt@Q in lat.store_reads --entries."""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lat.door import Block, Split, fold_voxels, gflops, parse
from lat.encoders import ENCODERS
from lat.enter import UNETS, Entry, coarse_input, share, volume
from lat.fold import tokens
from lat.sharpen import Up


class Depths:
    """The frozen encoder cut at every depth. doors: from the first to the last stage, "0" is the volume itself."""

    def __init__(self, name, net, doors):
        self.name, self.doors = name, doors
        self.sp = {q: Split(name, net, q) for q in doors if q != "0"}
        s0 = Split(name, net, next(q for q in doors if q != "0"))
        s0.a, s0.b, s0.stride, s0.C = nn.Sequential(), nn.Sequential(*s0.a, *s0.b), (1, 1, 1), 1
        self.sp["0"] = s0
        self.n = {q: len(self.sp[q].a) for q in doors}
        self.mods = list(self.sp["0"].b)
        assert [self.n[q] for q in doors] == sorted(self.n[q] for q in doors)

    def targets(self, x):  # features at every depth and the last map, in one pass over the sharp volume
        h, out, i = self.sp["0"].inp(x), {}, 0
        for q in self.doors:
            for m in self.sp[q].a[i:]:
                h = m(h)
            out[q], i = h, self.n[q]
        return out, self.sp[self.doors[-1]].deep(h)


class Ladder(Entry):
    """forward(c, q): coarse volume in encoder axes -> {depth: standardised features} for q and every depth on the way to it."""

    def __init__(self, D, base, cfg, fold, k, later="", steps=""):
        super().__init__(D.sp[base].C, cfg, fold=fold)
        self.base, self.k, self.doors = base, int(k), D.doors
        self.cell = [f * 2 ** (len(cfg) - 1) for f in fold]
        i = D.doors.index(base)
        self.after, self.before = D.doors[i + 1:], D.doors[:i][::-1]  # later depths, and earlier ones from the base upwards
        assert len(self.after) <= 1 and self.before[-1] == "0"
        if self.after:
            w, h, n = parse(later)[0]
            r = D.sp[self.after[0]].stride[0] // D.sp[base].stride[0]  # 2: the later cut lies on a coarser grid
            self.half = r == 2
            self.down = nn.Sequential(nn.Conv3d(cfg[-1][0], w, r, stride=r), *[Block(w, h) for _ in range(n)])
        st = [(2, 2, 2)] * (len(cfg) - 1) + ([tuple(fold)] if math.prod(fold) > 1 else []) + [(2, 2, 2)] * int(math.log2(k))
        c, L, g, at, s = cfg[-1][0], [], list(D.sp[base].stride), {}, parse(steps)
        assert len(s) == len(st)
        for j, ((w, h, n), t) in enumerate(zip(s, st)):
            L.append(Up(c, w, h, n, t))
            c, g = w, [a // b for a, b in zip(g, t)]
            at.update({q: j for q in self.before if q != "0" and list(D.sp[q].stride) == g})
        at["0"] = len(st) - 1
        assert g == [1, 1, 1] and set(at) == set(self.before), (g, at)
        self.lift, self.at = nn.ModuleList(L), at
        self.outs = nn.ModuleDict({self.key(q): nn.Conv3d(s[at[q]][0] if q in at else parse(later)[0][0], D.sp[q].C, 1) for q in D.doors if q != base})
        nn.init.zeros_(self.outs["d0"].weight), nn.init.zeros_(self.outs["d0"].bias)
        for q in D.doors:
            if q != base:
                self.register_buffer("mu_" + self.key(q), torch.zeros(1, D.sp[q].C, 1, 1, 1))
                self.register_buffer("sd_" + self.key(q), torch.ones(1, D.sp[q].C, 1, 1, 1))

    @staticmethod
    def key(q):
        return "d" + q.replace(".", "_")

    def stat(self, q):
        return (self.mu, self.sd) if q == self.base else (getattr(self, "mu_" + self.key(q)), getattr(self, "sd_" + self.key(q)))

    def raw(self, z, q):
        m, s = self.stat(q)
        return z * s + m

    def forward(self, c, q):
        s, big = c.shape[2:], c.requires_grad is False and torch.is_grad_enabled() and c.shape[2:].numel() * self.k ** 3 > 16e6
        x = (F.pad(c, [t for n, g in zip(reversed(s), reversed(self.cell)) for t in (0, -n % g)], mode="replicate") - self.mean) * self.gain
        g = h = self.net(fold_voxels(x, self.fold) if math.prod(self.fold) > 1 else x)
        out = {self.base: self.out(h)}
        if q in self.after:
            if self.half:
                h = F.pad(h, (0, h.shape[4] % 2, 0, h.shape[3] % 2, 0, h.shape[2] % 2), mode="replicate")
            out[q] = self.outs[self.key(q)](self.down(h))
        elif q != self.base:
            for j, l in enumerate(self.lift[:self.at[q] + 1]):
                g = checkpoint(l, g, x, use_reentrant=False) if big else l(g, x)
                for p in self.before:
                    if self.at[p] == j and p != "0":
                        out[p] = self.outs[self.key(p)](g)
            if q == "0":
                r = self.outs["d0"](g)[tuple([slice(None)] * 2 + [slice(0, n * self.k) for n in s])]
                m, d = self.stat("0")
                out[q] = (F.interpolate(c.float(), scale_factor=self.k, mode="trilinear") + r.float() / self.gain - m) / d
        return out


def cut_to(z, h):  # an odd side is padded at its end before it is halved
    return z[tuple([slice(None)] * 2 + [slice(0, n) for n in h.shape[2:]])]


class At(nn.Module):
    """One depth of a trained ladder, with the interface of an entry."""

    def __init__(self, lad, q, stride):
        super().__init__()
        self.lad, self.q, self.stride = lad, q, stride

    def forward(self, c):
        z = self.lad(c, self.q)[self.q]
        return z[tuple([slice(None)] * 2 + [slice(0, math.ceil(n * self.lad.k / s)) for n, s in zip(c.shape[2:], self.stride)])]

    def raw(self, z):
        return self.lad.raw(z, self.q)


def make(a, net):
    D = Depths(a["encoder"], net, a["doors"].split(","))
    n = len(parse(a["cfg"])) - 1
    fold = tuple(int(s / a["k"] / 2 ** n) for s in D.sp[a["base"]].stride)
    return D, Ladder(D, a["base"], parse(a["cfg"]), fold, a["k"], a["later"], a["steps_up"]).cuda()


def load_at(path, q, net):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    D, lad = make(ck["args"], net)
    lad.load_state_dict(ck["state"])
    return At(lad.eval(), q, D.sp[q].stride), D.sp[q], ck


def main():
    ap = argparse.ArgumentParser()
    for k in ["store", "model_dir", "list", "dev_list", "cfg", "out", "sharp", "pool", "doors", "base", "later", "steps_up", "encoder", "probe"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--k", type=float, required=True)
    ap.add_argument("--steps", type=int, required=True, help="scans seen by every process")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--share", type=float, default=0.4, help="share of the steps at the base depth, the others share the rest")
    ap.add_argument("--w_door", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--scale", type=float, default=256.0)
    ap.add_argument("--warm", type=float, default=0.25)
    ap.add_argument("--every", type=int, default=5000, help="steps between two checks on 40 development scans")
    ap.add_argument("--mem_frac", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--via", default="", help="merlin: the store holds the Merlin window, the network sees the volume with this encoder's own preprocessing")
    a = ap.parse_args()
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    _, net, C = ENCODERS[a.encoder][0](a.model_dir)
    if a.encoder in UNETS:
        from lat.store_reads import slab_convs
        slab_convs(net)
    norm, conv = ENCODERS[a.encoder][1], coarse_input(a.encoder, a.via, a.k)
    D, lad = make(vars(a), net)
    pool = [int(v) for v in (a.pool.split("x") * 3)[:3]]
    pool = [pool[0], pool[1], pool[1]] if "x" in a.pool else pool
    names = [l.split()[0] for l in open(a.list)]
    names = [n for n in names if os.path.exists(os.path.join(a.store, n + ".npy")) and os.path.exists(os.path.join(a.sharp, n + ".npy"))]
    dev = [l.split()[0] for l in open(a.dev_list)][:100]
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)

    def seen(n, shape, flips=(), gain=1.0, shift=0.0, part=None):  # the sharp scan on the working grid (part: block of the coarse volume)
        v = np.load(os.path.join(a.sharp, n + ".npy"), mmap_mode="r")
        v = v[tuple(slice(q.start * f, q.stop * f) for q, f in zip(part, pool))] if part else v
        v = norm(torch.from_numpy(np.array(v)).cuda().float())[None, None]
        v = F.pad(v, [t for m, f, s in zip(reversed(shape), reversed(pool), reversed(v.shape[2:])) for t in (0, m * f - s)], mode="replicate")
        v = F.interpolate(v, size=tuple(int(round(m * a.k)) for m in shape), mode="area")
        return ((v.flip([2 + f for f in flips]) if flips else v) * gain + shift).clamp(0, 1)

    @torch.no_grad()
    def target(v):
        with amp():
            h, fm = D.targets(v.half())
        return {q: t.float() for q, t in h.items()}, fm.float()

    low = lambda v: v.clamp_min(a.floor * v.median())
    with torch.no_grad():
        S = {}
        for n in names[:64]:
            h, fm = target(seen(n, conv(volume(a.store, n)).shape[2:]))
            for q, t in [*h.items(), ("map", fm)]:
                s = S.setdefault(q, [0, 0, 0])
                s[0] += t.double().sum((0, 2, 3, 4)); s[1] += (t.double() ** 2).sum((0, 2, 3, 4)); s[2] += t[0, 0].numel()
        st = {q: ((s[0] / s[2]).view(1, -1, 1, 1, 1).float(), low((s[1] / s[2] - (s[0] / s[2]) ** 2).clamp_min(1e-8).sqrt()).view(1, -1, 1, 1, 1).float()) for q, s in S.items()}
        for q in D.doors:
            m, d = lad.stat(q)
            m[:], d[:] = st[q]
        fm_, fv = st["map"]
        ref = torch.stack([tokens(target(seen(n, conv(volume(a.store, n)).shape[2:]))[1]) for n in dev])
        tm, ts = ref.mean(0), low(ref.std(0)).clamp_min(1e-4)
    if rank == 0:
        z = torch.randn(1, 1, *map(int, a.probe.split(",")), device="cuda")
        cost = {}
        with torch.no_grad(), amp():
            for q in D.doors:
                e = At(lad, q, D.sp[q].stride)
                h = e.raw(e(D.sp[q].inp(z)))
                w = D.sp[q].skipped(F.interpolate(z, scale_factor=a.k, mode="trilinear"))
                assert h.shape == w.shape, (q, h.shape, w.shape)
                cost[q] = [round(gflops(e, D.sp[q].inp(z)), 1), round(gflops(D.sp[q].deep, h.half()), 1)]
        print(len(names), "volumes", sum(p.numel() for p in lad.parameters()), "weights, GFLOP before and after the handover", json.dumps(cost), flush=True)

    @torch.no_grad()
    def evaluate():
        lad.eval()
        out = {q: 0.0 for q in D.doors}
        for i, n in enumerate(dev[:40]):
            c = conv(volume(a.store, n).cuda())
            for q in D.doors:
                e = At(lad, q, D.sp[q].stride)
                with amp():
                    t = tokens(D.sp[q].deep(e.raw(e(D.sp[q].inp(c)))).float())
                out[q] += (((t - ref[i]) / ts) ** 2).mean().item() / 40
        lad.train()
        return {q: round(v, 4) for q, v in out.items()}
    if ddp:
        for p in lad.parameters():
            dist.broadcast(p.data, 0)
    opt = torch.optim.AdamW(lad.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = a.steps // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / N))))

    def sample(i):
        r = np.random.default_rng([a.seed, rank, i])
        n = names[r.integers(len(names))]
        v, flips, part = np.load(os.path.join(a.store, n + ".npy")), [], None
        if a.encoder in UNETS:  # sides that need no padding, as in lat.enter
            part = tuple(slice(o, o + m // 4 * 4) for m in v.shape for o in [int(r.integers(m % 4 + 1))])
            v = v[part]
        for ax in range(3):
            if r.random() < 0.5:
                v = np.flip(v, ax)
                flips.append(ax)
        g, b = float(r.uniform(0.92, 1.08)), float(r.uniform(-0.02, 0.02))
        rest = [q for q in D.doors if q != a.base]
        q = a.base if r.random() < a.share else rest[r.integers(len(rest))]
        c = torch.from_numpy(v.astype(np.float32) / 65535.0)[None, None].pin_memory()
        return c if a.via else (c * g + b).clamp(0, 1), n, flips, g, b, q, part
    ex = ThreadPoolExecutor(3)
    fut, agg, bad, t0, log = [ex.submit(sample, i) for i in range(6)], {}, 0, time.time(), []
    lad.train()
    for i in range(a.steps):
        c, n, flips, g, b, q, part = fut.pop(0).result()
        fut.append(ex.submit(sample, i + 6))
        c = c.cuda(non_blocking=True)
        c = (conv(c) * g + b).clamp(0, 1) if a.via else c
        warm = i < a.warm * a.steps  # first the direct targets alone, then also what the frozen stages make of the drawn depth
        hd, fd = target(seen(n, c.shape[2:], flips, g, b, part))
        sp = D.sp[q]
        with amp():
            zs = {p: cut_to(z, hd[p]) for p, z in lad(sp.inp(c), q).items()}
        l1 = torch.stack([share(z.float(), (hd[p] - lad.stat(p)[0]) / lad.stat(p)[1]) for p, z in zs.items()])
        loss, l2, l3 = a.w_door * l1.mean(), torch.zeros(()), torch.zeros(())
        if not warm:
            with amp():
                fm = sp.deep(lad.raw(zs[q], q), ckpt=hd["0"][0, 0].numel() > 16e6)
            fm = fm.float()
            l2, l3 = share((fm - fm_) / fv, (fd - fm_) / fv), share((tokens(fm) - tm) / ts, (tokens(fd) - tm) / ts)
            loss = loss + l2 + l3
        (loss * a.scale / a.accum).backward()
        agg.setdefault(q, []).append((l1[list(zs).index(q)].item(), l2.item(), l3.item()))
        if (i + 1) % a.accum == 0:
            for p in lad.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if ddp:
                    dist.all_reduce(p.grad)
                p.grad /= a.scale * world
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(lad.parameters(), 1.0)):
                opt.step()
            else:
                bad += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
        if rank == 0 and ((i + 1) % 1000 == 0 or i + 1 == a.steps):
            log.append({"step": i + 1, **{q: np.mean(v, 0).round(4).tolist() for q, v in sorted(agg.items())}, "bad": bad, "time": round(time.time() - t0)})
            agg = {}
            if (i + 1) % a.every == 0 or i + 1 == a.steps:
                log[-1]["dev_tok"] = evaluate()
            print(json.dumps(log[-1]), flush=True)
            torch.save({"state": lad.state_dict(), "C": C, "args": vars(a), "cost": cost, "log": log}, os.path.join(a.out, "last.pt"))
            json.dump({"args": vars(a), "cost": cost, "log": log}, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
