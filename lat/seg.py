"""NativeEntry in front of a published segmentation network (CT-FM whole-body segmentation, SegResNetDS) whose encoder and
decoder stay unchanged. The coarse volume enters at the cut, the frozen deep stages give every deeper level, and the frozen
decoder runs up to the level of the cut, where the network has its own output head. With --outl below that level the entry
also predicts the outputs of the skipped stages, which the frozen decoder needs for its last levels.

prep : ct.nii.gz and merged masks -> uint16 volumes and uint8 labels, axes S P L
train: entry (or a rival) on the training images, no labels
eval : Dice per structure and scan of several reads"""
import argparse
import glob
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lat.door import gflops, parse
from lat.enter import Entry, share


def load_net(d):
    from monai.networks.nets.segresnet_ds import SegResNetDS
    from safetensors.torch import load_file
    c = json.load(open(os.path.join(d, "config.json")))
    n = SegResNetDS(spatial_dims=3, init_filters=c["init_filters"], in_channels=1, out_channels=c["out_channels"], blocks_down=tuple(c["blocks_down"]), dsdepth=c["dsdepth"])
    s = load_file(os.path.join(d, "model.safetensors"))
    s = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in s.items()}
    n.load_state_dict(s)
    n.eval().cuda()
    for p in n.parameters():
        p.requires_grad_(False)
    return n


class Seg:
    """The frozen network cut in front of encoder stage `cut` (1-based, stride 2^(cut-1)). The decoder stops at output level `out`
    (0: full grid, 2: stride 4). skipped(x) -> input of the stage; deep(h) -> decoder map in front of the head; head(map) -> logits."""

    def __init__(self, net, cut=3, out=2):
        self.net, self.L, self.cut, self.out = net, net.encoder.layers, cut, out
        self.C, self.stride = 32 * 2 ** (cut - 1), 2 ** (cut - 1)
        self.n_up = len(net.up_layers) - out  # decoder levels that run
        self.Cm = 32 * 2 ** out
        self.lost = list(range(out, cut - 1))  # skipped stages whose outputs the decoder needs (0-based)

    def skipped(self, x):
        x = self.net.encoder.conv_init(x)
        for i in range(self.cut - 1):
            x = self.L[i]["downsample"](self.L[i]["blocks"](x))
        return x

    def decode(self, maps, also=None):  # maps: outputs of the stages, deepest last; also: a second level to return
        maps = list(maps)
        x = maps.pop()
        for i, l in enumerate(self.net.up_layers[:self.n_up]):
            x = l["blocks"](l["upsample"](x) + maps.pop())
            if also is not None and len(self.net.up_layers) - 1 - i == also:
                mid = x
        return x if also is None else (mid, x)

    def tap(self, x):  # sharp read: outputs of the skipped stages that the decoder needs, input of the cut, decoder maps
        o, h = [], self.net.encoder.conv_init(x)
        for i, l in enumerate(self.L):
            cut = h if i == self.cut - 1 else None if i < self.cut else cut
            h = l["blocks"](h)
            o.append(h)
            h = l["downsample"](h) if i < len(self.L) - 1 else h
        return [o[i] for i in self.lost], cut, self.decode(o[self.out:], self.cut - 1)

    def deep(self, h, skips=(), also=None):
        o = list(skips)
        for i in range(self.cut - 1, len(self.L)):
            h = self.L[i]["blocks"](h)
            o.append(h)
            h = self.L[i]["downsample"](h) if i < len(self.L) - 1 else h
        return self.decode(o, also)

    def full(self, x, out=None):  # the whole network on x, output level out
        o = []
        x = self.net.encoder.conv_init(x)
        for i, l in enumerate(self.L):
            x = l["blocks"](x)
            o.append(x)
            x = l["downsample"](x) if i < len(self.L) - 1 else x
        out = self.out if out is None else out
        m = o.pop()
        for l in self.net.up_layers[:len(self.net.up_layers) - out]:
            m = l["blocks"](l["upsample"](m) + o.pop())
        return m

    def head(self, m, out=None):
        out = self.out if out is None else out
        return self.net.up_layers[len(self.net.up_layers) - 1 - out]["head"](m)


def prep_one(a):
    import nibabel as nib
    src, mask, out, zoom = a
    n = os.path.basename(src).split(".")[0]
    if os.path.exists(f"{out}/lab/{n}.npy") or (mask is None and os.path.exists(f"{out}/img/{n}.npy")):
        return n
    im = nib.load(src)
    ax = nib.orientations.ornt_transform(nib.orientations.io_orientation(im.affine), nib.orientations.axcodes2ornt(("S", "P", "L")))
    v = nib.orientations.apply_orientation(np.asanyarray(im.dataobj, dtype=np.float32), ax)
    v = np.round((np.clip(v, -1024, 2048) + 1024) / 3072 * 65535).astype(np.uint16)
    np.save(f"{out}/img/{n}.npy", np.ascontiguousarray(v))
    if mask is not None:
        m = nib.orientations.apply_orientation(np.asanyarray(nib.load(mask).dataobj).astype(np.uint8), ax)
        assert m.shape == v.shape, n
        np.save(f"{out}/lab/{n}.npy", np.ascontiguousarray(m))
    return n


def load(p, k=16):  # volume padded at the end to a multiple of k
    v = torch.from_numpy(np.load(p).astype(np.float32) / 65535.0)[None, None]
    return F.pad(v, [t for s in reversed(v.shape[2:]) for t in (0, -s % k)], mode="replicate" if min(v.shape[2:]) > k else "constant")


def pool(x, d):
    return F.avg_pool3d(x, d)


def build(name, S, cfg, C, k=4, fine=""):
    """cfg: grids of the coarse volume (or its cells) and coarser. fine: one width:hidden:blocks per grid finer than that."""
    from lat.seg_restore import Enlarger, EntrySkips, SegRestorer, UNet
    if name in ("entry", "enlarge"):
        f = S.stride // k // 2 ** (len(parse(cfg)) - 1)
        if name == "enlarge":
            return Enlarger(S, C, parse(cfg), (f,) * 3, k, parse(fine)).cuda()
        return (EntrySkips(S, C, parse(cfg), (f,) * 3, k, parse(fine)) if S.lost else Entry(C, parse(cfg), fold=(f,) * 3)).cuda()
    fine = parse(fine) if fine else []
    return (SegRestorer(S, C, parse(cfg), fine) if name == "restore" else UNet(C, parse(cfg), fine)).cuda()


def lean(e):
    """The same network for inference, with the additions and the channel norm of its blocks in half precision and in place."""
    import types
    from lat.door import Block

    def block(m, x):
        r = torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32).square_().div_(x.shape[1]).add_(1e-4).rsqrt_().to(x.dtype)
        y = m.c2(torch._C._nn.gelu_(m.c1(x * r)))
        return x.add_(y.mul_(m.g.to(y.dtype)))

    for m in e.modules():
        if isinstance(m, Block):
            m.forward = types.MethodType(block, m)
    e.raw = lambda z: z.mul_(e.sd.to(z.dtype)).add_(e.mu.to(z.dtype))
    if hasattr(e, "raws"):
        e.raws = lambda sk: [v.mul_(getattr(e, f"sd{i}").to(v.dtype)).add_(getattr(e, f"mu{i}").to(v.dtype)) for i, v in enumerate(sk)]
    return e


def through(kind, S, e, c, also=None):  # network output -> decoder map
    if kind == "enlarge":  # the whole frozen network reads the sharpened volume
        v = e(c)
        return v, S.full(v)
    if kind == "entry" and S.lost:
        z, sk = e(c)
        return (z, sk), S.deep(e.raw(z), e.raws(sk), also)
    z = e(c)
    return z, S.deep(e.raw(z)) if kind == "entry" else e.raw(z)


def loader(a):
    crop = [int(v) for v in a.crop.split(",")]
    names = [n for n in open(a.list).read().split() if os.path.exists(f"{a.data}/img/{n}.npy")]
    names = [n for n in names if min(np.load(f"{a.data}/img/{n}.npy", mmap_mode="r").shape) >= 32]

    def sample(i):
        r = np.random.default_rng([a.seed, i])
        v = np.load(f"{a.data}/img/{names[r.integers(len(names))]}.npy", mmap_mode="r")
        sl = []
        for m, s in zip(v.shape, crop):
            s = min(s, m) // 16 * 16
            o = int(r.integers(0, m - s + 1))
            sl.append(slice(o, o + s))
        v = np.array(v[tuple(sl)])
        x = torch.from_numpy(v.astype(np.float32) / 65535.0)[None, None].pin_memory()
        return x, float(r.uniform(0.92, 1.08)), float(r.uniform(-0.02, 0.02))
    return names, sample


def train_skips(a, S, e):
    """Training of an entry that also predicts the outputs of the skipped stages. Loss: 0.5 x the mean unexplained share of the
    predicted maps, 0.5 x each of the decoder maps at the level of the cut and at the output level."""
    names, sample = loader(a)
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)

    def target(x):
        with torch.no_grad(), amp():
            sk, h, m = S.tap(x)
            return [v.float() for v in (h, *sk, *m)]
    with torch.no_grad():
        s = None
        for i in range(48):
            t = target(sample(10 ** 6 + i)[0].cuda())
            s = s or [[0, 0, 0] for _ in t]
            for q, h in zip(s, t):
                q[0] += h.double().sum((0, 2, 3, 4)); q[1] += (h.double() ** 2).sum((0, 2, 3, 4)); q[2] += h[0, 0].numel()
        st = [(q[0] / q[2], (q[1] / q[2] - (q[0] / q[2]) ** 2).clamp_min(1e-8).sqrt()) for q in s]
        st = [(m.view(1, -1, 1, 1, 1).float(), v.clamp_min(0.1 * v.median()).view(1, -1, 1, 1, 1).float()) for m, v in st]
        n = len(S.lost)
        e.mu[:], e.sd[:] = st[0]
        for i in range(n):
            getattr(e, f"mu{i}")[:], getattr(e, f"sd{i}")[:] = st[1 + i]
        z = torch.randn(1, 1, 96, 160, 160, device="cuda")
        with amp():
            cost = {"read": gflops(lambda t: through("entry", S, e, t)[1], pool(z, a.k)), "entry": gflops(e, pool(z, a.k)), "sharp": gflops(S.full, z), "sharp_full_decoder": gflops(lambda t: S.full(t, 0), z)}
    print(len(names), "volumes", sum(p.numel() for p in e.parameters()), "weights", json.dumps({q: round(v, 1) for q, v in cost.items()}), flush=True)
    if a.steps == 0:
        return e
    opt = torch.optim.AdamW(e.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = a.steps // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / N))))
    ex, agg, bad, t0, log = ThreadPoolExecutor(3), [], 0, time.time(), []
    fut = [ex.submit(sample, i) for i in range(6)]
    os.makedirs(a.out, exist_ok=True)
    sc = lambda v, j: (v.float() - st[j][0]) / st[j][1]
    for i in range(a.steps):
        x, g, b = fut.pop(0).result()
        fut.append(ex.submit(sample, i + 6))
        x = (x.cuda(non_blocking=True) * g + b).clamp(0, 1)
        t = target(x)
        warm = i < a.warm * a.steps
        with amp():
            z, sk = e(pool(x, a.k))
        l = [share(v.float(), sc(t[j], j)) for j, v in enumerate((z, *sk))]
        l1, l2 = sum(l) / len(l), [torch.zeros((), device="cuda")] * 2
        if not warm:
            with amp():
                m = S.deep(e.raw(z), e.raws(sk), S.cut - 1)
            l2 = [share(sc(v, 1 + n + j), sc(t[1 + n + j], 1 + n + j)) for j, v in enumerate(m)]
        ((0.5 * l1 + 0.5 * l2[0] + 0.5 * l2[1]) * 256.0 / a.accum).backward()
        agg.append([v.item() for v in (*l, *l2)])
        if (i + 1) % a.accum == 0:
            for p in e.parameters():
                p.grad /= 256.0
            if torch.isfinite(nn.utils.clip_grad_norm_(e.parameters(), 1.0)):
                opt.step()
            else:
                bad += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
        if (i + 1) % 500 == 0 or i + 1 == a.steps:
            log.append({"step": i + 1, "maps": np.round(np.mean(agg, 0), 4).tolist(), "bad": bad, "time": round(time.time() - t0)})
            agg = []
            print(json.dumps(log[-1]), flush=True)
            torch.save({"state": e.state_dict(), "C": S.C, "args": vars(a), "cost": cost, "log": log}, os.path.join(a.out, "last.pt"))


def train_enlarge(a, S, e, rank, world):
    """Training of a learned enlargement in front of the whole frozen network. Goal maps: the loss of train_skips, with the maps that
    the frozen network computes from the sharpened volume, from the first step on. Goal image: absolute error of the volume, relative
    to that of the trilinear enlargement. With torchrun the crops of one optimiser step are shared by the processes (same result)."""
    import torch.distributed as dist
    names, sample = loader(a)
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)
    maps = lambda x: (lambda sk, h, m: [v.float() for v in (h, *sk, *m)])(*S.tap(x))
    n = len(S.lost)
    with torch.no_grad(), amp():
        s = None
        for i in range(48 if a.goal == "maps" else 0):
            t = maps(sample(10 ** 6 + i)[0].cuda())
            s = s or [[0, 0, 0] for _ in t]
            for q, h in zip(s, t):
                q[0] += h.double().sum((0, 2, 3, 4)); q[1] += (h.double() ** 2).sum((0, 2, 3, 4)); q[2] += h[0, 0].numel()
        st = [(q[0] / q[2], (q[1] / q[2] - (q[0] / q[2]) ** 2).clamp_min(1e-8).sqrt()) for q in s or []]
        st = [(m.view(1, -1, 1, 1, 1).float(), v.clamp_min(0.1 * v.median()).view(1, -1, 1, 1, 1).float()) for m, v in st]
        z = torch.randn(1, 1, 96, 160, 160, device="cuda")
        cost = {"read": gflops(lambda t: through("enlarge", S, e, t)[1], pool(z, a.k)), "entry": gflops(e, pool(z, a.k)), "sharp_full_decoder": gflops(lambda t: S.full(t, 0), z)}
    if rank == 0:
        print(len(names), "volumes", sum(p.numel() for p in e.parameters()), "weights", json.dumps({q: round(v, 1) for q, v in cost.items()}), flush=True)
    if a.steps == 0:
        return e
    assert a.accum % world == 0
    opt = torch.optim.AdamW(e.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N, mine = a.steps // a.accum, range(rank, a.steps, world)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / N))))
    ex, agg, bad, t0, log = ThreadPoolExecutor(3), [], 0, time.time(), []
    fut = [ex.submit(sample, i) for i in mine[:6]]
    os.makedirs(a.out, exist_ok=True)
    sc = lambda v, j: (v.float() - st[j][0]) / st[j][1]
    for j, i in enumerate(mine):
        x, g, b = fut.pop(0).result()
        if j + 6 < len(mine):
            fut.append(ex.submit(sample, mine[j + 6]))
        x = (x.cuda(non_blocking=True) * g + b).clamp(0, 1)
        c = pool(x, a.k)
        with amp():
            v = e(c)
        if a.goal == "image":
            l = [F.l1_loss(v, x) / F.l1_loss(F.interpolate(c, scale_factor=a.k, mode="trilinear"), x).clamp_min(1e-4)]
            loss = l[0]
        else:
            with amp():
                with torch.no_grad():
                    t = maps(x)
                m = maps(v)
            l = [share(sc(p, q), sc(r, q)) for q, (p, r) in enumerate(zip(m, t))]
            loss = 0.5 * sum(l[:1 + n]) / (1 + n) + 0.5 * l[-2] + 0.5 * l[-1]
        (loss * 256.0 / a.accum).backward()
        agg.append([q.item() for q in l])
        if (j + 1) % (a.accum // world) == 0:
            for p in e.parameters():
                p.grad = torch.zeros_like(p) if p.grad is None else p.grad
                if world > 1:
                    dist.all_reduce(p.grad)
                p.grad /= 256.0
            if torch.isfinite(nn.utils.clip_grad_norm_(e.parameters(), 1.0)):
                opt.step()
            else:
                bad += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
        if rank == 0 and ((i + world) % 500 == 0 or j + 1 == len(mine)):
            log.append({"step": i + world, "maps": np.round(np.mean(agg, 0), 4).tolist(), "bad": bad, "time": round(time.time() - t0), "GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)})
            agg = []
            print(json.dumps(log[-1]), flush=True)
            torch.save({"state": e.state_dict(), "C": S.C, "args": vars(a), "cost": cost, "log": log}, os.path.join(a.out, "last.pt"))


def train(a):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    S = Seg(load_net(a.model), a.cut, a.outl)
    C = S.C if a.kind in ("entry", "enlarge") else S.Cm
    torch.manual_seed(a.seed)
    e = build(a.kind, S, a.cfg, C, a.k, a.fine)
    if a.kind == "enlarge":
        return train_enlarge(a, S, e, rank, world)
    if S.lost and a.kind == "entry":
        return train_skips(a, S, e)
    names, sample = loader(a)
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)
    k = a.k

    def target(x):
        with torch.no_grad(), amp():
            if S.lost:  # rival with an output finer than the cut
                m = S.full(x).float()
                return m, m
            h = S.skipped(x)
            return h.float(), S.deep(h).float()
    with torch.no_grad():
        s = [[0, 0, 0], [0, 0, 0]]
        for i in range(48):
            for q, h in zip(s, target(sample(10 ** 6 + i)[0].cuda())):
                q[0] += h.double().sum((0, 2, 3, 4)); q[1] += (h.double() ** 2).sum((0, 2, 3, 4)); q[2] += h[0, 0].numel()
        (dm, dv), (fm, fv) = [(q[0] / q[2], (q[1] / q[2] - (q[0] / q[2]) ** 2).clamp_min(1e-8).sqrt()) for q in s]
        sh = lambda v: v.view(1, -1, 1, 1, 1).float()
        low = lambda v: v.clamp_min(0.1 * v.median())
        dm, dv, fm, fv = sh(dm), sh(low(dv)), sh(fm), sh(low(fv))
        e.mu[:], e.sd[:] = (dm, dv) if a.kind == "entry" else (fm, fv)
        if a.kind == "restore":
            e.calibrate(pool(sample(10 ** 6 + i)[0].cuda(), k) for i in range(48))
        z = torch.randn(1, 1, 96, 160, 160, device="cuda")
        with amp():
            cost = {"read": gflops(lambda t: through(a.kind, S, e, t)[1], pool(z, k)), "sharp": gflops(S.full, z), "sharp_full_decoder": gflops(lambda t: S.full(t, 0), z)}
    print(len(names), "volumes", sum(p.numel() for p in e.parameters()), "weights", json.dumps({q: round(v, 1) for q, v in cost.items()}), flush=True)
    if a.steps == 0:
        return e
    opt = torch.optim.AdamW(e.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = a.steps // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / N))))
    ex, agg, bad, t0, log = ThreadPoolExecutor(3), [], 0, time.time(), []
    fut = [ex.submit(sample, i) for i in range(6)]
    os.makedirs(a.out, exist_ok=True)
    for i in range(a.steps):
        x, g, b = fut.pop(0).result()
        fut.append(ex.submit(sample, i + 6))
        x = (x.cuda(non_blocking=True) * g + b).clamp(0, 1)
        hd, fd = target(x)
        warm = a.kind == "entry" and i < a.warm * a.steps
        with amp():
            z = e(pool(x, k))
            m = (S.deep(e.raw(z.detach() if warm else z)) if a.kind == "entry" else e.raw(z))
        z, m = z.float(), m.float()
        l1 = share(z, (hd - e.mu) / e.sd) if a.kind == "entry" else torch.zeros((), device="cuda")
        l2 = share((m - fm) / fv, (fd - fm) / fv)
        ((0.5 * l1 + (0 if warm else 1) * l2) * 256.0 / a.accum).backward()
        agg.append((l1.item(), l2.item()))
        if (i + 1) % a.accum == 0:
            for p in e.parameters():
                p.grad /= 256.0
            if torch.isfinite(nn.utils.clip_grad_norm_(e.parameters(), 1.0)):
                opt.step()
            else:
                bad += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
        if (i + 1) % 500 == 0 or i + 1 == a.steps:
            m_ = np.mean(agg, 0); agg = []
            log.append({"step": i + 1, "cut": round(float(m_[0]), 4), "map": round(float(m_[1]), 4), "bad": bad, "time": round(time.time() - t0)})
            print(json.dumps(log[-1]), flush=True)
            torch.save({"state": e.state_dict(), "C": C, "args": vars(a), "cost": cost, "log": log}, os.path.join(a.out, "last.pt"))


@torch.no_grad()
def evaluate(a):
    S = Seg(load_net(a.model), a.cut, a.outl)
    R, own = {}, {}
    up = lambda c, f: F.interpolate(c, scale_factor=f, mode="trilinear")
    pad = lambda c: F.pad(c, [t for s in reversed(c.shape[2:]) for t in (0, -s % 16)], mode="constant")
    for r in filter(None, a.reads.split(",")):  # sharp:OUT, own:D:OUT, up:D:F:OUT (pooled by D, enlarged by F)
        q = r.split(":")
        o = int(q[-1])
        if q[0] == "sharp":
            R[r] = lambda x, o=o: (S.full(x, o), o)
        elif q[0] == "own":
            R[r] = lambda x, o=o, d=int(q[1]): (S.full(pad(pool(x, d)), o), o)
        else:
            R[r] = lambda x, o=o, d=int(q[1]), f=int(q[2]): (S.full(pad(up(pool(x, d), f)), o), o)
    for q in filter(None, a.entries.split(",")):
        n, p = q.split("=")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        t = ck["args"]
        T = Seg(S.net, t["cut"], t["outl"])
        e = build(t["kind"], T, t["cfg"], ck["C"], t["k"], t.get("fine", "")).eval()
        e.load_state_dict(ck["state"])
        if a.lean:
            lean(e)
        own[n] = e
        R[n] = lambda x, e=e, t=t, T=T: (through(t["kind"], T, e, pool(x, t["k"]))[1], T.out)
    scale = {r: 1 if r.startswith("sharp") else int(r.split(":")[1]) if r.startswith("own") else int(r.split(":")[1]) // int(r.split(":")[2]) if r.startswith("up") else 1 for r in R}
    names = open(a.list).read().split()
    i, n = map(int, a.part.split("/"))
    names = names[i::n]
    D = {r: [] for r in R}
    with ThreadPoolExecutor(2) as ex:
        L = ex.map(lambda n: (load(f"{a.data}/img/{n}.npy"), torch.from_numpy(np.load(f"{a.data}/lab/{n}.npy").astype(np.int64)) if not a.against else np.load(f"{a.data}/img/{n}.npy", mmap_mode="r").shape[-3:]), names)
        for n, (x, y) in zip(names, L):
            if a.block:  # central block of the training size
                q = [min(b, (t // 16) * 16) for b, t in zip(map(int, a.block.split(",")), y.shape)]
                c = [(t - b) // 2 for b, t in zip(q, y.shape)]
                w = tuple(slice(i, i + b) for i, b in zip(c, q))
                x, y = x[(slice(None), slice(None)) + w], y[w]
            x = x.cuda()
            if a.against:  # agreement without masks: the label map of this read takes the place of the reference
                with torch.autocast("cuda", dtype=torch.float16):
                    m, o = R[a.against](x)
                y = argmax_up(m, lambda q, o=o: S.head(q, o).float(), 2 ** o * scale[a.against], tuple(y))
                del m
            y = y.cuda()
            G = torch.bincount(y.flatten(), minlength=118)[:118]
            mid = y.shape[1] // 2
            keep = {"img": x[0, 0, :y.shape[0], mid], "coarse": pool(x, a.k)[0, 0, :, mid // a.k], "ref": y[:, mid]}
            for r, f in R.items():
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        m, o = f(x)
                except torch.OutOfMemoryError:  # a very large scan: this read on the processor in full precision
                    print("processor:", n, r, flush=True)
                    m = None
                if m is None:
                    torch.cuda.empty_cache()
                    torch.set_num_threads(24)
                    S.net.cpu(), own.get(r, S.net).cpu()
                    m, o = f(x.cpu())
                    S.net.cuda(), own.get(r, S.net).cuda()
                    m = m.half().cuda()
                st = 2 ** o * scale[r]
                p = argmax_up(m, lambda q, o=o: S.head(q, o).float(), st, y.shape)
                keep[r] = p[:, mid]
                P = torch.bincount(p.flatten(), minlength=118)
                I = torch.bincount(p[p == y], minlength=118)
                D[r].append(torch.where(G > 0, 2 * I / (P + G).clamp_min(1), torch.full_like(I, -1, dtype=torch.float)).cpu().numpy().astype(np.float32))
                del m, p
            if a.save:  # middle coronal slice of the volume, the reference and every label map
                os.makedirs(a.save, exist_ok=True)
                np.savez_compressed(f"{a.save}/{n}.npz", **{k.replace(":", "_"): v.float().cpu().numpy().astype(np.float16 if k in ("img", "coarse") else np.uint8) for k, v in keep.items()})
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, names=np.array(names), **{r: np.array(v) for r, v in D.items()})
    for r, v in D.items():
        print(r, round(mdice(np.array(v)), 4), flush=True)


def argmax_up(m, head, st, shape, step=24):
    """Class of every voxel of the full grid: the output head on slabs of the decoder map (its kernel is 1 x 1 x 1), logits
    enlarged by st (trilinear, cell centres)."""
    Z, Y, X = shape
    out, n = torch.empty((Z, Y, X), dtype=torch.int64, device=m.device), m.shape[2]
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)
    for z0 in range(0, n, step):
        a, b = (max(0, z0 - 1), min(n, z0 + step + 1)) if st > 1 else (z0, min(n, z0 + step))
        with amp():
            l = head(m[:, :, a:b])
        s, h = (z0 - a) * st, (min(n, z0 + step) - z0) * st
        if st == 1:
            q = l[0, :, :, :Y, :X].argmax(0)
        else:
            q = torch.cat([F.interpolate(l[:, c:c + 40], scale_factor=st, mode="trilinear")[0, :, s:s + h, :Y, :X].half() for c in range(0, l.shape[1], 40)]).argmax(0)
        e = min(Z, z0 * st + q.shape[0])
        if e > z0 * st:
            out[z0 * st:e] = q[:e - z0 * st]
    return out


def mdice(v, ids=None):  # mean over the structures of the mean over the scans that contain them; -1: absent, background left out
    v = v if ids is None else v[ids]
    v = np.where(v < 0, np.nan, v)[:, 1:]
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        return float(np.nanmean(np.nanmean(v, 0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--data", required=True)
    ap.add_argument("--src", default="")
    ap.add_argument("--model", default="../models/wbs")
    ap.add_argument("--list", default="")
    ap.add_argument("--labels", default="", help="prep: list of the scans whose masks are stored too")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--kind", default="entry", help="entry, alone (network -> decoder map), restore or enlarge (sharpened volume -> whole network)")
    ap.add_argument("--goal", default="maps", help="enlarge: loss on the maps of the frozen network (maps) or on the volume (image)")
    ap.add_argument("--cfg", default="256:64:4")
    ap.add_argument("--fine", default="", help="width:hidden:blocks per grid finer than the coarse volume (or the cut), finest last")
    ap.add_argument("--cut", type=int, default=3)
    ap.add_argument("--outl", type=int, default=2)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--crop", default="128,192,192")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warm", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reads", default="sharp:2,own:4:0,up:4:4:2,up:4:2:1")
    ap.add_argument("--entries", default="")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--save", default="", help="eval: folder for the middle coronal slices")
    ap.add_argument("--lean", type=int, default=0, help="eval: half-precision form of the trained networks")
    ap.add_argument("--block", default="", help="eval: score the central block of this size (Z,Y,X) only")
    ap.add_argument("--against", default="", help="eval: a read of --reads whose label map replaces the masks (agreement, no labels)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.what == "prep":
        for q in ("img", "lab"):
            os.makedirs(f"{a.data}/{q}", exist_ok=True)
        lab = set(open(a.labels).read().split())
        src = {os.path.basename(p).split(".")[0]: p for p in glob.glob(a.src + "/Images/**/*.nii.gz", recursive=True)}
        msk = {os.path.basename(p).split(".")[0]: p for p in glob.glob(a.src + "/Masks/**/*.nii.gz", recursive=True)}
        jobs = [(p, msk[n] if n in lab else None, a.data, 1) for n, p in src.items() if not a.list or n in set(open(a.list).read().split())]
        with ProcessPoolExecutor(a.workers) as ex:
            for j, n in enumerate(ex.map(prep_one, jobs, chunksize=4)):
                if j % 200 == 0:
                    print(j, len(jobs), n, flush=True)
        print("prepared", len(jobs))
    elif a.what == "train":
        train(a)
    else:
        evaluate(a)
