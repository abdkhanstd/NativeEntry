"""Enter at scale. A coarse volume enters a frozen 3D encoder at the stage whose grid it already has. A very small network
(the door) maps the coarse volume to the input of that stage. It is trained without labels: the target is the encoder's own
read of the same coarse volume after enlargement to the grid on which the encoder works well (factor G of the stored
volume). Target and input come from the coarse volume alone, so flips, crops and intensity changes give new targets.

Stored coarse volumes: STORE/{encoder}_d{D}/NAME.npy, uint16 of the normalised intensity pooled by D.
Run on several GPUs with torchrun; gradients are summed over the processes."""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from lat.door import Block, Split, fold_voxels, gflops, parse
from lat.encoders import ENCODERS
from lat.fold import tokens


def enlarge(c, k):  # coarse volume -> grid of the target read (k = D / G)
    s = [int(round(n * k)) for n in c.shape[2:]]
    return F.interpolate(c, scale_factor=k, mode="trilinear", recompute_scale_factor=False) if k != 1 else c


class Entry(nn.Module):
    """Coarse volume on its own grid -> standardised input of the deep stage (same grid or 2 or 4 times coarser)."""

    def __init__(self, C, cfg, mean=0.25, gain=4.0, fold=(1, 1, 1)):
        super().__init__()
        self.mean, self.gain, self.fold = mean, gain, tuple(fold)  # cells of this many voxels are rearranged into channels
        L, c = [nn.Conv3d(math.prod(fold), cfg[0][0], 3, padding=1)], cfg[0][0]
        for i, (w, h, n) in enumerate(cfg):
            if i:
                L.append(nn.Conv3d(c, w, 2, stride=2))
            L += [Block(w, h) for _ in range(n)]
            c = w
        self.net, self.out = nn.Sequential(*L), nn.Conv3d(c, C, 1)
        self.register_buffer("mu", torch.zeros(1, C, 1, 1, 1))
        self.register_buffer("sd", torch.ones(1, C, 1, 1, 1))

    def forward(self, c):
        h = (c - self.mean) * self.gain
        if math.prod(self.fold) > 1:
            h = fold_voxels(h, self.fold)
        for m in self.net:
            if isinstance(m, nn.Conv3d) and m.stride[0] == 2:
                h = F.pad(h, (0, h.shape[4] % 2, 0, h.shape[3] % 2, 0, h.shape[2] % 2), mode="replicate")
            h = m(h)
        return self.out(h)

    def raw(self, z):
        return z * self.sd + self.mu


def share(p, t):  # share of the target that is not explained: 0 = exact, 1 = no better than the average
    return F.mse_loss(p, t) / (t ** 2).mean().clamp_min(0.05)


def load_entry(path, net=None):  # net: the frozen encoder, needed by networks that also see its own coarse read (lat.restore)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["args"].get("restore") or ck["args"].get("guide"):
        from lat.restore import Restorer
        d = Restorer(ck["args"]["encoder"], net, ck["C"], parse(ck["cfg"]), fold=ck["fold"]).cuda().eval()
    elif ck["args"].get("sharpen"):
        from lat.sharpen import Sharpener
        d = Sharpener(Split(ck["args"]["encoder"], net, ck["args"]["door"]), parse(ck["cfg"]), ck["fold"], ck["args"]["k"], parse(ck["args"]["sharpen"])).cuda().eval()
    else:
        d = Entry(ck["C"], parse(ck["cfg"]), fold=ck.get("fold", (1, 1, 1))).cuda().eval()
    d.load_state_dict(ck["state"])
    return d, ck


UNETS = ("genesis", "suprem")


def coarse_input(encoder, via, k):
    """What the entry sees: the stored coarse volume, or with via="merlin" (stored in the Merlin window) the same volume
    back in HU with the encoder's own preprocessing. VoCo needs sides that are multiples of 32 after enlargement: the
    coarse volume is padded with air at the end of each axis."""
    if not via:
        return lambda c, st=None: c
    norm = ENCODERS[encoder][1]
    m = max(1, int(round(32 / k))) if encoder == "voco" else 1
    u = max(1, int(round(8 / k))) if encoder in UNETS else 1  # three max poolings: sides that are multiples of 8 after enlargement

    def f(c, st=None):  # st: (mean, std) of the body voxels of the whole volume, for crops (MedicalNet's z-score)
        if u > 1:
            c = F.pad(c, [p for n in reversed(c.shape[2:]) for p in (0, -n % u)], mode="replicate")
        if m > 1:
            c = F.pad(c, [p for n in reversed(c.shape[2:]) for p in (0, -n % m)], value=0.0)
        hu = c.float() * 2000.0 - 1000.0
        return (hu - st[0]) / st[1] if st is not None and encoder == "mednet" else norm(hu)
    return f


def body_stats(v):  # mean and std (HU) of the voxels above -500 HU of a stored volume (Merlin window, uint16)
    hu = v[::2, ::2, ::2].astype(np.float32) / 65535.0 * 2000.0 - 1000.0
    p = hu[hu > -500]
    return float(p.mean()), float(p.std())


def volume(store, n):
    v = np.load(os.path.join(store, n + ".npy"))
    if v.dtype == np.int16:  # full volume in HU -> the Merlin window (0 to 1), as the pooled stores
        return ((torch.from_numpy(v).float().clamp(-1000, 1000) + 1000) / 2000)[None, None]
    return torch.from_numpy(v.astype(np.float32) / 65535.0)[None, None]


def main():
    ap = argparse.ArgumentParser()
    for k in ["store", "model_dir", "list", "dev_list", "cfg", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--door", default="5")
    ap.add_argument("--k", type=float, default=4, help="enlargement of the coarse volume for the target read")
    ap.add_argument("--probe", default="28,88,88", help="coarse volume for the cost and shape check")
    ap.add_argument("--w_door", type=float, default=0.5)
    ap.add_argument("--w_map", type=float, default=1.0)
    ap.add_argument("--w_tok", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=12000, help="volumes seen by every process")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--crop", default="28,64,64")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--floor", type=float, default=0.1, help="smallest channel spread, as a share of the median spread")
    ap.add_argument("--scale", type=float, default=256.0, help="fixed loss scale of the half-precision backward pass")
    ap.add_argument("--rel", type=int, default=1, help="1: every loss is the unexplained share of its target")
    ap.add_argument("--warm", type=float, default=0.0, help="share of the steps that train the direct target alone")
    ap.add_argument("--cap", type=int, default=0, help="train on the first CAP scans of the list only")
    ap.add_argument("--sharp", default="", help="folder of full volumes: the target read sees these instead of the enlarged coarse volume")
    ap.add_argument("--sharp_list", default="", help="train only on scans of this folder (same scans for both targets)")
    ap.add_argument("--pool", default="", help="pooling of the stored coarse volumes, 6 or 2x3 (needed with --sharp)")
    ap.add_argument("--noaug", action="store_true")
    ap.add_argument("--whole", type=int, default=0, help="1: every step sees the whole scan as at test time instead of a crop (flips and intensity changes stay)")
    ap.add_argument("--aug_after", type=int, default=0, help="1: intensity changes of the coarse crop after the encoder's own window, as for the sharp crop")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synth", type=int, default=0, help="1: procedural pseudo-CT volumes, 2: procedural chest phantoms; never a scan")
    ap.add_argument("--spacing", default="4.5,1.5,1.5", help="voxel size (mm) of the target grid, for --synth")
    ap.add_argument("--via", default="", help="merlin: the store holds the Merlin window; the entry sees the coarse volume in HU with this encoder's own preprocessing")
    ap.add_argument("--mix", type=float, default=0, help="real scans: each crop is replaced by a procedural one (as --synth 1) with this probability")
    ap.add_argument("--synth_matched", action="store_true", help="with --synth: the target read sees the enlarged coarse phantom, not the sharp one")
    ap.add_argument("--restore", type=int, default=0, help="1: rival that repairs the output of the frozen encoder's own read of the coarse volume (lat.restore)")
    ap.add_argument("--sharpen", default="", help="rival that sharpens the enlarged volume in front of the whole frozen encoder (lat.sharpen): one width:hidden:blocks per step up to the working grid")
    ap.add_argument("--mem_frac", type=float, default=0, help="cap this process's share of the GPU memory (shared GPUs)")
    ap.add_argument("--guide", type=int, default=0, help="1: the entry also sees the level maps of the frozen encoder's own read of the coarse volume")
    a = ap.parse_args()
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    os.makedirs(a.out, exist_ok=True)
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.manual_seed(a.seed)
    _, net, C = ENCODERS[a.encoder][0](a.model_dir)
    if a.encoder in UNETS:
        from lat.store_reads import slab_convs
        slab_convs(net)
    sp = Split(a.encoder, net, a.door)
    fold = [s / a.k / 2 ** (len(parse(a.cfg)) - 1) for s in sp.stride]  # what the halvings inside the entry leave over
    assert all(f >= 1 and f == int(f) for f in fold), fold
    fold = tuple(int(f) for f in fold)
    if a.restore or a.guide:
        from lat.restore import Restorer
        entry = Restorer(a.encoder, net, sp.C, parse(a.cfg), fold=fold).cuda()
    elif a.sharpen:
        from lat.sharpen import Sharpener
        entry = Sharpener(sp, parse(a.cfg), fold, a.k, parse(a.sharpen)).cuda()
    else:
        entry = Entry(sp.C, parse(a.cfg), fold=fold).cuda()
    names = [l.split()[0] for l in open(a.list)] if not a.synth else []
    names = [n for n in names if os.path.exists(os.path.join(a.store, n + ".npy"))]
    names = [n for n in names if not a.sharp_list or os.path.exists(os.path.join(a.sharp_list, n + ".npy"))][:a.cap or None]
    dev = [l.split()[0] for l in open(a.dev_list)][:100]
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)

    def target(x):  # skipped stages, then deep stages, on the volume that the target read sees
        with torch.no_grad(), amp():
            h = sp.skipped(x.half())
            return h.float(), sp.deep(h).float()

    pool, norm = [int(v) for v in (a.pool.split("x") * 3)[:3]] if a.pool else None, ENCODERS[a.encoder][1]
    conv = coarse_input(a.encoder, a.via, a.k)
    pool = [pool[0], pool[1], pool[1]] if pool and "x" in a.pool else pool

    def seen(c, n, sl=None, flips=(), gain=1.0, shift=0.0):  # matched: the coarse volume enlarged. sharp: the stored volume on the same grid
        if a.synth:
            return n
        if not a.sharp:
            return enlarge(c, a.k)
        v = np.load(os.path.join(a.sharp, n + ".npy"), mmap_mode="r")
        if sl is not None:
            v = v[tuple(slice(q.start * f, q.stop * f) for q, f in zip(sl, pool))]
        v = norm(torch.from_numpy(np.array(v)).cuda().float())[None, None]
        full = [m * f for m, f in zip(c.shape[2:], pool)]
        v = F.pad(v, [t for m, f in zip(reversed(v.shape[2:]), reversed(full)) for t in (0, f - m)], mode="replicate")
        v = F.interpolate(v, size=tuple(int(round(m * a.k)) for m in c.shape[2:]), mode="area")
        if flips:
            v = v.flip([2 + f for f in flips])
        return (v * gain + shift).clamp(0, 1)
    whole = lambda n: seen(conv(volume(a.store, n).cuda()), n)
    if a.synth or a.mix:  # data-free: a sharp procedural volume on the target grid, and its pooled copy as the coarse input
        from lat.synth import pseudo_chest, pseudo_ct
        pseudo_ct = pseudo_chest if a.synth == 2 else pseudo_ct
        sp_mm = [float(v) for v in a.spacing.split(",")]
        cz = [int(v) for v in a.crop.split(",")]
        ki = int(round(a.k))

        def synth(i, shape=None):
            hu = pseudo_ct([q * ki for q in (shape or cz)], sp_mm, 10 ** 7 * (a.seed + 1) + i)[None, None]
            if a.via:  # pooled in the Merlin window, as the stored scans
                return conv(F.avg_pool3d(ENCODERS["merlin"][1](hu), ki)), norm(hu)
            s_ = norm(hu).clamp(0, 1)
            return F.avg_pool3d(s_, ki), s_
    if a.synth:
        whole = lambda n: enlarge(synth(-1 - n, [24, 88, 88])[0], a.k) if a.synth_matched else synth(-1 - n, [24, 88, 88])[1]
        names = list(range(64))
        dev = list(range(10 ** 6, 10 ** 6 + 32))
    with torch.no_grad():  # channel statistics at the door and of the last map
        s = [[0, 0, 0], [0, 0, 0]]
        for n in names[:64]:
            for q, h in zip(s, target(whole(n))):
                q[0] += h.double().sum((0, 2, 3, 4))
                q[1] += (h.double() ** 2).sum((0, 2, 3, 4))
                q[2] += h[0, 0].numel()
        low = lambda v: v.clamp_min(a.floor * v.median())  # channels that are almost always zero must not dominate
        (dm, dv), (fm_, fv) = [(q[0] / q[2], (q[1] / q[2] - (q[0] / q[2]) ** 2).clamp_min(1e-8).sqrt()) for q in s]
        small = [(v < a.floor * v.median()).float().mean().item() for v in (dv, fv)]
        dv, fv = low(dv), low(fv)
        entry.mu[:], entry.sd[:] = dm.view(1, -1, 1, 1, 1).float(), dv.view(1, -1, 1, 1, 1).float()
        fm_, fv = fm_.view(1, -1, 1, 1, 1).float(), fv.view(1, -1, 1, 1, 1).float()
        ref = torch.stack([tokens(target(whole(n))[1]) for n in dev])  # (N,145,C)
        tm, ts = ref.mean(0), ref.std(0)
        small.append((ts < a.floor * ts.median()).float().mean().item())
        ts = low(ts).clamp_min(1e-4)
        if a.restore or a.guide:
            entry.calibrate(sp.inp(conv(volume(a.store, n).cuda())) for n in names[:64])
    if rank == 0:
        z = torch.randn(1, 1, *map(int, a.probe.split(",")), device="cuda")
        with torch.no_grad(), amp():
            hz = entry(sp.inp(z))
            assert hz.shape == sp.skipped(enlarge(z, a.k)).shape, (hz.shape, sp.skipped(enlarge(z, a.k)).shape)
            cost = {"entry": gflops(entry, sp.inp(z)), "deep": gflops(sp.deep, hz), "target": gflops(lambda t: sp.deep(sp.skipped(t)), enlarge(z, a.k))}
        print(len(names), "volumes", sum(p.numel() for p in entry.parameters()), "weights", json.dumps(cost), "share of channels at the floor", np.round(small, 4).tolist(), flush=True)

    @torch.no_grad()
    def evaluate():
        if a.synth:
            return float("nan")
        entry.eval()
        with amp():
            t = torch.stack([tokens(sp.deep(entry.raw(entry(sp.inp(conv(volume(a.store, n).cuda()))))).float()) for n in dev])
        entry.train()
        return (((t - ref) / ts) ** 2).mean().item()
    if ddp:
        for p in entry.parameters():
            dist.broadcast(p.data, 0)
    opt = torch.optim.AdamW(entry.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = a.steps // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / N))))
    rng = np.random.default_rng(1000 * a.seed + rank)
    crop = [int(v) for v in a.crop.split(",")]
    from concurrent.futures import ThreadPoolExecutor
    ex, scale, agg, bad, t0, log = ThreadPoolExecutor(3), a.scale, [], 0, time.time(), []

    def sample(i):
        r = np.random.default_rng([a.seed, rank, i])
        n = names[r.integers(len(names))]
        v, crops, flips = np.load(os.path.join(a.store, n + ".npy"), mmap_mode="r"), None, []
        full = v
        if not a.noaug:
            sl = []
            for m, s in zip(v.shape, crop):
                s = m // 4 * 4 if a.whole and a.encoder in UNETS else m if a.whole else min(s, m) // 4 * 4 if min(s, m) >= 4 else m
                o = int(r.integers(0, m - s + 1))
                sl.append(slice(o, o + s))
            v, crops = v[tuple(sl)], sl
            for ax in range(3):
                if r.random() < 0.5:
                    v = np.flip(v, ax)
                    flips.append(ax)
        c = torch.from_numpy(v.astype(np.float32) / 65535.0)[None, None].pin_memory()
        g, b = (1.0, 0.0) if a.noaug else (float(r.uniform(0.92, 1.08)), float(r.uniform(-0.02, 0.02)))
        return c if a.aug_after else (c * g + b).clamp(0, 1), (n, crops, flips, g, b), (body_stats(np.asarray(full)) if a.via else None)
    fut = [ex.submit(sample, i) for i in range(6)] if not a.synth else []
    mixr, sharp_ = np.random.default_rng([a.seed, rank, 99]), None
    for i in range(a.steps):
        if a.synth:
            c, sharp = synth(i * world + rank)  # W processes with --accum 1 see the same volumes as one with --accum W
            how = (enlarge(c, a.k) if a.synth_matched else sharp,)
        else:
            c, how, st = fut.pop(0).result()
            c = conv(c.cuda(non_blocking=True), st)
            c = (c * how[3] + how[4]).clamp(0, 1) if a.aug_after else c
            fut.append(ex.submit(sample, i + 6))
            if a.mix and mixr.random() < a.mix:
                c, sharp_ = synth(i)
                how = None
        warm = i < a.warm * a.steps  # first the direct target alone, then also what the deep stages make of it
        hd, fd = target(seen(c, *how) if how is not None else sharp_)
        with amp(), torch.set_grad_enabled(True):
            z = entry(sp.inp(c))
            fm = sp.deep(entry.raw(z.detach() if warm else z))
        z, fm = z.float(), fm.float()
        pairs = [(z, (hd - entry.mu) / entry.sd), ((fm - fm_) / fv, (fd - fm_) / fv), ((tokens(fm) - tm) / ts, (tokens(fd) - tm) / ts)]
        l1, l2, l3 = [share(p, t) if a.rel else F.mse_loss(p, t) for p, t in pairs]
        ((a.w_door * l1 + (0 if warm else 1) * (a.w_map * l2 + a.w_tok * l3)) * scale / a.accum).backward()
        agg.append((l1.item(), l2.item(), l3.item()))
        if (i + 1) % a.accum == 0:
            for p in entry.parameters():
                if ddp:
                    dist.all_reduce(p.grad)
                p.grad /= scale * world
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(entry.parameters(), 1.0)):
                opt.step()
            else:
                bad += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
        if rank == 0 and ((i + 1) % 1000 == 0 or i + 1 == a.steps):
            m = np.mean(agg, 0)
            agg = []
            log.append({"step": i + 1, "door": m[0], "map": m[1], "tok": m[2], "dev_tok": evaluate(), "bad": bad, "time": round(time.time() - t0)})
            print(json.dumps(log[-1]), flush=True)
            torch.save({"state": entry.state_dict(), "C": sp.C, "cfg": a.cfg, "fold": fold, "args": vars(a), "cost": cost, "log": log}, os.path.join(a.out, "last.pt"))
            json.dump({"args": vars(a), "cost": cost, "log": log}, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
