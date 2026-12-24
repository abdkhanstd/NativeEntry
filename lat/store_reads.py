"""Tokens of reads that need only the stored coarse volumes (pooled by 4, or by --d0).
--reads d:g,... : information of factor d written on the grid of factor g. --entries NAME=RUN/last.pt,... : reads through
a trained entry (lat.enter) and the frozen deep stages. One folder per read below --out."""
import argparse
import json, math, os, zlib
import time
from collections import deque
from itertools import islice
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from lat.door import Split
from lat.encoders import ENCODERS
from lat.enter import coarse_input, enlarge, load_entry, volume
from lat.fold import tokens


def ct_noise(shape, sigma, kind, seed, dev):
    """Noise of standard deviation sigma (window units), independent per axial slice; kind r: white noise filtered by a ramp times a Hann window."""
    z = torch.randn(shape, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)
    if kind == "r":
        Y, X = shape[-2:]
        rr = (torch.fft.fftfreq(Y, device=dev)[:, None] ** 2 + torch.fft.rfftfreq(X, device=dev)[None, :] ** 2).sqrt()
        z = torch.fft.irfft2(torch.fft.rfft2(z) * rr * 0.5 * (1 + torch.cos(math.pi * rr.clamp(max=0.5) / 0.5)), s=(Y, X))
    return sigma * z / z.std()


def slab_convs(net, lim=2 ** 29):
    """Stride-1 convolutions with more than lim input or output values leave cuDNN for a slow path that needs far more memory.
    Here they run in slabs along z with the overlap of the kernel, which gives the same result."""
    def patch(m):
        whole, p, k = m.forward, m.padding[0], m.kernel_size[0]

        def fwd(x):
            n = max(x.shape[1], m.out_channels) * x.shape[0] * math.prod(x.shape[2:])
            if n < lim:
                return whole(x)
            q, D = n // (lim // 2) + 1, x.shape[2]
            x, e = F.pad(x, (0, 0, 0, 0, p, p)), [round(i * D / q) for i in range(q + 1)]
            return torch.cat([F.conv3d(x[:, :, a:b + 2 * p], m.weight, m.bias, 1, (0, *m.padding[1:])) for a, b in zip(e, e[1:]) if b > a], 2)
        assert k == 2 * p + 1 and m.padding_mode == "zeros"
        m.forward = fwd
    for m in net.modules():
        if isinstance(m, torch.nn.Conv3d) and m.stride == (1, 1, 1) and m.dilation == (1, 1, 1) and m.groups == 1:
            patch(m)


def ahead(ex, load, names, k=4):
    """(name, volume) in order with at most k volumes in memory. ex.map would load the whole list: full volumes filled the server's memory."""
    it, q = iter(names), deque()
    for n in islice(it, k):
        q.append((n, ex.submit(load, n)))
    while q:
        n, f = q.popleft()
        v = f.result()
        m = next(it, None)
        if m is not None:
            q.append((m, ex.submit(load, m)))
        yield n, v


def main():
    torch.set_num_threads(3)
    ap = argparse.ArgumentParser()
    for k in ["store", "model_dir", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--d0", type=float, default=4)
    ap.add_argument("--reads", default="")
    ap.add_argument("--entries", default="")
    ap.add_argument("--lists", default="", help="split files (first column = name), default: every stored scan")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--mem_frac", type=float, default=0, help="cap this process's share of the GPU memory (shared GPUs)")
    ap.add_argument("--via", default="", help="merlin: the store holds the Merlin window; back to HU, then this encoder's preprocessing")
    ap.add_argument("--zoom", default="", help="json of lat.lung_extent and its key (zoom or perm): every scan enlarged by its own factor; folder names get _KEY")
    ap.add_argument("--surgery", type=int, default=0, help="scale surgery, no training: the first k stride-2 downsamplings of the frozen encoder run at stride 1 (ctfm: downsampling convs of levels 0..k-1; merlin k=1: the max pool), so a grid 2^k times coarser reaches the later stages at their usual cell size")
    ap.add_argument("--noise", default="", help="extra noisy versions of every read: sigma in HU and r (ramp x Hann) or w (white), e.g. 20r,10r,40r,20w")
    ap.add_argument("--pad8", type=int, default=0, help="1: every read is padded to sides that are multiples of 8 (U-Net encoders)")
    a = ap.parse_args()
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    fwd, net, _ = ENCODERS[a.encoder][0](a.model_dir)
    if a.encoder in ("suprem", "genesis"):
        slab_convs(net)
    if a.pad8:  # sides that are multiples of 8, last slice repeated, as the entries of these encoders see them
        f8 = fwd
        fwd = lambda x: f8(F.pad(x, [t for n in reversed(x.shape[2:]) for t in (0, -n % 8)], mode="replicate"))
    if a.surgery:
        if a.encoder == "ctfm":
            for i in range(a.surgery):
                cv = [m for m in net.layers[i]["downsample"].modules() if isinstance(m, torch.nn.Conv3d)]
                assert len(cv) == 1 and cv[0].stride == (2, 2, 2), cv
                cv[0].stride = (1, 1, 1)
        elif a.encoder == "merlin" and a.surgery == 1:
            net.maxpool.stride = 1
        else:
            raise ValueError("surgery not defined for this encoder")
    if a.via == "merlin":
        f0, nm = fwd, ENCODERS[a.encoder][1]
        fwd = lambda x: f0(nm(x.float() * 2000.0 - 1000.0))
    todo, cur, own = {}, {"seed": 0, "name": ""}, {}  # own: the trained network of a read, moved with the encoder
    zf, zk = (a.zoom.split(":") + ["zoom"])[:2] if a.zoom else ("", "")
    Z = json.load(open(zf))[zk] if zf else {}
    win = {"ctfm": 3072.0, "merlin": 2000.0}.get(a.encoder)
    for r in filter(None, a.reads.split(",")):
        d, g = r.split(":")  # grid g, or slice x plane such as 1x1.5
        if d == "s":  # sharp read of grid g from full volumes (--d0 1): area average, no enlargement
            gs = [float(v) for v in (g.split("x") * 3)[:3]]
            gs = [gs[0], gs[1], gs[1]] if "x" in g else gs
            todo[f"s{g}"] = lambda c, gs=gs: fwd(F.interpolate(c, size=[round(n / v) for n, v in zip(c.shape[2:], gs)], mode="area"))
            continue
        d, gg = float(d), [float(v) for v in (g.split("x") * 3)[:3]]
        gl, g = g, gg[0] if len(set(gg)) == 1 else [gg[0], gg[1], gg[1]]
        for nz in [""] + list(filter(None, a.noise.split(","))):

            def f(c, d=d, g=g, nz=nz):
                q = round(d / a.d0)
                x = F.avg_pool3d(c, q, ceil_mode=True) if q > 1 else c
                x = F.interpolate(x, scale_factor=[d / v for v in g], mode="trilinear", recompute_scale_factor=False) if isinstance(g, list) \
                    else enlarge(x, d / g * Z.get(cur["name"], 1.0))
                if nz:
                    x = (x + ct_noise(x.shape, float(nz[:-1]) / win, nz[-1], cur["seed"], x.device)).clamp(0, 1)
                return fwd(x)
            todo[f"d{d:g}g{gl}" + (f"_n{nz}" if nz else "") + (f"_{zk}" if zf else "")] = f
    for e in filter(None, a.entries.split(",")):
        n, p = e.split("=")
        if "@" in p:  # one handover depth of a ladder
            from lat.ladder import load_at
            m, sp, ck = load_at(*p.split("@"), net)
            own[n] = m
            cv = coarse_input(a.encoder, ck["args"].get("via", ""), ck["args"]["k"])
            todo[n] = lambda c, m=m, sp=sp, cv=cv: sp.deep(m.raw(m(sp.inp(cv(c)))))
            continue
        m, ck = load_entry(p, net)
        own[n] = m
        sp = Split(a.encoder, net, ck["args"]["door"])
        cv = coarse_input(a.encoder, ck["args"].get("via", ""), ck["args"]["k"])
        todo[n] = lambda c, m=m, sp=sp, cv=cv: sp.deep(m.raw(m(sp.inp(cv(c)))))
    have = {f[:-4] for f in os.listdir(a.store)}
    names = [l.split()[0] for p in a.lists.split(",") for l in open(p)] if a.lists else sorted(have)
    k, K = map(int, a.part.split("/"))
    names = [n for n in names if n in have][k::K]
    for n in todo:
        os.makedirs(os.path.join(a.out, n), exist_ok=True)
    last = os.path.join(a.out, list(todo)[-1])
    names = [n for n in names if not os.path.exists(os.path.join(last, n + ".npy"))]
    t0, cpu = time.time(), []
    with torch.no_grad(), ThreadPoolExecutor(2) as ex:
        for n, c in ahead(ex, lambda n: volume(a.store, n), names):
            c = c.cuda()
            cur["seed"], cur["name"] = zlib.crc32(n.encode()), n
            for r, f in todo.items():
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        fm = f(c)
                except torch.cuda.OutOfMemoryError:  # read on the CPU in full precision
                    fm = None
                if fm is None:
                    torch.cuda.empty_cache()
                    both = [v for v in (net, own.get(r)) if v is not None]
                    for v in both:
                        v.cpu()
                    fm = f(c.cpu())
                    for v in both:
                        v.cuda()
                    cpu.append(f"{n}:{r}")
                    print("cpu", n, r, flush=True)
                t = tokens(fm.float())
                if not torch.isfinite(t).all():
                    raise RuntimeError(f"non-finite tokens {n} {r}")
                p = os.path.join(a.out, r, n + ".npy")
                with open(p + ".tmp", "wb") as h:  # a stopped job must not leave half a file
                    np.save(h, t.half().cpu().numpy())
                os.replace(p + ".tmp", p)
    print("done", len(names), round(time.time() - t0), "on the CPU:", len(cpu), flush=True)


if __name__ == "__main__":
    main()
