"""Upper bound of a foveated entry (no router, no halo cost): the entry fills the cut from the coarse volume, then the exact
sharp features replace it in a share p of the cells. Cells chosen at random inside the body, by the true error of the entry
(cell by cell, or in blocks), or by a free guess (local contrast of the coarse volume). The deep stages and the existing
heads (trained on the ordinary sharp read) stay unchanged. Saves probabilities per policy and share."""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from lat.distill import infer
from lat.door import Split
from lat.encoders import ENCODERS
from lat.enter import load_entry, volume
from lat.fold import load_head, tokens


def sharp_input(path, shape, pool, k, norm):
    v = norm(torch.from_numpy(np.load(path)).cuda().float())[None, None]
    full = [m * f for m, f in zip(shape, pool)]
    v = F.pad(v, [t for m, f in zip(reversed(v.shape[2:]), reversed(full)) for t in (0, f - m)], mode="replicate")
    return F.interpolate(v, size=tuple(int(round(m * k)) for m in shape), mode="area").clamp(0, 1)


def main():
    torch.set_num_threads(3)
    ap = argparse.ArgumentParser()
    for k in ["encoder", "store", "sharp", "model_dir", "entry", "heads", "names", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--k", type=float, required=True)
    ap.add_argument("--shares", default="0.02,0.05,0.1,0.2,0.4")
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--wait", type=int, default=1200, help="seconds to wait for a volume that is still arriving")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.6)
    pool = [int(v) for v in (a.pool.split("x") * 3)[:3]]
    pool = [pool[0], pool[1], pool[1]] if "x" in a.pool else pool
    _, net, C = ENCODERS[a.encoder][0](a.model_dir)
    entry, ck = load_entry(a.entry)
    sp = Split(a.encoder, net, ck["args"]["door"])
    norm = ENCODERS[a.encoder][1]
    P, b = [float(v) for v in a.shares.split(",")], a.block
    i, n = map(int, a.part.split("/"))
    names = [l.split()[0] for l in open(a.names)][i::n]
    T, used, t0 = {}, [], time.time()
    os.makedirs(a.out, exist_ok=True)

    def finish():
        vs = {v: [load_head(os.path.join(a.heads, f"{v}_s{k}.pt"), C) for k in range(5)] for v in ("plain", "glance")}
        out = {}
        for q, t in T.items():
            x = torch.stack(t)[:, None].cuda()  # one copy for all heads
            for v, ms in vs.items():
                out[f"{v}|{q}"] = np.stack([torch.sigmoid(infer(m, x)).numpy() for m in ms]).astype(np.float32)
        np.savez(os.path.join(a.out, f"part{i}.npz"), names=np.array(used), **out)
    with torch.no_grad():
        for j, nm in enumerate(names):
            p, t1 = os.path.join(a.sharp, nm + ".npy"), time.time()
            while not os.path.exists(p) and time.time() - t1 < a.wait:
                time.sleep(3)
            if not os.path.exists(p):
                print("missing", nm, flush=True)
                continue
            c = volume(a.store, nm).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                hs = sp.skipped(sharp_input(p, c.shape[2:], pool, a.k, norm)).float()
                ci = sp.inp(c)
                he = entry.raw(entry(ci)).float()
            assert hs.shape == he.shape, (hs.shape, he.shape)
            g, N = hs.shape[2:], hs[0, 0].numel()
            err = (((hs - he) / entry.sd) ** 2).mean(1)[0]
            m1 = F.adaptive_avg_pool3d(ci.float(), g)[0, 0]
            m2 = F.adaptive_avg_pool3d(ci.float() ** 2, g)[0, 0]
            con, body = (m2 - m1 ** 2).clamp_min(0), m1 > (0.12 if a.encoder == "ctfm" else 0.15)
            gen = torch.Generator(device="cuda").manual_seed(j)
            rnd = torch.rand(g, generator=gen, device="cuda") + body.float()
            up = lambda q: F.interpolate(F.avg_pool3d(q[None, None], b, ceil_mode=True, count_include_pad=False), scale_factor=b)[0, 0][:g[0], :g[1], :g[2]]
            rank = {"rand": rnd, "err": err, "errblk": up(err) + 1e-6 * rnd, "con": con, "conblk": up(con) + 1e-9 * rnd}
            jobs = {"0": he, "1": hs}
            for q, s in rank.items():
                o = s.flatten().argsort(descending=True)
                for r in P:
                    m = torch.zeros(N, device="cuda")
                    m[o[:max(1, round(r * N))]] = 1
                    jobs[f"{q}@{r:g}"] = torch.where(m.view(1, 1, *g) > 0, hs, he)
            for q, h in jobs.items():
                with torch.autocast("cuda", dtype=torch.float16):
                    fm = sp.deep(h.half())
                T.setdefault(q, []).append(tokens(fm.float()).half().cpu())
            used.append(nm)
            if (j + 1) % 50 == 0:
                print(j + 1, round(time.time() - t0), "cells", tuple(g), "body", round(float(body.float().mean()), 3), flush=True)
        finish()
    print("DONE", len(used), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
