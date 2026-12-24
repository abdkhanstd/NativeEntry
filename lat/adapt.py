"""Rival: the encoder is not kept frozen. A copy of it reads the coarse volume and is trained without labels to give the
tokens of the encoder's read at its native scale (same targets and augmentation as lat.enter)."""
import argparse
import copy
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from lat.encoders import ENCODERS
from lat.enter import enlarge, share, volume
from lat.fold import tokens


def forward(name, net, x):  # trainable forward of the copy
    if name == "ctfm":
        x = net.conv_init(x)
        for i, lv in enumerate(net.layers):
            x = lv["blocks"](x)
            x = lv["downsample"](x) if i < len(net.layers) - 1 else x
        return x
    return net(x.flip(3, 4).transpose(3, 4)).transpose(3, 4).flip(3, 4)


def main():
    ap = argparse.ArgumentParser()
    for k in ["store", "model_dir", "list", "dev_list", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--k", type=float, default=4)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--crop", default="", help="train on random crops of the coarse volume, as lat.enter does")
    ap.add_argument("--mem", type=float, default=0.95, help="share of the GPU memory this process may use")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tokens_for", default="", help="after training: scans whose tokens are written to OUT/tok")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    fwd, net, _ = ENCODERS[a.encoder][0](a.model_dir)
    stu = copy.deepcopy(net)
    for p in stu.parameters():
        p.requires_grad_(True)
    stu.eval()  # batch statistics stay those of the pretrained encoder
    names = [n for n in (l.split()[0] for l in open(a.list)) if os.path.exists(os.path.join(a.store, n + ".npy"))]
    dev = [l.split()[0] for l in open(a.dev_list)][:100]
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)

    torch.cuda.set_per_process_memory_fraction(a.mem)

    def target_map(c):
        with torch.no_grad(), amp():
            return fwd(enlarge(c, a.k)).float()
    target = lambda c: tokens(target_map(c))
    with torch.no_grad():
        ref = torch.stack([target(volume(a.store, n).cuda()) for n in names[:200]])
        tm, ts = ref.mean(0), ref.std(0)
        ts = ts.clamp_min(0.1 * ts.median())
        s0, s1, s2 = 0, 0, 0  # channel statistics of the last map
        for n in names[:64]:
            h = target_map(volume(a.store, n).cuda()).double()
            s0, s1, s2 = s0 + h[0, 0].numel(), s1 + h.sum((0, 2, 3, 4)), s2 + (h ** 2).sum((0, 2, 3, 4))
        mm = (s1 / s0).float().view(1, -1, 1, 1, 1)
        ms = (s2 / s0 - (s1 / s0) ** 2).clamp_min(1e-8).sqrt().float()
        ms = ms.clamp_min(0.1 * ms.median()).view(1, -1, 1, 1, 1)
        rd = torch.stack([target(volume(a.store, n).cuda()) for n in dev])

    @torch.no_grad()
    def ev():
        with amp():
            t = torch.stack([tokens(forward(a.encoder, stu, volume(a.store, n).cuda()).float()) for n in dev])
        return (((t - rd) / ts) ** 2).mean().item()
    opt = torch.optim.AdamW(stu.parameters(), lr=a.lr, weight_decay=0.01)
    N = a.steps // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / N))))
    sc = torch.amp.GradScaler("cuda", init_scale=256.0)
    print(len(names), "volumes, start", ev(), flush=True)

    def sample(i):
        r = np.random.default_rng([0, i])
        v = np.load(os.path.join(a.store, names[r.integers(len(names))] + ".npy"))
        if a.crop:
            sl = []
            for n, q in zip(v.shape, map(int, a.crop.split(","))):
                q = min(q, n) // 4 * 4 if min(q, n) >= 4 else n
                o = int(r.integers(0, n - q + 1))
                sl.append(slice(o, o + q))
            v = v[tuple(sl)]
        for ax in range(3):
            if r.random() < 0.5:
                v = np.flip(v, ax)
        c = torch.from_numpy(v.astype(np.float32) / 65535.0)[None, None].pin_memory()
        return (c * float(r.uniform(0.92, 1.08)) + float(r.uniform(-0.02, 0.02))).clamp(0, 1)
    ex, t0, agg, log = ThreadPoolExecutor(3), time.time(), [], []
    fut = [ex.submit(sample, i) for i in range(6)]
    for i in range(a.steps):
        c = fut.pop(0).result().cuda(non_blocking=True)
        fut.append(ex.submit(sample, i + 6))
        T = target_map(c)
        with amp():
            fm = forward(a.encoder, stu, c)
        fm = fm.float()
        l_tok = share((tokens(fm) - tm) / ts, (tokens(T) - tm) / ts)
        P = F.adaptive_avg_pool3d(T, fm.shape[2:])  # the map of the copy is k times coarser than the target map
        loss = l_tok + share((fm - mm) / ms, (P - mm) / ms)
        sc.scale(loss / a.accum).backward()
        agg.append(l_tok.item())
        if (i + 1) % a.accum == 0:
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(stu.parameters(), 1.0)
            sc.step(opt)
            sc.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if (i + 1) % 2000 == 0:
            log.append({"step": i + 1, "tok": float(np.mean(agg)), "dev_tok": ev(), "time": round(time.time() - t0)})
            agg = []
            print(json.dumps(log[-1]), flush=True)
            json.dump(log, open(os.path.join(a.out, "log.json"), "w"))
    torch.save({"state": {k: v.half() if v.is_floating_point() else v for k, v in stu.state_dict().items()}, "args": vars(a)}, os.path.join(a.out, "last.pt"))
    if a.tokens_for:
        os.makedirs(os.path.join(a.out, "tok"), exist_ok=True)
        with torch.no_grad():
            for n in (l.split()[0] for l in open(a.tokens_for)):
                with amp():
                    t = tokens(forward(a.encoder, stu, volume(a.store, n).cuda()).float())
                np.save(os.path.join(a.out, "tok", n + ".npy"), t.half().cpu().numpy())
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
