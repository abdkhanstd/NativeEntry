"""Label-free scale score from the encoder itself: its batch normalisation layers keep the mean and variance of every
channel over the pretraining volumes. A read whose activations have other means and variances reaches the encoder at a scale
it was not trained on. No labels, no heads, no pretraining data.
Score of a read: squared Hellinger distance between N(mu, var) of the read and N(running_mean, running_var), averaged over
the channels of a layer and then over the layers. Also printed: the median Kullback-Leibler divergence.
--reads d:g,... on --store (pooled by --d0, isotropic, or e.g. 2x3 with --reads as enlargement factors)."""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from lat.encoders import ENCODERS
from lat.enter import volume


def main():
    torch.set_num_threads(3)
    ap = argparse.ArgumentParser()
    for k in ["store", "model_dir", "names", "out", "reads"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--d0", type=float, default=4)
    ap.add_argument("--via", default="")
    ap.add_argument("--raw", action="store_true", help="the store holds the original scans (int16 HU, 3 x 1 x 1 mm): every grid is made from the sharp scan by area averaging (linear interpolation where the grid is finer), d is ignored")
    ap.add_argument("--crop", action="store_true", help="with --raw: crop every scan to the bounding box of the body (largest rows, columns with more than 5 percent of voxels above -300 HU)")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--mem_frac", type=float, default=0.6)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    fwd, net, _ = ENCODERS[a.encoder][0](a.model_dir)
    nr = ENCODERS[a.encoder][1]
    if a.via == "merlin":
        f0, nm = fwd, ENCODERS[a.encoder][1]
        fwd = lambda x: f0(nm(x.float() * 2000.0 - 1000.0))
    L = [(n, m) for n, m in net.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    acc = {}

    def hook(i):
        def f(m, inp):
            x = inp[0][0].flatten(1)
            s = [0, 0]
            for q in x.split(max(1, 2 ** 28 // x.shape[1])):  # few channels at a time
                q = q.float()
                v, u = torch.var_mean(q, 1, correction=0)
                s = [(u if isinstance(s[0], int) else torch.cat([s[0], u])), (v if isinstance(s[1], int) else torch.cat([s[1], v]))]
            acc.setdefault(i, []).append((s[0].cpu().double(), s[1].cpu().double()))
        return f
    for i, (_, m) in enumerate(L):
        m.register_forward_pre_hook(hook(i))
    names = [l.split()[0] for l in open(a.names)]
    names = [n for n in names if os.path.exists(os.path.join(a.store, n + ".npy"))][:a.n]
    res = {}
    for r in a.reads.split(","):
        d, g = r.split(":")  # grid g or "slice x plane"
        d, g = float(d), [float(v) for v in (g.split("x") * 3)[:3]]
        g = [g[0], g[1], g[1]] if "x" in r else g
        acc.clear()
        ok = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for n in names:
                if a.raw:
                    v = np.load(os.path.join(a.store, n + ".npy"))
                    if a.crop:
                        b = v > -300
                        for ax in (1, 2):
                            w = np.where(b.mean(tuple(t for t in range(3) if t != ax)) > 0.05)[0]
                            v = np.take(v, np.arange(w[0], w[-1] + 1), ax)
                    c = nr(torch.from_numpy(np.ascontiguousarray(v)).cuda().float())[None, None]
                else:
                    c = volume(a.store, n).cuda()
                q = round(d / a.d0)
                try:
                    x = F.avg_pool3d(c, q, ceil_mode=True) if q > 1 else c
                    if a.raw:
                        lo = F.interpolate(x, size=[max(1, round(t / max(v, 1))) for t, v in zip(x.shape[2:], g)], mode="area")
                        fwd(lo if min(g) >= 1 else F.interpolate(lo, scale_factor=[1 / min(v, 1) for v in g], mode="trilinear", recompute_scale_factor=False))
                        ok += 1
                        continue
                    fwd(F.interpolate(x, scale_factor=[d / v for v in g], mode="trilinear", recompute_scale_factor=False))
                    ok += 1
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    k = min(len(v) for v in acc.values()) if len(acc) == len(L) else 0
                    for v in acc.values():
                        del v[max(k, ok):]
        H, K = [], []
        for i, (_, m) in enumerate(L):
            u = torch.stack([v[0] for v in acc[i]])
            v = torch.stack([v[1] for v in acc[i]])
            mu, var = u.mean(0), v.mean(0) + u.var(0, correction=0)
            rm, rv = m.running_mean.cpu().double(), m.running_var.cpu().double()
            ss = var + rv + 1e-12
            H.append(float((1 - (2 * (var * rv).sqrt() / ss).clamp(min=0).sqrt() * torch.exp(-(mu - rm) ** 2 / (4 * ss))).mean()))
            K.append(float((0.5 * torch.log((rv + 1e-8) / (var + 1e-8)) + (var + (mu - rm) ** 2) / (2 * (rv + 1e-8)) - 0.5).median()))
        res[r] = {"hell": float(np.mean(H)), "kl": float(np.mean(K)), "hell_first": float(np.mean(H[:len(H) // 2])), "hell_last": float(np.mean(H[len(H) // 2:])), "layers": H, "n": ok}
        print(a.encoder, r, {k: round(v, 4) for k, v in res[r].items() if k != "layers"}, flush=True)
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
