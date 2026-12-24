"""Time and peak memory of the reads of lat.seg, from the volume on the GPU to the logits at the output spacing."""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from lat.seg import Seg, build, lean, load_net, pool, through

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="256,256,256")
ap.add_argument("--entries", default="")
ap.add_argument("--model", default="../models/wbs")
ap.add_argument("--masks", default="", help="models trained with masks: name=folder:pooling factor")
ap.add_argument("--out", default="")
ap.add_argument("--rounds", type=int, default=40)
ap.add_argument("--lean", type=int, default=1)
a = ap.parse_args()
net = load_net(a.model)
S = Seg(net, 3, 2)
up = lambda c, f: F.interpolate(c, scale_factor=f, mode="trilinear")
R = {"sharp:0": lambda x: S.head(S.full(x, 0), 0), "sharp:2": lambda x: S.head(S.full(x, 2), 2), "own:2:0": lambda x: S.head(S.full(pool(x, 2), 0), 0),
     "up:4:4:2": lambda x: S.head(S.full(up(pool(x, 4), 4), 2), 2), "up:4:4:0": lambda x: S.head(S.full(up(pool(x, 4), 4), 0), 0), "up:2:2:0": lambda x: S.head(S.full(up(pool(x, 2), 2), 0), 0)}
W = {}
for q in filter(None, a.entries.split(",")):
    n, p = q.split("=")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    t = ck["args"]
    T = Seg(net, t["cut"], t["outl"])
    e = build(t["kind"], T, t["cfg"], ck["C"], t["k"], t.get("fine", "")).eval()
    e.load_state_dict(ck["state"])
    e = lean(e) if a.lean else e
    W[n] = sum(v.numel() for v in e.parameters())
    R[n] = lambda x, e=e, t=t, T=T: T.head(through(t["kind"], T, e, pool(x, t["k"]))[1], T.out)
for q in filter(None, a.masks.split(",")):  # the published sliding window on the pooled volume, logits at its spacing
    from lat.seg_ts6 import load_masks
    n, p = q.split("=")
    p, k = p.rsplit(":", 1)
    P, norm = load_masks(p)
    P.network.load_state_dict(P.list_of_parameters[0])
    torch.backends.cudnn.benchmark = False  # as for all other reads
    R[n] = lambda x, P=P, norm=norm, k=int(k): P.predict_sliding_window_return_logits(norm((pool(x, k) * 3072 - 1024).float())[0].flip(2, 3)).flip(2, 3)
x = torch.rand(1, 1, *map(int, a.size.split(",")), device="cuda").half()
O, ts = {}, {r: [] for r in R}
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for r, f in R.items():  # peak memory and warm-up, one read at a time
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        for i in range(4):
            f(x)
        O[r] = {"MB": round((torch.cuda.max_memory_allocated() - base) / 2 ** 20), "weights": W.get(r)}
    for i in range(a.rounds):  # the reads take turns, so that a changing load from other jobs hits all of them alike
        for r, f in R.items():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            f(x)
            torch.cuda.synchronize(); ts[r].append(time.perf_counter() - t0)
med = lambda v: sorted(v)[len(v) // 2]
for r in R:
    v = [p / q for p, q in zip(ts[r], ts["sharp:0"])]
    O[r].update(ms=round(1000 * med(ts[r]), 1), ms_min=round(1000 * min(ts[r]), 1), share=round(med(v), 4), share_quartiles=[round(sorted(v)[len(v) * k // 4], 4) for k in (1, 3)])
    print(r, O[r], flush=True)
if a.out:
    json.dump({"size": a.size, "reads": O}, open(a.out, "w"), indent=1)
