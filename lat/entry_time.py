"""Measured time and peak memory of one read: full volume on the GPU -> tokens, half precision, batch 1 or more."""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from lat.door import Split, gflops
from lat.encoders import ENCODERS
from lat.enter import enlarge, load_entry
from lat.fold import tokens
from lat.grid_reads import regrid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--shape", default="112,352,352")
    ap.add_argument("--reads", default="1:1,2:2,3:3")
    ap.add_argument("--entries", default="", help="NAME=RUN/last.pt@POOL, POOL = 6 or 2x3")
    ap.add_argument("--rep", type=int, default=15)
    ap.add_argument("--batch", default="1", help="batch sizes; time and memory are given per batch, ms_scan per scan")
    a = ap.parse_args()
    fwd, net, _ = ENCODERS[a.encoder][0](a.model_dir)
    v = torch.rand(1, 1, *map(int, a.shape.split(",")), device="cuda")
    num = lambda t: tuple(map(float, t.split("x"))) if "x" in t else int(t) if "." not in t else float(t)
    todo = {}
    for r in a.reads.split(","):
        d, g = map(num, r.split(":"))
        todo["read " + r] = lambda v, d=d, g=g: fwd(regrid(v, d, g))
    for e in filter(None, a.entries.split(",")):
        n, p = e.split("=")
        p, d = p.split("@")
        d = [int(k) for k in d.split("x")]
        m, ck = load_entry(p, net)
        sp = Split(a.encoder, net, ck["args"]["door"])
        todo["entry " + n] = lambda v, m=m, sp=sp, d=(d[0], d[-1], d[-1]): sp.deep(m.raw(m(sp.inp(F.avg_pool3d(v, d, ceil_mode=True)))))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for n, f in todo.items():
            ops = gflops(f, v)
            for B in map(int, a.batch.split(",")):
                x = v.expand(B, -1, -1, -1, -1).contiguous() if B > 1 else v
                q = tokens if B == 1 else lambda h: [tokens(h[i:i + 1]) for i in range(B)]
                try:
                    for _ in range(4):
                        q(f(x))
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    base, T = torch.cuda.memory_allocated(), []
                    for _ in range(a.rep):
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        q(f(x))
                        torch.cuda.synchronize()
                        T.append(1000 * (time.perf_counter() - t))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(json.dumps({"read": n, "batch": B, "oom": True}), flush=True)
                    break
                print(json.dumps({"read": n, "batch": B, "gflop": round(ops, 1), "ms": round(float(np.median(T)), 2), "ms_scan": round(float(np.median(T)) / B, 2), "iqr": np.round(np.percentile(T, [25, 75]), 2).tolist(), "peak_MB": round((torch.cuda.max_memory_allocated() - base) / 2 ** 20)}), flush=True)


if __name__ == "__main__":
    main()
