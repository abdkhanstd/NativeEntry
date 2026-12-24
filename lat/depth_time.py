"""Operations, time and peak memory of every handover depth of lat.ladder and of the encoder's own reads. The reads take turns, so that
the load of other jobs on a shared GPU falls on all of them alike. NAME=RUN/last.pt@DEPTH@POOL, NAME=RUN/last.pt@POOL for one depth."""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from lat.door import Split, gflops
from lat.encoders import ENCODERS
from lat.enter import coarse_input, load_entry
from lat.fold import tokens
from lat.grid_reads import regrid
from lat.ladder import load_at


def main():
    ap = argparse.ArgumentParser()
    for k in ("encoder", "model_dir", "entries", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--shape", default="112,352,352")
    ap.add_argument("--reads", default="1:1,2:2")
    ap.add_argument("--rounds", type=int, default=40)
    a = ap.parse_args()
    fwd, net, _ = ENCODERS[a.encoder][0](a.model_dir)
    v = torch.rand(1, 1, *map(int, a.shape.split(",")), device="cuda")
    num = lambda t: tuple(map(float, t.split("x"))) if "x" in t else int(t) if "." not in t else float(t)
    todo = {}
    for r in a.reads.split(","):
        d, g = map(num, r.split(":"))
        if isinstance(g, tuple):  # slice x plane, area average as in lat.store_reads
            todo["read " + r] = lambda v, g=(g[0], g[-1], g[-1]): fwd(F.interpolate(v, size=[round(n / k) for n, k in zip(v.shape[2:], g)], mode="area"))
        else:
            todo["read " + r] = lambda v, d=d, g=g: fwd(regrid(v, d, g))
    for e in a.entries.split(","):
        n, p = e.split("=")
        p, *q, d = p.split("@")
        d = [int(k) for k in d.split("x")]
        if q:
            m, sp, ck = load_at(p, q[0], net)
        else:
            m, ck = load_entry(p, net)
            sp = Split(a.encoder, net, ck["args"]["door"])
        cv = coarse_input(a.encoder, ck["args"].get("via", ""), ck["args"]["k"])
        todo[n] = lambda v, m=m, sp=sp, cv=cv, d=(d[0], d[-1], d[-1]): sp.deep(m.raw(m(sp.inp(cv(F.avg_pool3d(v, d, ceil_mode=True))))))
    T, O = {n: [] for n in todo}, {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for n, f in todo.items():
            ops = gflops(f, v)
            tokens(f(v))
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            tokens(f(v))
            O[n] = {"gflop": round(ops, 1), "mb": round((torch.cuda.max_memory_allocated() - base) / 2 ** 20)}
        for _ in range(a.rounds):
            for n, f in todo.items():
                torch.cuda.synchronize()
                t = time.perf_counter()
                tokens(f(v))
                torch.cuda.synchronize()
                T[n].append(1000 * (time.perf_counter() - t))
    for n in todo:
        O[n].update(ms=round(float(np.median(T[n])), 1), ms_min=round(min(T[n]), 1), iqr=np.round(np.percentile(T[n], [25, 75]), 1).tolist())
        print(n, json.dumps(O[n]), flush=True)
    json.dump({"shape": a.shape, "rounds": a.rounds, "gpu": torch.cuda.get_device_name(0), "reads": O}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
