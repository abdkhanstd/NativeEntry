"""For volumes that arrive as a tar stream (or from a folder of int16 arrays with --vol): keep the pooled volumes of both
encoders and the tokens of reads that need the stored volume (pooled by 2, written back on the original grid)."""
import argparse
import concurrent.futures as cf
import os
import time

import numpy as np
import torch

from lat.encoders import ENCODERS
from lat.fold import tokens
from lat.grid_reads import regrid
from lat.pool_store import pooled
from lat.stream_extract import jobs


def from_folder(ex, vol, skip):
    for f in sorted(os.listdir(vol)):
        if not skip(f[:-4]):
            yield f[:-4], torch.from_numpy(np.load(os.path.join(vol, f)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="ctfm=DIR,merlin=DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vol", default="")
    ap.add_argument("--factors", default="4,6,8")
    ap.add_argument("--only", default="", help="encoder_dFACTOR,...: store these pooled volumes and nothing else")
    ap.add_argument("--tok", default="", help="encoder:d:g, store only the tokens of this read of the stored volumes")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    enc = {k: ENCODERS[k][0](p)[0] for k, p in (m.split("=") for m in a.models.split(","))}
    fac = [int(v) for v in a.factors.split(",")]
    if a.tok:  # tokens of reads of the stored volumes, and with --only also their pooled volumes
        num = lambda t: tuple(map(float, t.split("x"))) if "x" in t else int(t) if "." not in t else float(t)
        R = [(q.split(":")[0], *map(num, q.split(":")[1:]), os.path.join(a.out, "{}_d{}g{}".format(*q.split(":")))) for q in a.tok.split(",")]
        only = [s.split("_d") for s in a.only.split(",") if s]
        for d in [q[3] for q in R] + [os.path.join(a.out, s) for s in a.only.split(",") if s]:
            os.makedirs(d, exist_ok=True)
        skip = lambda s: os.path.exists(os.path.join(R[-1][3], s + ".npy"))
        n, miss = 0, []
        with cf.ThreadPoolExecutor(a.workers) as ex, torch.no_grad():
            for name, hu in (from_folder(ex, a.vol, skip) if a.vol else jobs(ex, 2 * a.workers, skip)):
                hu = hu.cuda().float().round().clamp(-1024, 3071)
                for e, d in only:
                    np.save(os.path.join(a.out, f"{e}_d{d}", name + ".npy"), pooled(hu, e, d))
                for e, d, g, out in R:
                    x = regrid(ENCODERS[e][1](hu)[None, None], d, g)
                    for attempt in range(6):
                        try:
                            with torch.autocast("cuda", dtype=torch.float16):
                                t = tokens(enc[e](x).float())
                            break
                        except torch.cuda.OutOfMemoryError:
                            t = None
                            torch.cuda.empty_cache()
                            time.sleep(10)
                    if t is None:
                        miss.append((name, e, d, g))
                        continue
                    if not torch.isfinite(t).all():
                        raise RuntimeError(f"non-finite tokens {name} {e}")
                    np.save(os.path.join(out, name + ".npy"), t.half().cpu().numpy())
                n += 1
        print("DONE", n, "missing", miss, flush=True)
        return
    if a.only:
        spec = [s.split("_d") for s in a.only.split(",")]
        for s in a.only.split(","):
            os.makedirs(os.path.join(a.out, s), exist_ok=True)
        skip = lambda s: os.path.exists(os.path.join(a.out, a.only.split(",")[-1], s + ".npy"))
        with cf.ThreadPoolExecutor(a.workers) as ex, torch.no_grad():
            n = 0
            for name, hu in (from_folder(ex, a.vol, skip) if a.vol else jobs(ex, 2 * a.workers, skip)):
                hu = hu.cuda().float().round().clamp(-1024, 3071)
                for e, d in spec:
                    np.save(os.path.join(a.out, f"{e}_d{d}", name + ".npy"), pooled(hu, e, d))
                n += 1
        print("DONE", n, flush=True)
        return
    for e in enc:
        for d in [f"{e}_d{v}" for v in fac] + [f"{e}_d2g1"]:
            os.makedirs(os.path.join(a.out, d), exist_ok=True)
    last = os.path.join(a.out, f"{list(enc)[-1]}_d2g1")
    skip = lambda s: os.path.exists(os.path.join(last, s + ".npy"))
    t0, n = time.time(), 0
    with cf.ThreadPoolExecutor(a.workers) as ex, torch.no_grad():
        for name, hu in (from_folder(ex, a.vol, skip) if a.vol else jobs(ex, 2 * a.workers, skip)):
            hu = hu.cuda().float().round().clamp(-1024, 3071)
            for e, fwd in enc.items():
                for d in fac:
                    np.save(os.path.join(a.out, f"{e}_d{d}", name + ".npy"), pooled(hu, e, d))
                for attempt in range(6):  # shared GPU: wait for memory, then try again
                    try:
                        with torch.autocast("cuda", dtype=torch.float16):
                            fm = fwd(regrid(ENCODERS[e][1](hu)[None, None], 2, 1))
                        break
                    except torch.cuda.OutOfMemoryError:
                        print("no memory", name, tuple(hu.shape), e, attempt, flush=True)
                        fm = None
                        torch.cuda.empty_cache()
                        time.sleep(10)
                if fm is None:
                    continue  # the pooled volumes are stored, this read is reported as missing
                t = tokens(fm.float())
                if not torch.isfinite(t).all():
                    raise RuntimeError(f"non-finite tokens {name} {e}")
                np.save(os.path.join(a.out, f"{e}_d2g1", name + ".npy"), t.half().cpu().numpy())
            n += 1
            if n % 200 == 0:
                print(n, round(time.time() - t0), flush=True)
    print("DONE", n, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
