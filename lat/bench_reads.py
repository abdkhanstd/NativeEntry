"""Cost of one read of a chest CT, measured on raw test volumes at batch size one.
Per scan: disk loading (NIfTI decompression and reorientation, the same for every read), then for each read the
time from the HU volume in host memory to the head's logits: host-to-device copy, normalisation, pooling (and the
lung box for crops), encoder, token pooling and head, all on the device. The encoder time is also kept apart.
Reports median, quartiles and 95th percentile of latency, peak device memory above the loaded models (median,
95th percentile and maximum), processed voxels relative to the full-resolution scan, and encoder GFLOPs averaged
over the first 20 measured scans.
python -m lat.bench_reads --list L --root R --model_dir M --out O.json [--device cpu --threads 16 --n 10]"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import lat.extract_features as ef
from lat.data import GL_POOL
from lat.encoders import ENCODERS, count_flops
from lat.extract_reads import EXTRA, READS, lung_box

READS = {**READS, **EXTRA}
from lat.train_views import ViewFusion


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    for k in ["list", "root", "model_dir", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--reads", default="1,2,3,4,6,8,ip3,ip5,crop2,crop3")
    ap.add_argument("--encoder", default="ctfm", choices=sorted(ENCODERS))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    dev = a.device
    if a.threads:
        torch.set_num_threads(a.threads)
    loader_fn, norm_fn = ENCODERS[a.encoder]
    fwd, net, C = loader_fn(a.model_dir, device=dev)
    ef._NET = net
    if dev == "cuda":
        fwd_cnt = fwd
    else:
        fwd_cnt, _, _ = loader_fn(a.model_dir, device="cuda") if torch.cuda.is_available() else (None, None, None)
    head = ViewFusion(1, C=C, d=256).to(dev).eval()
    items = []
    for line in open(a.list):
        name, rel = line.rstrip("\n").split("\t")[:2]
        if os.path.exists(os.path.join(a.root, rel)):
            items.append((name, os.path.join(a.root, rel)))
        if len(items) == a.n + a.warmup:
            break
    ds = ef.VolDS(items)
    reads = [int(r) if r.isdigit() else r for r in a.reads.split(",")]
    res = {str(r): {"lat": [], "enc": [], "mem": [], "vox": [], "flops": []} for r in reads}
    load_t = []
    base_mem = torch.cuda.memory_allocated() if dev == "cuda" else 0
    mask = torch.ones(1, 1, dtype=torch.bool, device=dev)
    for i in range(len(ds)):
        t = time.perf_counter()
        name, hu = ds[i]
        dt_load = time.perf_counter() - t
        if hu.numel() == 0:
            continue
        if i >= a.warmup:
            load_t.append(dt_load)
        dense = int(np.prod(hu.shape))
        for r in reads:
            sync(dev)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            x = hu.to(dev, non_blocking=False)
            v = norm_fn(x).float()[None, None]
            if r == 15:  # in-plane resampling to 1.5 mm
                g = F.interpolate(v, size=(v.shape[2], round(v.shape[3] / 1.5), round(v.shape[4] / 1.5)), mode="area")
            elif r == 150:  # 1.5 along every axis
                g = F.interpolate(v, size=tuple(round(n / 1.5) for n in v.shape[2:]), mode="area")
            elif isinstance(r, int):
                g = v if r == 1 else F.avg_pool3d(v, r, ceil_mode=True)
            elif READS[r][0] == "pool":
                k = READS[r][1]
                g = F.avg_pool3d(v, k, stride=k, ceil_mode=True)
            else:
                b, _ = lung_box(x)
                g = F.avg_pool3d(v[:, :, b[0]:b[1], b[2]:b[3], b[4]:b[5]], READS[r][1], ceil_mode=True)
            gs = tuple(g.shape[-3:])
            sync(dev)
            te = time.perf_counter()
            if dev == "cuda":
                fm = ef.encode_padded(fwd, g.half())[0]
            else:
                with torch.no_grad():
                    fm = fwd(g)[0]
            sync(dev)
            enc_t = time.perf_counter() - te
            if a.encoder == "ctfm":
                m, mx = ef.pool_valid(fm, gs, ef.MAP_POOL)
            else:
                m, mx = F.adaptive_avg_pool3d(fm, ef.MAP_POOL), fm.amax(dim=(1, 2, 3))
            tok = torch.cat([F.adaptive_avg_pool3d(m[None], GL_POOL)[0].flatten(1).T, mx[None]])
            with torch.no_grad():
                head(tok[None, None].float(), mask)
            sync(dev)
            dt = time.perf_counter() - t
            if i < a.warmup:
                continue
            rr = res[str(r)]
            rr["lat"].append(dt)
            rr["enc"].append(enc_t)
            rr["mem"].append((torch.cuda.max_memory_allocated() - base_mem) / 2 ** 20 if dev == "cuda" else 0.0)
            rr["vox"].append(int(np.prod(gs)) / dense)
            if len(rr["flops"]) < 20 and fwd_cnt is not None:
                rr["flops"].append(count_flops(fwd_cnt, gs) / 1e9)
            del x, v, g, fm
        if i % 10 == 0:
            print(i, name, {k: round(float(np.median(r["lat"])), 4) for k, r in res.items() if r["lat"]}, flush=True)
    name = torch.cuda.get_device_name(0) if dev == "cuda" else f"cpu, {torch.get_num_threads()} threads"
    out = {"device": name, "n": len(load_t), "load_median_s": float(np.median(load_t)),
           "load_p95_s": float(np.percentile(load_t, 95))}
    for k, r in res.items():
        lat, mem = np.array(r["lat"]), np.array(r["mem"])
        out[k] = {"latency_median_s": float(np.median(lat)), "latency_q25_s": float(np.percentile(lat, 25)),
                  "latency_q75_s": float(np.percentile(lat, 75)), "latency_p95_s": float(np.percentile(lat, 95)),
                  "encoder_median_s": float(np.median(r["enc"])),
                  "peak_mem_mb_median": float(np.median(mem)), "peak_mem_mb_p95": float(np.percentile(mem, 95)),
                  "peak_mem_mb_max": float(np.max(mem)), "voxel_fraction_mean": float(np.mean(r["vox"])),
                  "encoder_gflops_mean": float(np.mean(r["flops"])) if r["flops"] else None}
        print(k, json.dumps(out[k]), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
