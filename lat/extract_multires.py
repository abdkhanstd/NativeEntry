"""Second feature pass: uniform glances at coarser factors and regions encoded at 2x down-sampling.

For every scan: glance{f} for f in FACTORS (whole volume average-pooled by f, one encoder pass),
and, on the 2x volume, independently encoded regions for each grid ({grid}x2_sub/max/vox/boxes).
Voxel counts are in processed voxels, so cost relative to the dense pass is vox / dense_vox.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import lat.extract_features as ef
from lat.encoders import ENCODERS
from lat.regions import GRIDS, grid_boxes

FACTORS = (3, 4, 6, 8)
MARGIN2 = (1, 4, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    loader_fn, norm_fn = ENCODERS[args.encoder]
    fwd, net, C = loader_fn(args.model_dir)
    ef._NET = net
    items = []
    for i, line in enumerate(open(args.list)):
        if i % args.nshards != args.shard:
            continue
        name, rel = line.rstrip("\n").split("\t")[:2]
        if os.path.exists(os.path.join(args.out, name + ".npz")):
            continue
        p = os.path.join(args.root, rel)
        if os.path.exists(p):
            items.append((name, p))
    print(f"shard {args.shard}: {len(items)} volumes to do", flush=True)
    dl = torch.utils.data.DataLoader(ef.VolDS(items), batch_size=None, num_workers=args.workers,
                                     prefetch_factor=2 if args.workers else None,
                                     multiprocessing_context="spawn" if args.workers else None)
    t0 = time.time()
    for n, (name, hu) in enumerate(dl):
        if hu.numel() == 0:
            continue
        v = norm_fn(hu.cuda(non_blocking=True)).float()[None, None]
        rec = {"shape": np.array(v.shape[-3:], dtype=np.int32)}
        for f in FACTORS:
            g = F.avg_pool3d(v, f, ceil_mode=True).half()
            gs = tuple(g.shape[-3:])
            m, mx = ef.pool_valid(ef.encode_padded(fwd, g)[0], gs, ef.MAP_POOL)
            rec[f"glance{f}_map"], rec[f"glance{f}_max"] = m.half().cpu().numpy(), mx.half().cpu().numpy()
            rec[f"glance{f}_vox"] = np.int64(np.prod(gs))
        v2 = F.avg_pool3d(v, 2, ceil_mode=True).half()
        s2 = tuple(v2.shape[-3:])
        for gname in ("g16", "g36"):
            _, boxes = grid_boxes(s2, GRIDS[gname], margin=MARGIN2)
            subs, maxs, voxs = [], [], []
            for b in boxes:
                crop = v2[:, :, b[0]:b[1], b[2]:b[3], b[4]:b[5]]
                s = tuple(crop.shape[-3:])
                m, mx = ef.pool_valid(ef.encode_padded(fwd, crop)[0], s, ef.SUB_POOL)
                subs.append(m.half().cpu().numpy())
                maxs.append(mx.half().cpu().numpy())
                voxs.append(int(np.prod(s)))
            rec[f"{gname}x2_sub"] = np.stack(subs)
            rec[f"{gname}x2_max"] = np.stack(maxs)
            rec[f"{gname}x2_vox"] = np.array(voxs, dtype=np.int64)
            rec[f"{gname}x2_boxes"] = np.array(boxes, dtype=np.int32)
        tmp = os.path.join(args.out, name + ".tmp.npz")
        np.savez(tmp, **rec)
        os.replace(tmp, os.path.join(args.out, name + ".npz"))
        if n % 50 == 0:
            el = time.time() - t0
            print(f"[{args.shard}] {n+1}/{len(items)} {el/(n+1):.2f}s/vol", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
