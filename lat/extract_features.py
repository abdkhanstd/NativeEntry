"""Cache frozen-encoder features for every scan: low-resolution glance, dense full-resolution
pass, and independently encoded full-resolution regions on several grids.

Usage: python -m lat.extract_features --list vols.txt --root DATA --out FEATS --encoder ctfm \
       --model_dir MODEL --shard 0 --nshards 2
"""
import argparse
import os
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from lat.encoders import ENCODERS, count_flops
from lat.regions import GRIDS, STRIDE, grid_boxes, pad_to_multiple, to_spl

MAP_POOL = (4, 12, 12)
SUB_POOL = (2, 2, 2)


class VolDS(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, path = self.items[i]
        try:
            a = to_spl(np.asanyarray(nib.load(path).dataobj).astype(np.float32))  # (Z,Y,X) SPL
            return name, torch.from_numpy(a)
        except Exception as e:  # corrupt or partial download
            print("LOAD-FAIL", name, e, flush=True)
            return name, torch.zeros(0)


def encode_padded(fwd, x):
    """x: (B,1,Z,Y,X) already padded to multiples of STRIDE; returns feature maps.
    On GPU out-of-memory (shared cards) retry once, then split the batch, then fall back to CPU."""
    for attempt in range(2):
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                return fwd(x).float()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if x.shape[0] > 1:
                return torch.cat([encode_padded(fwd, x[i:i + 1]) for i in range(x.shape[0])])
    print("CPU-fallback", tuple(x.shape), flush=True)
    global _CPU_NET
    if _CPU_NET is None:
        import copy
        _CPU_NET = copy.deepcopy(_NET).float().cpu()
    with torch.no_grad():
        y = _CPU_NET(x.float().cpu())[-1]
    return y.to(x.device)


_NET, _CPU_NET = None, None


def pool_valid(fmap, valid_shape, out):
    vz, vy, vx = [max(1, int(np.ceil(s / STRIDE))) for s in valid_shape]
    f = fmap[:, :vz, :vy, :vx]
    return F.adaptive_avg_pool3d(f, out), f.amax(dim=(1, 2, 3))


def pad_vol(v, shape):
    Z, Y, X = v.shape[-3:]
    return F.pad(v, (0, shape[2] - X, 0, shape[1] - Y, 0, shape[0] - Z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)  # lines: name<TAB>relative path
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    loader_fn, norm_fn = ENCODERS[args.encoder]
    global _NET
    fwd, net, C = loader_fn(args.model_dir)
    _NET = net
    a_flops = count_flops(fwd, (32, 128, 128)) / (32 * 128 * 128)
    with open(os.path.join(args.out, "flops_per_voxel.txt"), "w") as f:
        f.write(f"{a_flops}\n")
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
    print(f"shard {args.shard}: {len(items)} volumes to do; {a_flops:.3e} FLOPs/voxel", flush=True)
    dl = torch.utils.data.DataLoader(VolDS(items), batch_size=None, num_workers=args.workers,
                                     prefetch_factor=2 if args.workers else None,
                                     multiprocessing_context="spawn" if args.workers else None)
    t0 = time.time()
    for n, (name, hu) in enumerate(dl):
        if hu.numel() == 0:
            continue
        v = norm_fn(hu.cuda(non_blocking=True)).half()[None, None]  # (1,1,Z,Y,X)
        shape = tuple(v.shape[-3:])
        rec = {"shape": np.array(shape, dtype=np.int32)}
        # glance: 2x average down-sampling in every axis (1/8 of the voxels)
        g = F.avg_pool3d(v.float(), 2, ceil_mode=True).half()
        gshape = tuple(g.shape[-3:])
        fm = encode_padded(fwd, g)[0]
        m, mx = pool_valid(fm, gshape, MAP_POOL)
        rec["glance_map"], rec["glance_max"] = m.half().cpu().numpy(), mx.half().cpu().numpy()
        rec["glance_vox"] = np.int64(np.prod(gshape))
        # dense: whole volume at full resolution in one pass
        fm = encode_padded(fwd, v)[0]
        m, mx = pool_valid(fm, shape, MAP_POOL)
        rec["dense_map"], rec["dense_max"] = m.half().cpu().numpy(), mx.half().cpu().numpy()
        rec["dense_vox"] = np.int64(np.prod(shape))
        del fm
        # regions on each grid, encoded independently
        for gname, grid in GRIDS.items():
            _, boxes = grid_boxes(shape, grid)
            subs, maxs, voxs = [], [], []
            for b in boxes:  # each region encoded on its own, exactly as at inference time
                crop = v[:, :, b[0]:b[1], b[2]:b[3], b[4]:b[5]]
                s = tuple(crop.shape[-3:])
                fm = encode_padded(fwd, crop)
                m, mx = pool_valid(fm[0], s, SUB_POOL)
                subs.append(m.half().cpu().numpy())
                maxs.append(mx.half().cpu().numpy())
                voxs.append(int(np.prod(s)))
                del fm
            rec[f"{gname}_sub"] = np.stack(subs)
            rec[f"{gname}_max"] = np.stack(maxs)
            rec[f"{gname}_vox"] = np.array(voxs, dtype=np.int64)
            rec[f"{gname}_boxes"] = np.array(boxes, dtype=np.int32)
        tmp = os.path.join(args.out, name + ".tmp.npz")
        np.savez(tmp, **rec)
        os.replace(tmp, os.path.join(args.out, name + ".npz"))
        if n % 20 == 0:
            el = time.time() - t0
            print(f"[{args.shard}] {n+1}/{len(items)} {el/(n+1):.2f}s/vol shape={shape} "
                  f"mem={torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
