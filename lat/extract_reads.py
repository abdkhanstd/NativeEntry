"""Alternative reads of the same frozen encoder at budgets close to the isotropic reads.

ip3, ip5   : in-plane-only average pooling by (1,3,3) and (1,5,5); slices stay at their native 3 mm
crop2, crop3: the lung box (see lung_box) cut from the full-resolution volume, then average-pooled by 2 and 3
crop1: the lung box at full resolution (only with --reads crop1)
Writes OUT/<name>.npz with {read}_map, {read}_max, {read}_vox and lung_box (z0,z1,y0,y1,x0,x1 in voxels).
With --views it also writes the standard view features of new scans: VIEWS/<name>.npz (dense and 2x glance)
and VIEWS_mr/<name>.npz (glances at 3, 4, 6 and 8), computed exactly as by extract_features / extract_multires.
python -m lat.extract_reads --list L --root R --out O --model_dir M [--views FEATS_DIR]"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

import lat.extract_features as ef
from lat.encoders import ENCODERS

READS = {"ip3": ("pool", (1, 3, 3)), "ip5": ("pool", (1, 5, 5)), "crop2": ("crop", 2), "crop3": ("crop", 3)}
EXTRA = {"crop1": ("crop", 1)}  # the lung box at full resolution, written only when asked for with --reads
MARGIN = (3, 10, 10)  # about 10 mm at 3 x 1 x 1 mm


def lung_box(hu):
    """Bounding box of the lungs from a 4x down-sampled HU volume (Z,Y,X, on any device).
    Air (< -400 HU) components that touch the in-plane border are outside the body and are dropped; the
    remaining components with at least 20% of the largest one's volume are kept (lungs and airways).
    Falls back to the whole volume when nothing plausible is found."""
    Z, Y, X = hu.shape
    h = F.avg_pool3d(hu.float()[None, None], 4, ceil_mode=True)[0, 0].cpu().numpy()
    lab, n = ndimage.label(h < -400)
    if n == 0:
        return (0, Z, 0, Y, 0, X), False
    border = set(np.unique(np.concatenate([lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(),
                                           lab[:, :, -1].ravel()])))
    sizes = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
    cand = [i for i in range(1, n + 1) if i not in border]
    if not cand:
        return (0, Z, 0, Y, 0, X), False
    big = max(sizes[i - 1] for i in cand)
    keep = [i for i in cand if sizes[i - 1] >= 0.2 * big]
    zz, yy, xx = np.nonzero(np.isin(lab, keep))
    box = (max(0, zz.min() * 4 - MARGIN[0]), min(Z, (zz.max() + 1) * 4 + MARGIN[0]),
           max(0, yy.min() * 4 - MARGIN[1]), min(Y, (yy.max() + 1) * 4 + MARGIN[1]),
           max(0, xx.min() * 4 - MARGIN[2]), min(X, (xx.max() + 1) * 4 + MARGIN[2]))
    ok = (box[1] - box[0]) * (box[3] - box[2]) * (box[5] - box[4]) >= 0.05 * Z * Y * X
    return (box if ok else (0, Z, 0, Y, 0, X)), ok


def enc(fwd, g, rec, key):
    gs = tuple(g.shape[-3:])
    m, mx = ef.pool_valid(ef.encode_padded(fwd, g)[0], gs, ef.MAP_POOL)
    rec[f"{key}_map"], rec[f"{key}_max"] = m.half().cpu().numpy(), mx.half().cpu().numpy()
    rec[f"{key}_vox"] = np.int64(np.prod(gs))


def save(path, rec):
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **rec)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    for k in ["list", "root", "out", "model_dir"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--views", default="", help="also write standard view features to this dir (and dir_mr)")
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reads", default=",".join(READS), help="comma list of reads to write (default the four above)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.views:
        os.makedirs(args.views, exist_ok=True)
        os.makedirs(os.path.normpath(args.views) + "_mr", exist_ok=True)
    loader_fn, norm_fn = ENCODERS[args.encoder]
    fwd, net, C = loader_fn(args.model_dir)
    ef._NET = net
    items = []
    for i, line in enumerate(open(args.list)):
        if i % args.nshards != args.shard:
            continue
        name, rel = line.rstrip("\n").split("\t")[:2]
        done = os.path.exists(os.path.join(args.out, name + ".npz"))
        if args.views:
            done = done and os.path.exists(os.path.join(args.views, name + ".npz")) and \
                os.path.exists(os.path.join(os.path.normpath(args.views) + "_mr", name + ".npz"))
        p = os.path.join(args.root, rel)
        if not done and os.path.exists(p):
            items.append((name, p))
    print(f"shard {args.shard}: {len(items)} volumes to do", flush=True)
    dl = torch.utils.data.DataLoader(ef.VolDS(items), batch_size=None, num_workers=args.workers,
                                     prefetch_factor=2 if args.workers else None,
                                     multiprocessing_context="spawn" if args.workers else None)
    t0 = time.time()
    for n, (name, hu) in enumerate(dl):
        if hu.numel() == 0:
            continue
        hu = hu.cuda(non_blocking=True)
        v = norm_fn(hu).float()[None, None]
        box, ok = lung_box(hu)
        rec = {"shape": np.array(v.shape[-3:], dtype=np.int32), "lung_box": np.array(box, dtype=np.int32),
               "lung_box_ok": np.bool_(ok)}
        for key in args.reads.split(","):
            kind, arg = {**READS, **EXTRA}[key]
            if kind == "pool":
                g = F.avg_pool3d(v, arg, stride=arg, ceil_mode=True).half()
            else:
                c = v[:, :, box[0]:box[1], box[2]:box[3], box[4]:box[5]]
                g = F.avg_pool3d(c, arg, ceil_mode=True).half()
            enc(fwd, g, rec, key)
        save(os.path.join(args.out, name + ".npz"), rec)
        if args.views:  # same order and precision as extract_features and extract_multires
            vh = norm_fn(hu).half()[None, None]
            r1 = {"shape": np.array(vh.shape[-3:], dtype=np.int32)}
            enc(fwd, F.avg_pool3d(vh.float(), 2, ceil_mode=True).half(), r1, "glance")
            enc(fwd, vh, r1, "dense")
            save(os.path.join(args.views, name + ".npz"), r1)
            r2 = {"shape": np.array(v.shape[-3:], dtype=np.int32)}
            for f in (3, 4, 6, 8):
                enc(fwd, F.avg_pool3d(v, f, ceil_mode=True).half(), r2, f"glance{f}")
            save(os.path.join(os.path.normpath(args.views) + "_mr", name + ".npz"), r2)
        if n % 50 == 0:
            el = time.time() - t0
            print(f"[{args.shard}] {n+1}/{len(items)} {el/(n+1):.2f}s/vol box_ok={ok}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
