"""Encode volumes that arrive as a tar stream on standard input (for a machine that does not hold the data) and keep
only the pooled tokens of every read. Reads: the stored volume (1), the volume average-pooled by 2, 3 and 4, and the
volume resampled in plane to 1.5 mm (15), the spacing on which Merlin was trained.

Usage: tar cf - -T LIST | python -m lat.stream_extract --encoder merlin --model_dir M --out FEATS
"""
import argparse
import concurrent.futures as cf
import gzip
import os
import sys
import tarfile
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from lat.data import GL_POOL
from lat.encoders import ENCODERS
from lat.extract_features import MAP_POOL
from lat.regions import to_spl

READS = (1, 15, 2, 3, 4)


def decode(name, raw):
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    return name, torch.from_numpy(to_spl(np.asanyarray(img.dataobj).astype(np.float32)))


def jobs(ex, ahead, skip):
    """Decoded volumes in stream order, with at most `ahead` volumes in memory."""
    q = []
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as t:
        for m in t:
            name = os.path.basename(m.name).replace(".nii.gz", "")
            if not m.isfile() or skip(name):
                continue
            q.append(ex.submit(decode, name, t.extractfile(m).read()))
            if len(q) >= ahead:
                yield q.pop(0).result()
    for j in q:
        yield j.result()


def read_of(v, r):
    if r == 1:
        return v
    if r == 15:
        return F.interpolate(v, size=(v.shape[2], round(v.shape[3] / 1.5), round(v.shape[4] / 1.5)), mode="area")
    if r == 150:  # 1.5 along every axis
        return F.interpolate(v, size=tuple(round(n / 1.5) for n in v.shape[2:]), mode="area")
    return F.avg_pool3d(v, r, ceil_mode=True)


def tokens(fm):
    g = F.adaptive_avg_pool3d(F.adaptive_avg_pool3d(fm[None], MAP_POOL), GL_POOL)[0].flatten(1).T
    return torch.cat([g, fm.amax(dim=(1, 2, 3))[None]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="merlin")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check", type=int, default=0)  # compare half and full precision on the first N volumes
    ap.add_argument("--reads", default=",".join(map(str, READS)))  # 15: 1.5 mm in plane, 150: factor 1.5 along every axis
    a = ap.parse_args()
    reads = tuple(int(r) for r in a.reads.split(","))
    os.makedirs(a.out, exist_ok=True)
    load, norm = ENCODERS[a.encoder]
    fwd, _, _ = load(a.model_dir)
    t0, n, enc = time.time(), 0, 0.0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for name, hu in jobs(ex, 2 * a.workers, lambda s: os.path.exists(os.path.join(a.out, s + ".npz"))):
            t1 = time.time()
            v = norm(hu.cuda()).float()[None, None]
            rec = {"shape": np.array(v.shape[-3:], dtype=np.int32), "reads": np.array(reads)}
            toks, vox = [], []
            for r in reads:
                x = read_of(v, r)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    fm = fwd(x.half())[0].float()
                if not torch.isfinite(fm).all():
                    raise RuntimeError(f"non-finite features {name} read {r}")
                if n < a.check:
                    with torch.no_grad():
                        f32 = fwd(x)[0]
                    print(name, r, tuple(x.shape[-3:]), tuple(fm.shape), "half vs full rel. err",
                          float((fm - f32).norm() / f32.norm()), "max", float(f32.max()), flush=True)
                toks.append(tokens(fm).half().cpu().numpy())
                vox.append(int(np.prod(x.shape[-3:])))
            rec["tokens"], rec["vox"] = np.stack(toks), np.array(vox, dtype=np.int64)
            tmp = os.path.join(a.out, name + ".tmp.npz")
            np.savez(tmp, **rec)
            os.replace(tmp, os.path.join(a.out, name + ".npz"))
            n += 1
            enc += time.time() - t1
            if n % 50 == 1:
                print(f"{n} {(time.time() - t0) / n:.2f}s/vol, encode {enc / n:.2f}s, "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
