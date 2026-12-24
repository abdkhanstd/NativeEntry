"""Stores the pooled volumes (uint16 of the normalised intensity) of scans that are already kept as int16 arrays."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from lat.encoders import ENCODERS


def factor(t):  # "4" or "2x3" = slice direction x in plane
    v = [int(k) for k in str(t).split("x")]
    return (v[0], v[-1], v[-1])


def pooled(hu, enc, d):  # hu (Z,Y,X) float tensor
    d = factor(d)
    return (F.avg_pool3d(ENCODERS[enc][1](hu)[None, None], d, ceil_mode=True)[0, 0] * 65535).round().clamp(0, 65535).cpu().numpy().astype(np.uint16)


if __name__ == "__main__":
    vol, out = sys.argv[1:3]
    specs = [(s.split(":")[0], s.split(":")[1]) for s in sys.argv[3].split(",")]
    for e, d in specs:
        os.makedirs(os.path.join(out, f"{e}_d{d}"), exist_ok=True)

    def one(f):
        hu = torch.from_numpy(np.load(os.path.join(vol, f))).cuda().float()
        for e, d in specs:
            np.save(os.path.join(out, f"{e}_d{d}", f), pooled(hu, e, d))
    with ThreadPoolExecutor(3) as ex:
        n = sum(1 for _ in ex.map(one, sorted(os.listdir(vol))))
    print("done", n)
