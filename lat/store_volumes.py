"""Keep decoded volumes as int16 HU arrays (z, y, x in SPL) for training through a frozen encoder.
Volumes arrive as a tar stream of .nii.gz files on standard input (for a machine that does not hold the data).

Usage: tar cf - -T LIST | python -m lat.store_volumes --out VOL
"""
import argparse
import concurrent.futures as cf
import os
import time

import numpy as np

from lat.stream_extract import jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0, n = time.time(), 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for name, v in jobs(ex, 2 * a.workers, lambda s: os.path.exists(os.path.join(a.out, s + ".npy"))):
            x = np.clip(np.rint(v.numpy()), -1024, 3071).astype(np.int16)
            tmp = os.path.join(a.out, name + ".tmp")
            with open(tmp, "wb") as f:
                np.save(f, x)
            os.replace(tmp, os.path.join(a.out, name + ".npy"))
            n += 1
            if n % 100 == 0:
                print(n, round(time.time() - t0), flush=True)
    print("DONE", n, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
