"""Prepare the external effusion scans (nnU-Net layout: imagesTr/ID_0000.nii.gz, labelsTr/ID.nii.gz with 1 lung, 2 pleural and
3 pericardial effusion): crop in z to the lungs plus 30 mm, resample to 1 x 1 x 3 mm, keep HU, and write the volumes as
(Right, Anterior, Superior) int16 NIfTI files, the axis order of the RadGenome release. labels.csv holds the effusion volumes in ml.
python -m lat.external_prep --src DIR --out DIR [--workers 8]"""
import argparse
import concurrent.futures as cf
import csv
import glob
import os

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F


def one(job):
    f, src, out = job
    torch.set_num_threads(1)
    n = os.path.basename(f).replace("_0000.nii.gz", "")
    im = nib.as_closest_canonical(nib.load(f))
    lb = nib.as_closest_canonical(nib.load(os.path.join(src, "labelsTr", n + ".nii.gz")))
    v, s = np.asanyarray(im.dataobj).astype(np.float32), np.round(np.asanyarray(lb.dataobj)).astype(np.uint8)
    assert v.shape == s.shape, n
    z = [float(q) for q in im.header.get_zooms()[:3]]
    lung = np.flatnonzero((s == 1).any((0, 1)))
    span = (lung[-1] - lung[0] + 1) * z[2] if len(lung) else 0.0
    full = v.shape[2] * z[2]
    if span < 150:
        return [n, 0, round(full, 1), round(span, 1), "", "", ""]
    m = int(round(30 / z[2]))
    a, b = max(0, lung[0] - m), min(v.shape[2], lung[-1] + 1 + m)
    v, s = v[..., a:b], s[..., a:b]
    size = [max(1, round(v.shape[i] * z[i] / t)) for i, t in zip(range(3), (1, 1, 3))]
    r = F.interpolate(torch.from_numpy(np.ascontiguousarray(v))[None, None], size=size, mode="trilinear", align_corners=False)[0, 0]
    r = r.round().clamp(-32768, 32767).numpy().astype(np.int16)
    nib.save(nib.Nifti1Image(r, np.diag([1., 1., 3., 1.])), os.path.join(out, n + ".nii.gz"))
    ml = float(np.prod(z)) / 1000
    return [n, 1, round(full, 1), round(span, 1), round((s == 2).sum() * ml, 2), round((s == 3).sum() * ml, 2), "x".join(map(str, r.shape))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(a.src, "imagesTr", "*_0000.nii.gz")))
    with cf.ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, [(f, a.src, a.out) for f in fs], chunksize=4))
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as o:
        w = csv.writer(o)
        w.writerow(["name", "kept", "full_mm", "lung_mm", "pleural_ml", "pericardial_ml", "shape"])
        w.writerows(rows)
    print(len(rows), "scans,", sum(r[1] for r in rows), "kept")


if __name__ == "__main__":
    main()
