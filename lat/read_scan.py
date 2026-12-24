"""Read one chest CT through NativeEntry and print the probabilities of the 18 findings. Research use only.
python -m lat.read_scan scan.nii.gz --encoder ctfm --model_dir CTFM --entry weights/runs/ctfm_entry/last.pt --heads "weights/final/c_d1.5g1.5/glance_s*.pt"
The scan is brought to 1 x 1 x 3 mm. The heads of the sharp read (c_d1.5g1.5, m_15) work without any change, those trained on the
tokens of an entry belong to that entry. A .npy file is taken as a volume in HU at 1 x 1 x 3 mm, axes slice (upwards), row (to the back), column (to the left)."""
import argparse
import glob
import json

import numpy as np
import torch
import torch.nn.functional as F

from lat.data import LABELS
from lat.door import Split
from lat.encoders import ENCODERS
from lat.enter import coarse_input, load_entry
from lat.fold import load_head, read, tokens
from lat.pool_store import pooled

POOL = {"ctfm": "6", "merlin": "2x3"}  # slice x plane


def load(path, as_is=False):
    if path.endswith(".npy"):
        return torch.from_numpy(np.load(path)).float()
    import nibabel as nib
    from lat.regions import to_spl
    img = nib.as_closest_canonical(nib.load(path))
    x, y, z = [float(v) for v in img.header.get_zooms()[:3]]
    v = np.clip(np.rint(to_spl(np.asanyarray(img.dataobj).astype(np.float32))), -1024, 3071)  # as lat.store_volumes
    v = torch.from_numpy(v.astype(np.float32).copy())
    size = [round(v.shape[0] * z / 3), round(v.shape[1] * y), round(v.shape[2] * x)]
    return v if as_is or list(v.shape) == size else F.interpolate(v[None, None], size=size, mode="trilinear", antialias=False, align_corners=False)[0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", nargs="+")
    ap.add_argument("--encoder", default="ctfm", choices=list(POOL))
    for k in ["model_dir", "entry", "heads"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--as_is", action="store_true", help="the volume already is at 1 x 1 x 3 mm (RadGenome-ChestCT, whose headers give another spacing)")
    ap.add_argument("--out", default="", help="json file for the probabilities")
    a = ap.parse_args()
    _, net, C = ENCODERS[a.encoder][0](a.model_dir)
    m, ck = load_entry(a.entry, net)
    sp, cv = Split(a.encoder, net, ck["args"]["door"]), coarse_input(a.encoder, ck["args"].get("via", ""), ck["args"]["k"])
    H = [load_head(p, C) for p in sorted(glob.glob(a.heads))]
    assert H, "no head found"
    R = {}
    for s in a.scan:
        c = torch.from_numpy(pooled(load(s, a.as_is).cuda(), a.encoder, POOL[a.encoder]).astype(np.float32) / 65535.0)[None, None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            fm = sp.deep(m.raw(m(sp.inp(cv(c)))))
        with torch.no_grad():
            t = tokens(fm.float())[None]
            p = torch.stack([read(h, t)[0].sigmoid() for h in H]).mean(0).cpu().numpy()
        R[s] = {n: round(float(v), 4) for n, v in zip(LABELS, p)}
        print(s, tuple(c.shape[2:]), "voxels read")
        for n, v in R[s].items():
            print(f"  {n:<38}{v:.3f}")
    if a.out:
        json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
