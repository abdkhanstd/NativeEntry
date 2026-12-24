"""Load cached encoder features into dense tensors for one region grid."""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lat.regions import GRIDS, parse_spec

LABELS = ["Medical material", "Arterial wall calcification", "Cardiomegaly", "Pericardial effusion",
          "Coronary artery wall calcification", "Hiatal hernia", "Lymphadenopathy", "Emphysema",
          "Atelectasis", "Lung nodule", "Lung opacity", "Pulmonary fibrotic sequela", "Pleural effusion",
          "Mosaic attenuation pattern", "Peribronchial thickening", "Consolidation", "Bronchiectasis",
          "Interlobular septal thickening"]
GL_POOL = (4, 6, 6)


def map_centres(shape):
    gz, gy, gx = shape
    zz, yy, xx = np.meshgrid((np.arange(gz) + .5) / gz, (np.arange(gy) + .5) / gy,
                             (np.arange(gx) + .5) / gx, indexing="ij")
    return np.stack([zz, yy, xx], -1).reshape(-1, 3).astype(np.float32)


def sub_centres(grid):
    """Centres of the 2x2x2 sub-tokens of every region, (K,8,3), normalised to the volume."""
    gz, gy, gx = grid
    out = []
    for iz in range(gz):
        for iy in range(gy):
            for ix in range(gx):
                c = []
                for sz in range(2):
                    for sy in range(2):
                        for sx in range(2):
                            c.append(((iz + (sz + .5) / 2) / gz, (iy + (sy + .5) / 2) / gy,
                                      (ix + (sx + .5) / 2) / gx))
                out.append(c)
    return np.array(out, dtype=np.float32)


def load_split(feat_dir, names, label_csv, grid="g16", dense=True):
    """Return dict of tensors for the volumes in `names` that have cached features."""
    lab = pd.read_csv(label_csv).set_index("VolumeName")
    gz, gy, gx = GRIDS[grid]
    K = gz * gy * gx
    rk, gf = parse_spec(grid)
    gk = "glance" if gf == 2 else f"glance{gf}"
    mr_dir = os.path.normpath(feat_dir) + "_mr"
    need_mr = rk.endswith("x2") or gf != 2
    G, R, P, C, Y, D, keep, gvox, dvox = [], [], [], [], [], [], [], [], []
    for n in names:
        f = os.path.join(feat_dir, n + ".npz")
        fm = os.path.join(mr_dir, n + ".npz")
        if not os.path.exists(f) or n + ".nii.gz" not in lab.index or (need_mr and not os.path.exists(fm)):
            continue
        z = np.load(f)
        if dense and "dense_map" not in z:
            continue
        zm = np.load(fm) if need_mr else z
        zg = zm if gf != 2 else z
        zr = zm if rk.endswith("x2") else z
        gm = torch.from_numpy(zg[f"{gk}_map"].astype(np.float32))  # (512,4,12,12)
        gp = F.adaptive_avg_pool3d(gm[None], GL_POOL)[0].flatten(1).T  # (144,512)
        G.append(torch.cat([gp, torch.from_numpy(zg[f"{gk}_max"].astype(np.float32))[None]]).half())
        # preview of each region = glance map averaged over the region's extent
        pv = F.adaptive_avg_pool3d(gm[None], (gz, gy, gx))[0].flatten(1).T  # (K,512)
        P.append(pv.half())
        sub = torch.from_numpy(zr[f"{rk}_sub"].astype(np.float32)).flatten(2).transpose(1, 2)  # (K,8,512)
        mx = torch.from_numpy(zr[f"{rk}_max"].astype(np.float32))[:, None]  # (K,1,512)
        R.append(torch.cat([sub, mx], 1).half())
        C.append(torch.from_numpy(zr[f"{rk}_vox"].astype(np.float64)))
        gvox.append(float(zg[f"{gk}_vox"]))
        dvox.append(float(z["dense_vox"]))
        if dense:
            dm = torch.from_numpy(z["dense_map"].astype(np.float32))
            dp = F.adaptive_avg_pool3d(dm[None], GL_POOL)[0].flatten(1).T
            D.append(torch.cat([dp, torch.from_numpy(z["dense_max"].astype(np.float32))[None]]).half())
        Y.append(torch.tensor(lab.loc[n + ".nii.gz", LABELS].values.astype(np.float32)))
        keep.append(n)
    out = {"names": keep, "glance": torch.stack(G), "regions": torch.stack(R), "preview": torch.stack(P),
           "rvox": torch.stack(C), "gvox": torch.tensor(gvox), "dvox": torch.tensor(dvox),
           "y": torch.stack(Y), "grid": grid, "K": K}
    if dense:
        out["dense"] = torch.stack(D)
    return out


def positions(grid):
    """Token centre coordinates: glance (145,3) [last = global max token], regions (K,9,3)."""
    gc = map_centres(GL_POOL)
    gc = np.concatenate([gc, np.full((1, 3), .5, np.float32)])
    sc = sub_centres(GRIDS[grid])
    rc = np.concatenate([sc, sc.mean(1, keepdims=True)], 1)
    return torch.from_numpy(gc), torch.from_numpy(rc)
