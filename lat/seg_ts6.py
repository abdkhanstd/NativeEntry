"""TotalSegmentator's own 6 mm and 3 mm models (nnU-Net, trained with masks; --d 4 and 2) on the scans of lat.seg, as an outside reference.
pool: volume pooled by d as for every coarse read, logits enlarged as in lat.seg. own: the published pipeline, cubic
resampling to that spacing and nearest-neighbour labels."""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom

from lat.door import gflops
from lat.seg import argmax_up, load, mdice

def load_masks(folder):
    """Predictor and intensity normalisation of a released model."""
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.training.nnUNetTrainer.variants.training_length import nnUNetTrainer_Xepochs_NoMirroring as X
    class nnUNetTrainer_4000epochs_NoMirroring(X.nnUNetTrainer_250epochs_NoMirroring):
        pass
    import nnunetv2.inference.predict_from_raw_data as R
    find = R.recursive_find_python_class
    R.recursive_find_python_class = lambda f, n, m: nnUNetTrainer_4000epochs_NoMirroring if n == "nnUNetTrainer_4000epochs_NoMirroring" else find(f, n, m)
    torch.serialization.add_safe_globals([np.core.multiarray.scalar, np.dtype, *[t for t in vars(np.dtypes).values() if isinstance(t, type)]])  # numbers of the log, still no code
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True, device=torch.device("cuda"), verbose=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(folder, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    s = p.plans_manager.foreground_intensity_properties_per_channel["0"]
    norm = lambda hu: (hu.clip(s["percentile_00_5"], s["percentile_99_5"]) - s["mean"]) / max(s["std"], 1e-8)
    p.network.cuda().eval()
    return p, norm


def logits(p, norm, hu):  # hu: 1 1 S P L (axes of lat.seg) -> S A R of the network and back
    with torch.no_grad():
        return p.predict_logits_from_preprocessed_data(norm(hu)[0].flip(2, 3)).flip(2, 3)


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "list", "model", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--d", type=int, default=4)
    a = ap.parse_args()
    p, norm = load_masks(a.model)
    z = torch.randn(1, 1, *(-(-n // a.d // 16) * 16 for n in (96, 160, 160)), device="cuda")
    print("GFLOP", {f"volume of 96x160x160 pooled by {a.d}, padded to {tuple(z.shape[2:])}": round(gflops(p.network, z), 1), "one window": round(gflops(p.network, torch.randn(1, 1, *p.configuration_manager.patch_size, device="cuda")), 1)}, "weights", sum(q.numel() for q in p.network.parameters()), flush=True)
    names, D, T = open(a.list).read().split(), {"pool": [], "own": []}, []
    for n in names:
        x, y = load(f"{a.data}/img/{n}.npy"), torch.from_numpy(np.load(f"{a.data}/lab/{n}.npy").astype(np.int64)).cuda()
        hu = x * 3072 - 1024
        G = torch.bincount(y.flatten(), minlength=118)[:118]

        def run(c):
            torch.cuda.synchronize(); t = time.time()
            m = logits(p, norm, c)
            torch.cuda.synchronize(); T.append(time.time() - t)
            return m.float().cuda()[None]
        q = argmax_up(run(F.avg_pool3d(hu, a.d)), lambda v: v, a.d, tuple(y.shape))
        v = hu[0, 0, :y.shape[0], :y.shape[1], :y.shape[2]].numpy()
        c = torch.from_numpy(zoom(v, [round(k / a.d) / k for k in v.shape], order=3))[None, None]
        l = run(c)[0].argmax(0).cpu().numpy().astype(np.uint8)
        o = zoom(l, [k / j for k, j in zip(y.shape, l.shape)], order=0)
        o = torch.from_numpy(o.astype(np.int64)).cuda()
        for k, w in (("pool", q), ("own", o)):
            P, I = torch.bincount(w.flatten(), minlength=118), torch.bincount(w[w == y], minlength=118)
            D[k].append(torch.where(G > 0, 2 * I / (P + G).clamp_min(1), torch.full_like(I, -1, dtype=torch.float)).cpu().numpy().astype(np.float32))
    np.savez(a.out, names=np.array(names), **{k: np.array(v) for k, v in D.items()})
    print({k: round(mdice(np.array(v)), 4) for k, v in D.items()}, "median seconds of a prediction", round(float(np.median(T)), 3), flush=True)


if __name__ == "__main__":
    main()
