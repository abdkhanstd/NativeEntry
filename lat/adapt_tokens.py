"""Tokens of the retrained encoder copy (lat.adapt) for every stored coarse volume."""
import argparse
import os

import numpy as np
import torch

from lat.adapt import forward
from lat.encoders import ENCODERS
from lat.enter import volume
from lat.fold import tokens

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ["run", "store", "model_dir", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--encoder", default="ctfm")
    a = ap.parse_args()
    _, net, _ = ENCODERS[a.encoder][0](a.model_dir)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(a.run, map_location="cpu", weights_only=False)["state"].items()})
    net.eval()
    os.makedirs(a.out, exist_ok=True)
    names = [f[:-4] for f in sorted(os.listdir(a.store)) if not os.path.exists(os.path.join(a.out, f))]
    with torch.no_grad():
        for n in names:
            with torch.autocast("cuda", dtype=torch.float16):
                t = tokens(forward(a.encoder, net, volume(a.store, n).cuda()).float())
            assert torch.isfinite(t).all(), n
            np.save(os.path.join(a.out, n + ".npy"), t.half().cpu().numpy())
    print("done", len(names), flush=True)
