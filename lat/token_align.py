"""Align the tokens of one read to those of the sharp read with a linear map fitted on k unlabelled training scans, then
apply the existing heads of the sharp read to the mapped development tokens.
python -m lat.token_align --views V_{} --heads H --sharp S --read R [--k 1,3,10,30,100]
--sharp: folder of NAME.npy or a factor of the cached views. No label is used for the map."""
import argparse
import os

import numpy as np
import torch

from lat.common import macro_auroc
from lat.distill import infer
from lat.fold import load_head


def main():
    ap = argparse.ArgumentParser()
    for k in ["views", "heads", "sharp", "read"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--k", default="1,3,10,30,100")
    ap.add_argument("--lam", type=float, default=0.1)
    a = ap.parse_args()
    B = {s: torch.load(a.views.format(s), weights_only=False, mmap=True) for s in ("train", "dev")}

    def tok(d, s, names):
        if os.path.isdir(d):
            return torch.from_numpy(np.stack([np.load(os.path.join(d, n + ".npy")) for n in names]).astype(np.float32))
        ix = [B[s]["names"].index(n) for n in names]
        return B[s]["x"][ix, list(B[s]["factors"]).index(int(d))].float()
    order = np.random.default_rng(0).permutation(len(B["train"]["names"]))
    dn, y = B["dev"]["names"], B["dev"]["y"].numpy()
    xd, sd = tok(a.read, "dev", dn), tok(a.sharp, "dev", dn)
    var = ((sd - sd.mean(0)) ** 2).mean()

    def score(t, tag):
        p = [torch.sigmoid(infer(load_head(os.path.join(a.heads, f"glance_s{s}.pt"), t.shape[-1]), t[:, None])).numpy() for s in range(5)]
        print(tag, "existing heads", round(float(np.mean([macro_auroc(y, q) for q in p])), 4), "unexplained token share", round((((t - sd) ** 2).mean() / var).item(), 3), flush=True)
    score(xd, f"{os.path.basename(a.read.rstrip('/'))} k=0")
    for k in [int(v) for v in a.k.split(",")]:
        names = [B["train"]["names"][i] for i in order[:k]]
        X, Y = tok(a.read, "train", names).reshape(-1, xd.shape[-1]).double(), tok(a.sharp, "train", names).reshape(-1, sd.shape[-1]).double()
        mx, my = X.mean(0), Y.mean(0)
        X, Y = X - mx, Y - my
        G = X.T @ X
        W = torch.linalg.solve(G + a.lam * G.diagonal().mean() * torch.eye(len(G), dtype=G.dtype), X.T @ Y)
        score(((xd.double() - mx) @ W + my).float(), f"k={k}")


if __name__ == "__main__":
    main()
