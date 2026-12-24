"""Label-free scores of a read from unlabelled development tokens (no heads, no labels):
rankme: effective rank (exp of the entropy of the normalised singular values) of the scan embeddings, RankMe of Garrido et al. 2023;
pr: participation ratio of the same spectrum; tokrank: RankMe of the token-level features.
python -m lat.scale_score --names LIST --read NAME=DIR_OR_VIEWS:FACTOR ..."""
import argparse
import json
import os

import numpy as np
import torch


def load(spec, names):
    if ":" in spec and spec.split(":")[0].endswith(".pt"):
        p, f = spec.split(":")
        b = torch.load(p, weights_only=False, mmap=True)
        ix = [list(b["names"]).index(n) for n in names]
        return b["x"][ix, list(b["factors"]).index(int(f))].float()
    return torch.from_numpy(np.stack([np.load(os.path.join(spec, n + ".npy")) for n in names])).float()


def erank(X):  # rows = samples
    X = X - X.mean(0)
    s = torch.linalg.svdvals(X.double().cuda()).cpu()
    p = s / s.sum()
    q = s ** 2 / (s ** 2).sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum())), float(1.0 / (q ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    ap.add_argument("--read", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = [l.split()[0] for l in open(a.names)]
    res = {}
    for r in a.read:
        k, spec = r.split("=", 1)
        T = load(spec, names)  # (N, T, C)
        emb = T.mean(1)
        z = (emb - emb.mean(0)) / (emb.std(0) + 1e-6)
        rk, pr = erank(emb)
        rkz, prz = erank(z)
        tok = T[:, :-1].reshape(-1, T.shape[-1])  # cell tokens (the last token is the maximum)
        g = torch.Generator().manual_seed(0)
        tok = tok[torch.randperm(len(tok), generator=g)[:20000]]
        trk, _ = erank(tok)
        res[k] = {"rankme": rk, "pr": pr, "rankme_z": rkz, "pr_z": prz, "tokrank": trk}
        print(k, {q: round(v, 2) for q, v in res[k].items()}, flush=True)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
