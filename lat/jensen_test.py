"""Jensen-gap test (see docs/test_plan.md): existing heads averaged over neighbour residuals added to entry tokens.
python -m lat.jensen_test --views V_{} [--sharp_factor F | --sharp_dir D] --entry DIR --heads DIR"""
import argparse
import os

import numpy as np
import torch

from lat.common import macro_auroc
from lat.distill import infer
from lat.fold import load_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--sharp_dir", default="")
    ap.add_argument("--sharp_factor", type=int, default=0)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--seen", type=int, default=2400)
    ap.add_argument("--bank_all", type=int, default=0, help="1: the bank is the whole training split")
    ap.add_argument("--alphas", default="1", help="residual scales to try")
    ap.add_argument("--Ks", default="", help="further K values (neighbours) to try")
    ap.add_argument("--seen_views", default=os.path.join(os.environ.get("NE_ROOT", "work"), "cache/train_views.pt"), help="views whose name order defines the permutation")
    a = ap.parse_args()
    dev = torch.load(a.views.format("dev"), weights_only=False, mmap=True)
    tr = torch.load(a.views.format("train"), weights_only=False, mmap=True)
    y, dn, tn = dev["y"].numpy(), list(dev["names"]), list(tr["names"])
    sn = list(torch.load(a.seen_views, weights_only=False, mmap=True)["names"])
    sn = {sn[i] for i in np.random.default_rng(2027).permutation(len(sn))[:a.seen]}
    seen = {i for i, n in enumerate(tn) if n in sn}
    pool = [i for i in range(len(tn)) if i not in seen or a.bank_all]
    ld = lambda d, ns: torch.from_numpy(np.stack([np.load(os.path.join(d, n + ".npy")) for n in ns]))
    if a.sharp_dir:
        sharp_tr, sharp_dev = ld(a.sharp_dir, tn), ld(a.sharp_dir, dn)
    else:
        f = list(tr["factors"]).index(a.sharp_factor)
        sharp_tr, sharp_dev = tr["x"][:, f].half(), dev["x"][:, f].half()
    ent_tr, ent_dev = ld(a.entry, tn), ld(a.entry, dn)
    res = (sharp_tr.float() - ent_tr.float()).half()
    m0 = sum(sharp_tr[i:i + 256].float().sum(0) for i in range(0, len(tn), 256)) / len(tn)
    var = sum(((sharp_tr[i:i + 256].float() - m0) ** 2).sum().item() for i in range(0, len(tn), 256)) / sharp_tr.numel()
    sh = lambda ix: sum((res[ix[i:i + 256]].float() ** 2).sum().item() for i in range(0, len(ix), 256)) / (len(ix) * res[0].numel()) / var
    print("unexplained share, seen", round(sh(sorted(seen)), 4), "unseen", round(sh(pool), 4), flush=True)
    P = torch.tensor(pool)
    E = ent_tr[P].cuda()
    mu = sum(E[i:i + 256].float().sum((0, 1)) for i in range(0, len(P), 256)) / (len(P) * E.shape[1])
    sd = (sum(((E[i:i + 256].float() - mu) ** 2).sum((0, 1)) for i in range(0, len(P), 256)) / (len(P) * E.shape[1])).sqrt() + 1e-6
    Z = torch.cat([((E[i:i + 256].float() - mu) / sd).flatten(1).half() for i in range(0, len(P), 256)])
    del E
    mu, sd = mu.cpu(), sd.cpu()
    Zd = ((ent_dev.float() - mu) / sd).flatten(1).cuda().half()
    zz = torch.cat([(Z[i:i + 256].float() ** 2).sum(1) for i in range(0, len(Z), 256)])
    nn_ = []
    for i in range(0, len(Zd), 50):
        q = Zd[i:i + 50]
        d = (q.float() ** 2).sum(1, keepdim=True) - 2 * (q @ Z.T).float() + zz[None]
        nn_.append(d.topk(a.K, largest=False).indices.cpu())
    nn_ = torch.cat(nn_)
    Zc, Zd0 = Z, Zd.cpu()
    rnd = torch.from_numpy(np.random.default_rng(0).integers(0, len(pool), (len(dn), a.K)))
    R = res[P]
    C = ent_dev.shape[-1]
    heads = [load_head(os.path.join(a.heads, f"glance_s{k}.pt"), C) for k in range(5)]
    prob = lambda t: np.stack([torch.sigmoid(infer(h, t[:, None].float())).numpy() for h in heads])  # (5, N, L)
    score = lambda p: float(np.mean([macro_auroc(y, q) for q in p]))
    base = ent_dev.float()
    out = {"sharp": score(prob(sharp_dev.float())), "entry": score(prob(base))}
    for nm, ix in (("neighbours", nn_), ("random", rnd)):
        acc = 0
        for k in range(a.K):
            acc = acc + prob(base + R[ix[:, k]].float())
        out[nm] = score(acc / a.K)
    out["neighbour_mean"] = score(prob(base + R[nn_].float().mean(1)))
    p0 = prob(base)

    def samples(ix, al=1.0, K=a.K):
        acc, sq = 0, 0
        for k in range(K):
            q = prob(base + al * R[ix[:, k]].float())
            acc, sq = acc + q, sq + q ** 2
        m = acc / K
        return m, np.sqrt(np.maximum(sq / K - m ** 2, 0)).mean((0, 2))  # mean probabilities, spread per scan
    for al in map(float, a.alphas.split(",")):
        if al != 1:
            out[f"neighbours_a{al:g}"] = score(samples(nn_, al)[0])
    for K in map(int, filter(None, a.Ks.split(","))):
        ix = []
        for i in range(0, len(Zd0), 50):
            q = Zd0[i:i + 50].cuda()
            d = (q.float() ** 2).sum(1, keepdim=True) - 2 * (q @ Zc.T).float() + zz[None]
            ix.append(d.topk(K, largest=False).indices.cpu())
        out[f"neighbours_K{K}"] = score(samples(torch.cat(ix), 1.0, K)[0])
    pm, spread = samples(nn_)
    sharp_p = prob(sharp_dev.float())
    ent = -(p0 * np.log(p0 + 1e-7) + (1 - p0) * np.log(1 - p0 + 1e-7)).mean((0, 2))
    rr = np.random.default_rng(0).random(len(dn))
    for f in (0.1, 0.2, 0.3, 0.5):
        n = int(round(f * len(dn)))
        for nm, u, base_p in (("spread", spread, pm), ("entropy", ent, p0), ("random", rr, p0)):
            sel = np.argsort(-u)[:n]
            q = base_p.copy()
            q[:, sel] = sharp_p[:, sel]
            out[f"cascade{f:g}_{nm}"] = score(q)
    print({k: round(v, 4) for k, v in out.items()}, {k: round(v - out["entry"], 4) for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
