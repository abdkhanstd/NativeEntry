"""Conditional averaging of existing heads (see docs/test_plan.md): predictions of the existing heads of the sharp read on
entry tokens plus the residuals (sharp minus entry tokens) of the K nearest training scans, averaged over the K samples.
Writes ROOT/RUN/{jen,jrnd,jmean,cas30s,cas30e,cas30r}_{split}.npz in the name order of ROOT/RUN/unch_{split}.npz."""
import argparse
import os

import numpy as np
import torch

from lat.distill import hid
from lat.fold import load_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--sharp_dir", default="")
    ap.add_argument("--sharp_factor", type=int, default=0)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--heads", required=True, help="existing heads (sharp read); its own_{split}.npz gives the sharp read's outputs for the cascade")
    ap.add_argument("--root", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="test,cal,confirm")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--frac", type=float, default=0.3)
    a = ap.parse_args()
    tr = torch.load(a.views.format("train"), weights_only=False, mmap=True)
    tn = list(tr["names"])
    ld = lambda d, ns: torch.from_numpy(np.stack([np.load(os.path.join(d, n + ".npy")) for n in ns]))
    if a.sharp_dir:
        sharp_tr = ld(a.sharp_dir, tn)
    else:
        sharp_tr = tr["x"][:, list(tr["factors"]).index(a.sharp_factor)].half()
    ent_tr = ld(a.entry, tn)
    R = (sharp_tr.float() - ent_tr.float()).half()
    del sharp_tr
    E = ent_tr.cuda()
    mu = sum(E[i:i + 256].float().sum((0, 1)) for i in range(0, len(E), 256)) / (len(E) * E.shape[1])
    sd = (sum(((E[i:i + 256].float() - mu) ** 2).sum((0, 1)) for i in range(0, len(E), 256)) / (len(E) * E.shape[1])).sqrt() + 1e-6
    Z = torch.cat([((E[i:i + 256].float() - mu) / sd).flatten(1).half() for i in range(0, len(E), 256)])
    del E, ent_tr
    zz = torch.cat([(Z[i:i + 256].float() ** 2).sum(1) for i in range(0, len(Z), 256)])
    C = R.shape[-1]
    heads = [load_head(os.path.join(a.heads, f"glance_s{k}.pt"), C) for k in range(5)]
    R = R.cuda()

    def prob(t):  # (N,T,C) tokens, on the GPU -> (5, N, L) probabilities
        with torch.no_grad():
            return np.stack([torch.cat([torch.sigmoid(h.read(hid(h, t[i:i + 128, None].float()))).float().cpu() for i in range(0, len(t), 128)]).numpy() for h in heads])
    for sp in a.splits.split(","):
        if os.path.exists(os.path.join(a.root, a.run, f"cas30r_{sp}.npz")):
            continue
        ref = np.load(os.path.join(a.root, a.run, f"unch_{sp}.npz"))
        names, y = [str(t) for t in ref["names"]], ref["y"]
        base = ld(a.entry, names).cuda()
        assert np.allclose(prob(base), ref["glance"], atol=2e-3), "plain entry does not reproduce unch"
        q = ((base.float() - mu) / sd).flatten(1).half()
        nn_ = []
        for i in range(0, len(q), 50):
            b = q[i:i + 50]
            d = (b.float() ** 2).sum(1, keepdim=True) - 2 * (b @ Z.T).float() + zz[None]
            nn_.append(d.topk(a.K, largest=False).indices.cpu())
        nn_ = torch.cat(nn_)
        rnd = torch.from_numpy(np.random.default_rng(0).integers(0, len(R), (len(names), a.K)))
        out = {}
        for nm, ix in (("jen", nn_), ("jrnd", rnd)):
            acc, sq = 0, 0
            for k in range(a.K):
                p = prob(base + R[ix[:, k].cuda()])
                acc, sq = acc + p, sq + p ** 2
            out[nm] = acc / a.K
            if nm == "jen":
                spread = np.sqrt(np.maximum(sq / a.K - out[nm] ** 2, 0)).mean((0, 2))
        out["jmean"] = prob(torch.cat([base[i:i + 64] + R[nn_[i:i + 64].cuda()].float().mean(1).half() for i in range(0, len(base), 64)]))
        p0 = ref["glance"]
        sh = np.load(os.path.join(a.heads, f"own_{sp}.npz"))
        assert [str(t) for t in sh["names"]] == names
        ent = -(p0 * np.log(p0 + 1e-7) + (1 - p0) * np.log(1 - p0 + 1e-7)).mean((0, 2))
        n = int(round(a.frac * len(names)))
        for nm, u, bp in (("cas30s", spread, out["jen"]), ("cas30e", ent, p0), ("cas30r", np.random.default_rng(1).random(len(names)), p0)):
            sel = np.argsort(-u)[:n]
            c = bp.copy()
            c[:, sel] = sh["glance"][:, sel]
            out[nm] = c
        for nm, p in out.items():
            np.savez(os.path.join(a.root, a.run, f"{nm}_{sp}.npz"), names=np.array(names), y=y, glance=p.astype(np.float32))
        print(a.run, sp, "done", flush=True)


if __name__ == "__main__":
    main()
