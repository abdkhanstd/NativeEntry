"""How much of the frozen encoder's full-resolution representation can be predicted from its coarse read?
A small translator (coarse tokens -> standardised full-resolution tokens) is trained without labels on cached reads.
Reports the unexplained share of the variance on the development scans and the AUROC of a saved full-resolution head
applied to the translated tokens."""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from lat.common import macro_auroc
from lat.train_views import enc_layer


class Translator(nn.Module):
    def __init__(self, C, T, d=384, layers=2, drop=0.1):
        super().__init__()
        self.norm, self.lin = nn.LayerNorm(C), nn.Linear(C, C)
        self.inp, self.pos = nn.Linear(C, d), nn.Parameter(torch.zeros(T, d))
        self.enc = nn.TransformerEncoder(enc_layer(d, 6, drop), layers) if layers else None
        self.out = nn.Linear(d, C)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, t):  # (B,T,C) -> standardised full-resolution tokens
        t = self.norm(t.float())
        y = self.lin(t)
        return y if self.enc is None else y + self.out(self.enc(self.inp(t) + self.pos))


def stats(x):  # (N,T,C): mean and SD per token position and channel
    x = x.float()
    return x.mean(0), x.std(0).clamp_min(1e-4)


def main():
    from lat.fold import load_head, read
    ap = argparse.ArgumentParser()
    for k in ["train_views", "dev_views", "init_full", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--f", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    tr, dv = (torch.load(p, weights_only=False, mmap=True) for p in (a.train_views, a.dev_views))
    F_ = list(tr["factors"])
    x, xd = tr["x"][:, F_.index(a.f)].cuda(), dv["x"][:, F_.index(a.f)].cuda()
    y, yd = tr["x"][:, F_.index(1)].cuda(), dv["x"][:, F_.index(1)].cuda()
    mu, sd = stats(y)
    C = x.shape[-1]
    head = load_head(a.init_full, C)
    m = Translator(C, x.shape[1], layers=a.layers).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * (len(x) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 1, pct_start=0.05)

    @torch.no_grad()
    def ev():
        m.eval()
        z = torch.cat([m(xd[i:i + 100]) for i in range(0, len(xd), 100)])
        s = (yd.float() - mu) / sd
        un = ((z - s) ** 2).mean((0, 1)) / ((s - s.mean(0)) ** 2).mean((0, 1))  # per channel
        p = torch.cat([read(head, z[i:i + 100] * sd + mu) for i in range(0, len(z), 100)])
        return {"unexplained": un.mean().item(), "avg_tok": (((z - s) ** 2)[:, :-1].mean()).item(), "max_tok": (((z - s) ** 2)[:, -1].mean()).item(),
                "fullhead_on_translated": macro_auroc(dv["y"].numpy(), torch.sigmoid(p).cpu().numpy())}
    with torch.no_grad():
        for n, t in (("fullhead_on_full", yd), ("fullhead_on_coarse", xd)):
            print(n, macro_auroc(dv["y"].numpy(), torch.sigmoid(torch.cat([read(head, t[i:i + 100].float()) for i in range(0, len(t), 100)])).cpu().numpy()))
    t0 = time.time()
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(x), device="cuda")
        for i in range(0, len(x) - 63, 64):
            b = perm[i:i + 64]
            loss = F.mse_loss(m(x[b]), (y[b].float() - mu) / sd)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        if ep % 5 == 4 or ep == a.epochs - 1:
            r = {"f": a.f, "epoch": ep + 1, "train": loss.item(), **ev(), "time": round(time.time() - t0)}
            print(json.dumps(r), flush=True)
    torch.save({"state": m.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "layers": a.layers, "f": a.f, "res": r}, os.path.join(a.out, f"tr{a.f}.pt"))


if __name__ == "__main__":
    main()
