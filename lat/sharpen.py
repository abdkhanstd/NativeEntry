"""Rival that repairs the scale in front of the frozen encoder. The network of lat.enter goes back up to the working grid and
gives a residual on the trilinearly enlarged coarse volume (zero at the start). The whole frozen encoder reads the result.
Trained by lat.enter with --sharpen, same targets, loss, scans and steps: the first target is what the frozen early stages
make of the sharpened volume, so this is the entry network with the cut in front of the first stage."""
import math

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lat.door import Block, fold_voxels
from lat.enter import Entry


class Up(nn.Module):
    """One grid finer: features enlarged by a learned step, plus the coarse volume on that grid, then residual blocks."""

    def __init__(self, c, w, h, n, s):
        super().__init__()
        self.up, self.see = nn.ConvTranspose3d(c, w, s, stride=s), nn.Conv3d(1, w, 3, padding=1)
        self.b = nn.Sequential(*[Block(w, h) for _ in range(n)])

    def forward(self, h, x):  # x: the coarse volume, scaled
        h = self.up(h)
        return self.b(h + self.see(F.interpolate(x, size=h.shape[2:], mode="trilinear") if x.shape[2:] != h.shape[2:] else x))


class Sharpener(Entry):
    """forward(c): c in encoder axes on the coarse grid -> standardised features at the cut, computed by the frozen early
    stages on the sharpened volume. fine: one (width, hidden, blocks) per step from the last grid of cfg to the working grid."""

    def __init__(self, split, cfg, fold, k, fine):
        super().__init__(split.C, cfg, fold=fold)
        self.frozen, self.k, self.cell = [split.a], int(k), [f * 2 ** (len(cfg) - 1) for f in fold]  # list: neither trained nor saved
        steps = [(2, 2, 2)] * (len(cfg) - 1) + ([tuple(fold)] if math.prod(fold) > 1 else []) + [(2, 2, 2)] * int(math.log2(k))
        assert len(steps) == len(fine) and 2 ** int(math.log2(k)) == k, (steps, fine)
        c, L = cfg[-1][0], []
        for (w, h, n), s in zip(fine, steps):
            L.append(Up(c, w, h, n, s))
            c = w
        self.lift, self.out = nn.ModuleList(L), nn.Conv3d(c, 1, 1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def save(self, h, c):  # memory instead of time for the largest scans only
        return h.requires_grad and c.shape[2:].numel() * self.k ** 3 > 16e6

    def sharpened(self, c):
        s = c.shape[2:]
        x = (F.pad(c, [t for n, q in zip(reversed(s), reversed(self.cell)) for t in (0, -n % q)], mode="replicate") - self.mean) * self.gain
        h = self.net(fold_voxels(x, self.fold) if math.prod(self.fold) > 1 else x)
        for l in self.lift:
            h = checkpoint(l, h, x, use_reentrant=False) if self.save(h, x) else l(h, x)
        r = self.out(h)[tuple([slice(None)] * 2 + [slice(0, n * self.k) for n in s])]
        return F.interpolate(c.float(), scale_factor=self.k, mode="trilinear") + r.float() / self.gain

    def forward(self, c):
        h = self.sharpened(c)
        for m in self.frozen[0]:
            h = checkpoint(m, h, use_reentrant=False) if self.save(h, c) else m(h)
        return (h.float() - self.mu) / self.sd
