"""Rivals of lat.seg with the same input, target, loss, scans and steps.
UNet: a network of its own that maps the coarse volume to the decoder map of the sharp read (the head stays the released one).
SegRestorer: the same network, which also sees all encoder maps and the last decoder map of the frozen segmentation network's own
read of the coarse volume. cfg: one (width, hidden, blocks) per grid, each grid 2x coarser, used on the way down and up.
fine: one (width, hidden, blocks) per grid finer than the coarse volume, for an output at the full grid (Lift).
EntrySkips: NativeEntry that also predicts the outputs of the skipped stages, for the last decoder levels.
Enlarger: the network of EntrySkips with one output, a sharpened volume on the full grid, which the whole frozen network reads."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from lat.door import Block, fold_voxels
from lat.enter import Entry


class Lift(nn.Module):
    """One grid finer: features enlarged by a learned 2x step, plus the coarse volume on that grid, then residual blocks."""

    def __init__(self, c, w, h, n):
        super().__init__()
        self.up, self.see = nn.ConvTranspose3d(c, w, 2, stride=2), nn.Conv3d(1, w, 3, padding=1)
        self.b = nn.Sequential(*[Block(w, h) for _ in range(n)])

    def forward(self, h, c):  # c: the input volume, scaled
        h = self.up(h)
        c = F.interpolate(c, size=h.shape[2:], mode="trilinear") if c.shape[2:] != h.shape[2:] else c
        return self.b(h + self.see(c))


class EntrySkips(Entry):
    def __init__(self, S, C, cfg, fold, k, fine):
        super().__init__(C, cfg, fold=fold)
        assert len(fine) == len(S.lost)
        c, L, O = cfg[-1][0], [], []
        for (w, h, n), j in zip(fine, reversed(S.lost)):  # from the grid of the cut to the output grid
            L.append(Lift(c, w, h, n)); O.append(nn.Conv3d(w, 32 * 2 ** j, 1))
            c = w
        self.lift, self.side = nn.ModuleList(L), nn.ModuleList(O)
        for i, j in enumerate(S.lost):
            self.register_buffer(f"mu{i}", torch.zeros(1, 32 * 2 ** j, 1, 1, 1))
            self.register_buffer(f"sd{i}", torch.ones(1, 32 * 2 ** j, 1, 1, 1))

    def raws(self, sk):
        return [v * getattr(self, f"sd{i}") + getattr(self, f"mu{i}") for i, v in enumerate(sk)]

    def forward(self, c):  # sides of c: multiples of the cut's cells
        x = (c - self.mean) * self.gain
        h = self.net(fold_voxels(x, self.fold) if self.fold[0] > 1 else x)
        z, o, g = self.out(h), [], h
        for l, s in zip(self.lift, self.side):
            g = l(g, x)
            o.append(s(g))
        return z, o[::-1]  # finest first, as the stages


class Enlarger(EntrySkips):
    """Learned enlargement: trilinear enlargement plus a predicted residual, zero at the start."""

    def __init__(self, S, C, cfg, fold, k, fine):
        super().__init__(S, C, cfg, fold, k, fine)
        for i in range(len(S.lost)):
            delattr(self, f"mu{i}"), delattr(self, f"sd{i}")
        del self.side, self.mu, self.sd
        self.k, self.out = k, nn.Conv3d(fine[-1][0], 1, 1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, c):
        x = (c - self.mean) * self.gain
        g = self.net(fold_voxels(x, self.fold) if self.fold[0] > 1 else x)
        for l in self.lift:
            g = l(g, x)
        return F.interpolate(c.float(), scale_factor=self.k, mode="trilinear") + self.out(g).float() / self.gain


class UNet(nn.Module):
    def __init__(self, C, cfg, fine=(), mean=0.25, gain=4.0):
        super().__init__()
        self.mean, self.gain = mean, gain
        w = [c[0] for c in cfg]
        self.inp = nn.Conv3d(1, w[0], 3, padding=1)
        self.enc = nn.ModuleList(nn.Sequential(*[Block(a, h) for _ in range(n)]) for a, h, n in cfg)
        self.down = nn.ModuleList(nn.Conv3d(a, b, 2, stride=2) for a, b in zip(w, w[1:]))
        self.up = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, stride=2) for a, b in zip(w, w[1:]))
        self.dec = nn.ModuleList(nn.Sequential(*[Block(a, h) for _ in range(n)]) for a, h, n in cfg[:-1])
        self.fine = nn.ModuleList(Lift(a, *q) for a, q in zip([w[0]] + [q[0] for q in fine], fine))
        self.out = nn.Conv3d(fine[-1][0] if fine else w[0], C, 1)
        self.register_buffer("mu", torch.zeros(1, C, 1, 1, 1))
        self.register_buffer("sd", torch.ones(1, C, 1, 1, 1))

    def raw(self, z):
        return z * self.sd + self.mu

    def extra(self, c):
        return None

    def forward(self, c):
        sz, m = c.shape[2:], 2 ** len(self.down)
        x = F.pad(c, [t for s in reversed(sz) for t in (0, -s % m)], mode="replicate")
        add = self.extra(x)
        h, o = self.inp((x - self.mean) * self.gain), []
        for i, e in enumerate(self.enc):
            h = e(h if add is None else h + add(i, h))
            o.append(h)
            h = self.down[i](h) if i < len(self.down) else h
        for i in reversed(range(len(self.up))):
            h = self.dec[i](self.up[i](h) + o[i])
        for l in self.fine:
            h = l(h, (x - self.mean) * self.gain)
        f = 2 ** len(self.fine)
        return self.out(h)[:, :, :sz[0] * f, :sz[1] * f, :sz[2] * f]


class SegRestorer(UNet):
    def __init__(self, S, C, cfg, fine=()):
        super().__init__(C, cfg, fine)
        self.S = [S]  # kept out of the state
        self.ch = [32, 64, 128, 256, 512, 32]
        self.to = [min(i, len(cfg) - 1) for i in range(5)] + [0]
        self.lift = nn.ModuleList(nn.Conv3d(c, cfg[t][0], 1) for c, t in zip(self.ch, self.to))
        for i, c in enumerate(self.ch):
            self.register_buffer(f"m{i}", torch.zeros(1, c, 1, 1, 1))
            self.register_buffer(f"s{i}", torch.ones(1, c, 1, 1, 1))

    @torch.no_grad()
    def maps(self, c):  # stages 1 to 5 and the last decoder map
        S = self.S[0]
        o, h = [], S.net.encoder.conv_init(F.pad(c, [t for s in reversed(c.shape[2:]) for t in (0, -s % 16)]))
        for i, l in enumerate(S.L):
            h = l["blocks"](h)
            o.append(h)
            h = l["downsample"](h) if i < len(S.L) - 1 else h
        m = o[-1]
        for l, q in zip(S.net.up_layers, o[-2::-1]):
            m = l["blocks"](l["upsample"](m) + q)
        return o + [m]

    @torch.no_grad()
    def calibrate(self, vols, floor=0.1):
        q = [[0, 0, 0] for _ in self.ch]
        for c in vols:
            with torch.autocast("cuda", dtype=torch.float16):
                f = self.maps(c)
            for a, h in zip(q, f):
                h = h.float()
                a[0] += h.double().sum((0, 2, 3, 4)); a[1] += (h.double() ** 2).sum((0, 2, 3, 4)); a[2] += h[0, 0].numel()
        for i, a in enumerate(q):
            sd = (a[1] / a[2] - (a[0] / a[2]) ** 2).clamp_min(1e-8).sqrt()
            getattr(self, f"m{i}")[:] = (a[0] / a[2]).view(1, -1, 1, 1, 1).float()
            getattr(self, f"s{i}")[:] = sd.clamp_min(floor * sd.median()).view(1, -1, 1, 1, 1).float()

    def extra(self, c):
        pad = [s + (-s % 16) for s in c.shape[2:]]
        f = [(h.float() - getattr(self, f"m{i}")) / getattr(self, f"s{i}") for i, h in enumerate(self.maps(c))]

        def add(i, h):
            y = 0
            for j, (g, t, l) in enumerate(zip(f, self.to, self.lift)):
                if t == i:
                    q = [p // 2 ** i for p in pad]
                    g = F.interpolate(g, size=q, mode="trilinear") if list(g.shape[2:]) != q else g
                    y = y + l(g[:, :, :h.shape[2], :h.shape[3], :h.shape[4]])
            return y
        return add
