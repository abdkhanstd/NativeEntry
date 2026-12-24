"""Rival that repairs the output of the frozen encoder instead of replacing its early stages. The whole frozen encoder reads
the coarse volume on its own grid. A trained network takes the coarse volume together with the feature maps of all encoder
levels of that read and predicts the last map of the sharp read (the output module of BRIXEL carried over to 3D encoders,
with all levels and the image as input). It holds everything the stand-alone network of lat.enter has, plus the frozen maps.
Trained by lat.enter with --restore 1, same loss, scans and steps."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from lat.enter import Entry


def levels(name, net):
    """Modules of the encoder in order, and after which of them a level map is taken."""
    if name == "ctfm":
        mods, at, L = [net.conv_init], [], net.layers
        for i in range(len(L)):
            mods.append(L[i]["blocks"])
            at.append(len(mods) - 1)
            if i < len(L) - 1:
                mods.append(L[i]["downsample"])
        return mods, at
    if name == "merlin":
        stem = lambda x: net.maxpool(net.relu(net.bn1(net.conv1(x.expand(-1, 3, -1, -1, -1)))))
        return [stem, net.layer1, net.layer2, net.layer3, net.layer4], [1, 2, 3, 4]
    if name == "sybil01":  # input scaling, stem, layer1 to layer4
        return list(net), [2, 3, 4, 5]
    if name in ("genesis", "suprem"):  # every level with its two convolutions, max pooling in between
        def level(m, last):
            def f(x):
                x = x if last == 0 else F.max_pool3d(x, 2)
                for q in m.ops:
                    x = torch.relu(q.bn1(q.conv1(x)))
                return x
            return f
        return [level(getattr(net, n), i) for i, n in enumerate(("down_tr64", "down_tr128", "down_tr256", "down_tr512"))], [0, 1, 2, 3]
    raise ValueError(name)


class Restorer(Entry):
    """forward(c): c in encoder axes on the coarse grid -> standardised last map of the sharp read."""

    def __init__(self, name, net, C, cfg, fold=(1, 1, 1)):
        super().__init__(C, cfg, fold=fold)
        self.mods, self.at = levels(name, net)  # plain list: the frozen weights are neither trained nor saved
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            f = self.maps(torch.zeros(1, 1, 32, 64, 64, device="cuda"))
        self.ch = [m.shape[1] for m in f]
        z = [32 / m.shape[2] * 64 / m.shape[4] for m in f]  # coarseness (slice times in plane) of every level
        s = [fold[0] * 2 ** i * fold[2] * 2 ** i for i in range(len(cfg))]
        self.to = [min(range(len(s)), key=lambda i: abs(torch.tensor(s[i] / v).log2().item())) for v in z]  # stage with the nearest grid
        self.lift = nn.ModuleList(nn.Conv3d(c, cfg[t][0], 1) for c, t in zip(self.ch, self.to))
        for i, c in enumerate(self.ch):
            self.register_buffer(f"m{i}", torch.zeros(1, c, 1, 1, 1))
            self.register_buffer(f"s{i}", torch.ones(1, c, 1, 1, 1))

    @torch.no_grad()
    def maps(self, c):
        out, h = [], c
        for i, m in enumerate(self.mods):
            h = m(h)
            if i in self.at:
                out.append(h)
        return out

    @torch.no_grad()
    def calibrate(self, vols, floor=0.1):  # channel statistics of the frozen maps
        q = [[0, 0, 0] for _ in self.ch]
        for c in vols:
            with torch.autocast("cuda", dtype=torch.float16):
                f = self.maps(c)
            for a, h in zip(q, f):
                h = h.float()
                a[0] += h.double().sum((0, 2, 3, 4))
                a[1] += (h.double() ** 2).sum((0, 2, 3, 4))
                a[2] += h[0, 0].numel()
        for i, a in enumerate(q):
            sd = (a[1] / a[2] - (a[0] / a[2]) ** 2).clamp_min(1e-8).sqrt()
            getattr(self, f"m{i}")[:] = (a[0] / a[2]).view(1, -1, 1, 1, 1).float()
            getattr(self, f"s{i}")[:] = sd.clamp_min(floor * sd.median()).view(1, -1, 1, 1, 1).float()

    def forward(self, c):
        from lat.door import fold_voxels
        import math
        f = [(h.float() - getattr(self, f"m{i}")) / getattr(self, f"s{i}") for i, h in enumerate(self.maps(c))]
        h = (c - self.mean) * self.gain
        if math.prod(self.fold) > 1:
            h = fold_voxels(h, self.fold)
        stage = 0

        def add(h, stage):
            for g, t, l in zip(f, self.to, self.lift):
                if t == stage:
                    h = h + l(F.interpolate(g, size=h.shape[2:], mode="trilinear"))
            return h
        for j, m in enumerate(self.net):
            if isinstance(m, nn.Conv3d) and m.stride[0] == 2:
                h = F.pad(h, (0, h.shape[4] % 2, 0, h.shape[3] % 2, 0, h.shape[2] % 2), mode="replicate")
                h, stage = m(h), stage + 1
                h = add(h, stage)
            else:
                h = m(h)
                if j == 0:
                    h = add(h, 0)
        return self.out(h)
