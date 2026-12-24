"""Procedural pseudo-CT volumes for data-free training of an entry network. No scan is used: tissues, airways, vessels,
nodules and bone are drawn from random smooth fields in Hounsfield units (HU), then normalised like the encoder's input."""
import math

import torch
import torch.nn.functional as F


def field(shape, scale_mm, spacing, g, dev):
    """Smooth Gaussian random field with unit spread and correlation length of about scale_mm."""
    small = [max(4, int(math.ceil(2 * n * s / scale_mm)) + 4) for n, s in zip(shape, spacing)]
    z = torch.randn(1, 1, *small, generator=g, device=dev)
    for _ in range(2):  # two box smoothings of the control grid: close to a cubic spline, no faceted shapes
        z = F.avg_pool3d(F.pad(z, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
    f = F.interpolate(z, size=tuple(shape), mode="trilinear", align_corners=False)[0, 0]
    return (f - f.mean()) / f.std().clamp_min(1e-6)


def pseudo_ct(shape, spacing, seed, dev="cuda"):
    """One volume in HU on a grid of SHAPE voxels of SPACING mm (z, y, x)."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, device=dev).item()
    f = lambda s: field(shape, s, spacing, g, dev)
    hu = 40 + 15 * f(u(2, 6))  # soft tissue with texture
    hu = torch.where(f(u(15, 40)) > u(0.3, 1.2), -100 + 20 * f(u(3, 8)), hu)  # fat
    hu = torch.where(f(u(20, 60)) > u(0.8, 1.6), 150 + 80 * torch.rand(1, generator=g, device=dev).item() + 20 * f(5), hu)  # contrast-filled structures
    lung = f(u(30, 80)) > u(-0.6, 0.9)
    paren = -860 + 40 * f(u(3, 10)) + 60 * f(u(15, 40)).clamp_min(0) * u(0, 1)  # parenchyma, with denser patches
    paren = torch.where(f(u(2, 6)) > u(1.6, 2.6), torch.full_like(paren, -960.0), paren)  # emphysema-like holes
    hu = torch.where(lung, paren, hu)
    for s, w, val in ((u(6, 14), u(0.12, 0.25), 40.0), (u(10, 25), u(0.1, 0.2), 40.0), (u(8, 20), u(0.08, 0.16), -900.0)):
        tube = (f(s).abs() < w) & (f(s).abs() < w)  # crossing thin sheets: branching tubes (vessels, airways)
        hu = torch.where(lung & tube, torch.full_like(hu, val) + 20 * f(4), hu)
    zz, yy, xx = torch.meshgrid(*[torch.arange(n, device=dev, dtype=torch.float32) * s for n, s in zip(shape, spacing)], indexing="ij")
    for _ in range(int(u(0, 6))):  # nodules and masses
        c = [u(0, n * s) for n, s in zip(shape, spacing)]
        r = u(2, 15)
        hu = torch.where(((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) < r * r, 40 + 30 * f(3), hu)
    bone = (f(u(15, 40)) - u(1.0, 1.6)).abs() < u(0.08, 0.2)
    hu = torch.where(bone, u(500, 1100) + 100 * f(3), hu)  # cortical shells
    hu = torch.where(f(u(15, 40)) > u(1.8, 2.4), 250 + 80 * f(4), hu)  # cancellous bone
    hu = torch.where(f(u(2, 4)) > u(2.6, 3.2), u(300, 900) + 0 * hu, hu)  # calcifications
    cy, cx = u(0.3, 0.7) * shape[1] * spacing[1], u(0.3, 0.7) * shape[2] * spacing[2]
    ay, ax = u(100, 400), u(150, 500)
    body = ((yy - cy) / ay) ** 2 + ((xx - cx) / ax) ** 2 + 0.15 * f(40) < 1
    hu = torch.where(body, hu, -1000 + 5 * f(5))  # air outside the body
    hu = hu[None, None]
    k = torch.tensor([0.25, 0.5, 0.25], device=dev)  # mild blur of the reconstruction
    for ax_ in range(3):
        sh = [1, 1, 1, 1, 1]
        sh[2 + ax_] = 3
        pad = [0] * 6
        pad[2 * (2 - ax_)], pad[2 * (2 - ax_) + 1] = 1, 1
        hu = F.conv3d(F.pad(hu, pad, mode="replicate"), k.view(sh))
    return hu[0, 0] + u(5, 25) * torch.randn(shape, generator=g, device=dev)


def pseudo_chest(shape, spacing, seed, dev="cuda", info=None):
    """Procedural chest phantom in HU: body wall, ribs, spine, two lungs (vessels, airways, disease patterns), heart,
    aorta, trachea and the upper abdomen. Every size, position, intensity and texture is drawn at random, and all
    boundaries are warped by smooth random fields. The crop may show any part of the body. If info is a dict, it receives
    the patterns that were drawn (the same draws are made either way)."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, device=dev).item()
    f = lambda s: field(shape, s, spacing, g, dev)
    Z, Y, X = [n * s for n, s in zip(shape, spacing)]
    zz, yy, xx = torch.meshgrid(*[(torch.arange(n, device=dev, dtype=torch.float32) + 0.5) * s for n, s in zip(shape, spacing)], indexing="ij")
    cy, cx = Y / 2 + u(-0.3, 0.3) * Y, X / 2 + u(-0.3, 0.3) * X
    ay, ax = u(80, 140), u(120, 190)  # body semi-axes (anterior-posterior, left-right), mm
    side = 1.0 if u(0, 1) < 0.5 else -1.0  # mirror left and right
    ny = (yy + 6 * f(u(30, 80)) - cy) / ay  # warped body coordinates, -1 anterior, +1 posterior
    nx = side * (xx + 6 * f(u(30, 80)) - cx) / ax
    r = (ny ** 2 + nx ** 2).sqrt()
    top = u(-0.4, 0.2) * Z  # lung apex (may lie outside the crop)
    dia = top + u(170, 290)  # diaphragm dome
    hu = -1000 + 5 * f(5)
    fat = u(0.04, 0.16)
    hu = torch.where(r < 1, -100 + 15 * f(u(3, 8)), hu)  # subcutaneous fat
    inner = r < 1 - fat
    hu = torch.where(inner, 45 + 12 * f(u(3, 8)), hu)  # muscle and soft tissue
    hu = torch.where(inner & (f(u(15, 30)) > u(0.6, 1.4)), -90 + 15 * f(4), hu)  # inner fat
    rr = 1 - fat - u(0.05, 0.09)  # ribs: thin bone arcs, periodic along z
    band = torch.cos(2 * math.pi * (zz + 25 * nx.abs() - u(0, 30)) / u(22, 32)) > u(0.3, 0.6)
    ribs = ((r - rr).abs() < u(0.02, 0.035)) & band & ((nx.abs() > 0.15) | (ny > 0)) & (zz < dia + 60)
    hu = torch.where(ribs, u(350, 800) + 80 * f(3), hu)
    hu = torch.where(((r - rr).abs() < 0.03) & (nx.abs() < 0.08) & (ny < -0.6), u(250, 500) + 0 * hu, hu)  # sternum
    lz = ((zz - (top + dia) / 2) / ((dia - top) / 2)) ** 2
    lung = torch.zeros_like(hu, dtype=torch.bool)
    for s_ in (1.0, -1.0):
        lx, sx, ly, sy = s_ * u(0.36, 0.5), u(0.26, 0.38), u(-0.05, 0.12), u(0.5, 0.72)
        lung |= ((nx - lx) / sx) ** 2 + ((ny - ly) / sy) ** 2 + lz < 1
    lung &= inner
    paren = -860 + 35 * f(u(3, 10)) + 50 * (ny + 1) * u(0, 1)  # parenchyma, denser towards the dependent side
    lab, nl = {}, max(int(lung.sum()), 1)

    def mark(k, m):  # pattern present if it covers at least 0.5% of the lung in the crop
        lab[k] = max(lab.get(k, 0), int((m & lung).sum() >= 0.005 * nl and lung.any()))
    for s, w, val in ((u(6, 14), u(0.12, 0.25), 40.0), (u(10, 25), u(0.1, 0.2), 40.0), (u(8, 20), u(0.08, 0.16), -930.0)):
        paren = torch.where((f(s).abs() < w) & (f(s).abs() < w), val + 20 * f(4), paren)  # vessels and airways
    if u(0, 1) < 0.3:
        m = f(u(2, 6)) > u(1.5, 2.4)
        mark("emphysema", m)
        paren = torch.where(m, -970 + 10 * f(3), paren)  # emphysema
    if u(0, 1) < 0.3:
        m = f(u(15, 40)) > u(0.8, 1.6)
        mark("ground_glass", m)
        paren = torch.where(m, u(-700, -450) + 40 * f(4), paren)  # ground glass
    if u(0, 1) < 0.25:
        m = f(u(15, 40)) > u(1.0, 1.8)
        mark("consolidation", m)
        paren = torch.where(m, u(-60, 50) + 20 * f(4), paren)  # consolidation
    for _ in range(int(u(0, 5))):  # nodules and masses
        c_ = [u(0, Z), u(0, Y), u(0, X)]
        rad = u(2, 18)
        ic = [min(int(c_[k] / spacing[k]), shape[k] - 1) for k in range(3)]
        k_ = "small_nodule" if rad < 6 else "large_nodule"
        lab[k_] = max(lab.get(k_, 0), int(lung[ic[0], ic[1], ic[2]].item()))
        paren = torch.where(((zz - c_[0]) ** 2 + (yy - c_[1]) ** 2 + (xx - c_[2]) ** 2) < rad * rad, 40 + 25 * f(3), paren)
    if u(0, 1) < 0.2:
        m = ny > u(0.45, 0.8)
        mark("effusion", m)
        paren = torch.where(m, u(0, 25) + 8 * f(5), paren)  # pleural effusion
    hu = torch.where(lung, paren, hu)
    blood = u(30, 60) if u(0, 1) < 0.4 else u(140, 320)  # without or with contrast
    hz = u(45, 75)
    heart = ((nx - u(-0.15, 0.1)) / u(0.25, 0.38)) ** 2 + ((ny - u(-0.4, -0.15)) / u(0.25, 0.4)) ** 2 + ((zz - dia + u(30, 70)) / hz) ** 2 < 1
    hu = torch.where(heart & inner, blood + 15 * f(4), hu)
    vessel = heart & inner
    ra = u(0.08, 0.12)
    for ay_, below in ((u(0.1, 0.3), 1e9), (u(-0.35, -0.2), top + u(80, 130))):  # descending aorta, ascending aorta
        tube = ((nx - u(-0.05, 0.12)) ** 2 + (ny - ay_) ** 2 < ra ** 2) & (zz < below) & (zz > top + u(30, 60))
        hu = torch.where(tube & inner, blood + 10 * f(3), hu)
        vessel = vessel | (tube & inner)
    if info is not None:
        info.update({k: lab.get(k, 0) for k in ("emphysema", "ground_glass", "consolidation", "effusion", "small_nodule", "large_nodule")})
        info["contrast"] = int(blood > 100 and bool(vessel.any()))
    trach = ((nx - u(-0.03, 0.03)) ** 2 + (ny - u(-0.2, 0.0)) ** 2 < u(0.05, 0.07) ** 2) & (zz < top + u(50, 100))
    hu = torch.where(trach & inner, -1000 + 10 * f(3), hu)
    sp = ((nx - u(-0.03, 0.03)) ** 2 + (ny - u(0.6, 0.72)) ** 2) / u(0.12, 0.16) ** 2
    disc = torch.cos(2 * math.pi * (zz - u(0, 30)) / u(26, 34)) > u(0.75, 0.9)
    hu = torch.where((sp < 1) & inner, torch.where(disc, 80 + 10 * f(3), u(180, 300) + 40 * f(3)), hu)  # vertebrae and discs
    hu = torch.where((sp > 0.75) & (sp < 1) & inner & ~disc, u(500, 900) + 0 * hu, hu)  # cortex
    belly = (zz > dia - 40 * (1 - nx.abs()).clamp_min(0)) & inner & ~lung & (sp > 1.2)
    hu = torch.where(belly & (nx > u(-0.2, 0.1)), u(50, 70) + 10 * f(5) + (blood - 40) * 0.3, hu)  # liver
    hu = torch.where(belly & (nx < -0.2) & (f(u(20, 40)) > u(0.5, 1.2)), -1000 + 10 * f(3), hu)  # gas in the stomach
    hu = torch.where(inner & (f(u(2, 4)) > u(2.7, 3.2)), u(300, 900) + 0 * hu, hu)  # calcifications
    hu = hu + u(4, 18) * torch.randn(shape, generator=g, device=dev)  # noise, correlated by the blur below
    hu = hu[None, None]
    k = torch.tensor([0.25, 0.5, 0.25], device=dev)
    for a_ in range(3):
        sh, pad = [1, 1, 1, 1, 1], [0] * 6
        sh[2 + a_] = 3
        pad[2 * (2 - a_)], pad[2 * (2 - a_) + 1] = 1, 1
        hu = F.conv3d(F.pad(hu, pad, mode="replicate"), k.view(sh))
    return hu[0, 0]
