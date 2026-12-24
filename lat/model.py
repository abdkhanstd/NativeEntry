"""Evidence aggregator and acquisition policy over cached region features."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Fourier3D(nn.Module):
    """Coordinates in [0,1]^3 -> d-dim embedding (fixed frequencies + linear)."""

    def __init__(self, d, n_freq=8):
        super().__init__()
        self.register_buffer("f", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.lin = nn.Linear(3 * 2 * n_freq, d)

    def forward(self, p):
        x = p[..., None] * self.f  # (...,3,F)
        return self.lin(torch.cat([x.sin(), x.cos()], -1).flatten(-2))


def enc_layer(d, h, drop):
    return nn.TransformerEncoderLayer(d, h, 4 * d, drop, batch_first=True, norm_first=True)


def dec_layer(d, h, drop):
    return nn.TransformerDecoderLayer(d, h, 4 * d, drop, batch_first=True, norm_first=True)


class TokenEmbed(nn.Module):
    """Embeds glance tokens and region tokens with position and type."""

    def __init__(self, C, d, gpos, rpos):
        super().__init__()
        self.in_g = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, d))
        self.in_r = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, d))
        self.pos = Fourier3D(d)
        self.ttype = nn.Embedding(4, d)
        self.register_buffer("gpos", gpos, persistent=False)  # (G,3)
        self.register_buffer("rpos", rpos, persistent=False)  # (K,S,3)
        gt = torch.zeros(gpos.shape[0], dtype=torch.long)
        gt[-1] = 1
        rt = torch.full(rpos.shape[:2], 2, dtype=torch.long)
        rt[:, -1] = 3
        self.register_buffer("gt", gt, persistent=False)
        self.register_buffer("rt", rt, persistent=False)

    def glance(self, g):
        return self.in_g(g.float()) + self.pos(self.gpos) + self.ttype(self.gt)

    def regions(self, r):  # (B,K,S,C) -> (B,K,S,d)
        return self.in_r(r.float()) + self.pos(self.rpos) + self.ttype(self.rt)


class Aggregator(nn.Module):
    """Coordinate-aware evidence memory -> 18 label logits through label queries."""

    def __init__(self, gpos, rpos, C=512, d=256, heads=4, L_enc=2, L_dec=2, n_labels=18, drop=0.1):
        super().__init__()
        self.emb = TokenEmbed(C, d, gpos, rpos)
        self.enc = nn.TransformerEncoder(enc_layer(d, heads, drop), L_enc)
        self.q = nn.Parameter(torch.randn(n_labels, d) * .02)
        self.dec = nn.TransformerDecoder(dec_layer(d, heads, drop), L_dec)
        self.norm = nn.LayerNorm(d)
        self.w = nn.Parameter(torch.randn(n_labels, d) * .02)
        self.b = nn.Parameter(torch.zeros(n_labels))

    def memory(self, glance, regions, mask):
        """glance (B,G,C), regions (B,K,S,C) or None, mask (B,K) bool (True = acquired)."""
        g = self.emb.glance(glance)
        if regions is None:
            return g, None
        B, K, S, _ = regions.shape
        r = self.emb.regions(regions).flatten(1, 2)
        pad = torch.cat([torch.zeros(B, g.shape[1], dtype=torch.bool, device=g.device),
                         (~mask).repeat_interleave(S, 1)], 1)
        return torch.cat([g, r], 1), pad

    def forward(self, glance, regions=None, mask=None, return_state=False):
        mem, pad = self.memory(glance, regions, mask)
        mem = self.enc(mem, src_key_padding_mask=pad)
        q = self.q.expand(mem.shape[0], -1, -1)
        h = self.norm(self.dec(q, mem, memory_key_padding_mask=pad))
        logits = (h * self.w).sum(-1) + self.b
        if return_state:
            return logits, mem, pad
        return logits


class EvidenceAgg(nn.Module):
    """Additive evidence aggregator: every acquired region adds its own learned evidence term.

    s = f_G(G) + sum_k m_k (A_k phi(R_k) + a_k);  logits = s, or H(GELU(s)) with a hidden layer.
    f_G is linear on the pooled glance (arch "evidence") or the transformer aggregator applied to the
    glance tokens alone (arch "hybrid"). phi(R_k) = mean of the region's sub-tokens and its max token.
    """

    def __init__(self, gpos, rpos, C=512, d=256, n_labels=18, hidden=0, drop=0.2, glance_tf=False):
        super().__init__()
        K = rpos.shape[0]
        out = hidden or n_labels
        self.glance_tf = glance_tf
        if glance_tf:
            self.gnet = Aggregator(gpos, rpos, C=C, d=d, n_labels=out)
        else:
            self.ng = nn.LayerNorm(2 * C, elementwise_affine=False)
            self.g = nn.Linear(2 * C, out)
        self.nr = nn.LayerNorm(2 * C, elementwise_affine=False)
        self.r = nn.Parameter(torch.randn(K, 2 * C, out) * 0.01)
        self.rb = nn.Parameter(torch.zeros(K, out))
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, n_labels)) if hidden else None

    def region_evidence(self, regions):
        r = regions.float()
        x = self.drop(self.nr(torch.cat([r[:, :, :-1].mean(2), r[:, :, -1]], -1)))  # (B,K,2C)
        return torch.einsum("bki,kio->bko", x, self.r) + self.rb  # (B,K,out)

    def forward(self, glance, regions=None, mask=None):
        if self.glance_tf:
            s = self.gnet(glance)
        else:
            g = glance.float()
            s = self.g(self.drop(self.ng(torch.cat([g[:, :-1].mean(1), g[:, -1]], -1))))
        if regions is not None and mask is not None:
            s = s + (self.region_evidence(regions) * mask[..., None].float()).sum(1)
        return self.head(s) if self.head is not None else s


def build_agg(a, grid):
    """Aggregator from saved training arguments (dict)."""
    from lat.data import positions
    gpos, rpos = positions(grid)
    arch = a.get("arch", "transformer")
    if arch == "transformer":
        return Aggregator(gpos, rpos, d=a["d"])
    return EvidenceAgg(gpos, rpos, d=a["d"], hidden=a.get("hidden", 0), drop=a.get("drop", 0.2),
                       glance_tf=(arch == "hybrid"))


class Policy(nn.Module):
    """Scores every candidate region with a net value Q_k - price * cost_k; STOP has value 0.

    Inputs: glance tokens, acquired region tokens (memory), the glance preview of each
    candidate region, the aggregator's current label probabilities, the price of compute
    and the remaining hard budget.
    """

    def __init__(self, gpos, rpos, rcent, C=512, d=192, heads=4, L_enc=2, L_dec=2, n_labels=18, drop=0.1):
        super().__init__()
        self.emb = TokenEmbed(C, d, gpos, rpos)
        self.enc = nn.TransformerEncoder(enc_layer(d, heads, drop), L_enc)
        self.in_p = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, d))
        self.pos = Fourier3D(d)
        self.register_buffer("rcent", rcent, persistent=False)  # (K,3)
        self.ctx = nn.Sequential(nn.Linear(n_labels + 4, d), nn.GELU(), nn.Linear(d, d))
        self.dec = nn.TransformerDecoder(dec_layer(d, heads, drop), L_dec)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.cand_flag = nn.Embedding(2, d)  # 0 = still a candidate, 1 = already acquired

    def encode_memory(self, glance, regions, mask, use_memory=True):
        g = self.emb.glance(glance)
        if use_memory:
            B, K, S, _ = regions.shape
            r = self.emb.regions(regions).flatten(1, 2)
            pad = torch.cat([torch.zeros(B, g.shape[1], dtype=torch.bool, device=g.device),
                             (~mask).repeat_interleave(S, 1)], 1)
            mem = torch.cat([g, r], 1)
        else:
            mem, pad = g, None
        return self.enc(mem, src_key_padding_mask=pad), pad

    def forward(self, glance, regions, preview, mask, probs, log_price, budget_frac, step_frac,
                use_memory=True, freeze_memory=False):
        if freeze_memory:
            with torch.no_grad():
                mem, pad = self.encode_memory(glance, regions, mask, use_memory)
        else:
            mem, pad = self.encode_memory(glance, regions, mask, use_memory)
        c = torch.cat([probs, log_price[:, None], budget_frac[:, None], step_frac[:, None],
                       mask.float().mean(1, keepdim=True)], 1)
        cand = self.in_p(preview.float()) + self.pos(self.rcent) + self.ctx(c)[:, None] \
            + self.cand_flag(mask.long())
        h = self.dec(cand, mem, memory_key_padding_mask=pad)
        return self.head(h).squeeze(-1)  # (B,K) predicted loss reduction (one-step or Q)
