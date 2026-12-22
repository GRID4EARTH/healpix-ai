"""The embedder: a vision transformer on the tokens of a HEALPix cell.

* every group (native resolution) has its own linear patch embedding; they are summed;
* the position of a token inside the image enters the attention as a rotary encoding of its
  true east and north offsets, so any subset of tokens is a valid input;
* the cell id and the date enter as two extra tokens, each replaced by a learned "unknown"
  token when it is not given.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import EmbedConfig


class CellIdEncoder(nn.Module):
    """A NESTED id as its own hierarchy: base cell, then one digit 0-3 per level.

    The sum of one learned vector per digit is a lossless code of the id, and neighbours that
    share their first digits share most of it.  ``depth`` (per sample) keeps the digits down to
    that level only: the same id, known less precisely.
    """

    def __init__(self, level: int, dim: int):
        super().__init__()
        self.level = int(level)
        self.base = nn.Embedding(12, dim)
        self.digit = nn.Embedding(4 * max(self.level, 1), dim)
        nn.init.normal_(self.base.weight, std=0.02)
        nn.init.normal_(self.digit.weight, std=0.02)

    def forward(self, ids, depth=None):
        lv = torch.arange(self.level, device=ids.device)
        dig = (ids[:, None] >> (2 * (self.level - 1 - lv))) & 3
        e = self.digit(dig + 4 * lv)                                    # [B, level, dim]
        if depth is not None:
            e = e * (lv < depth[:, None])[..., None]
        return self.base(ids >> (2 * self.level)) + e.sum(1)


class DateEncoder(nn.Module):
    """Years since 1970 and day of year; the day enters by its annual and semi-annual phases."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, year, doy):
        a = 2 * math.pi * (doy.float() - 1) / 365.25
        f = torch.stack([(year.float() - 50) / 10, a.sin(), a.cos(), (2 * a).sin(), (2 * a).cos()], -1)
        return self.net(f)


class GroupTokenizer(nn.Module):
    """Normalises the channels and embeds the pixels of all the groups into one token."""

    def __init__(self, shapes: dict, dim: int):
        super().__init__()
        self.names = list(shapes)
        self.proj = nn.ModuleDict({n: nn.Linear(c * p * p, dim) for n, (c, p) in shapes.items()})
        self.valid = nn.ModuleDict({n: nn.Linear(c, dim, bias=False) for n, (c, _) in shapes.items()})
        for n, (c, _) in shapes.items():
            self.register_buffer("mean_" + n, torch.zeros(c))
            self.register_buffer("std_" + n, torch.ones(c))

    def set_statistics(self, stats: dict):
        for n in self.names:
            getattr(self, "mean_" + n).copy_(torch.as_tensor(stats[n]["mean"]))
            getattr(self, "std_" + n).copy_(torch.as_tensor(stats[n]["std"]).clamp_min(1e-6))

    def normalise(self, x: dict) -> dict:
        """``{group: [B, T, C, N, N]}`` raw, NaN allowed -> normalised float32, NaN kept."""
        return {n: (x[n].float() - getattr(self, "mean_" + n)[:, None, None])
                / getattr(self, "std_" + n)[:, None, None] for n in self.names}

    def forward(self, x: dict):
        out = 0
        for n in self.names:
            ok = torch.isfinite(x[n])
            v = torch.where(ok, x[n], 0.0).clamp(-10, 10)
            out = out + self.proj[n](v.flatten(2)) + self.valid[n](1 - ok.float().mean((-1, -2)))
        return out


def rotary(xy, head_dim: int, max_period: float = 100.0):
    """Cosine and sine of the 2-D rotary encoding, ``[B, 1, T, head_dim]``."""
    q = head_dim // 4
    w = 2 * math.pi / max_period ** (torch.arange(q, device=xy.device) / max(q - 1, 1)) / 2
    a = (xy.float()[..., None] * w).flatten(-2)                          # [B, T, head_dim / 2]
    a = torch.cat([a, a], -1)[:, None]
    return a.cos(), a.sin()


def _rotate(x, cs):
    c, s = cs
    k = x.shape[2] - c.shape[2]                                          # leading tokens have no position
    h, t = x[:, :, :k], x[:, :, k:]
    a, b = t.chunk(2, -1)
    return torch.cat([h, (t * c + torch.cat([-b, a], -1) * s).to(x.dtype)], 2)


class Block(nn.Module):
    def __init__(self, dim, heads, drop_path=0.0, mlp=4.0):
        super().__init__()
        self.h, self.p = heads, drop_path
        self.n1, self.n2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(mlp * dim)), nn.GELU(), nn.Linear(int(mlp * dim), dim))
        self.g1, self.g2 = nn.Parameter(torch.full((dim,), 1e-2)), nn.Parameter(torch.full((dim,), 1e-2))

    def _drop(self, x):
        if not self.training or self.p == 0:
            return x
        return x * (torch.rand(x.shape[0], 1, 1, device=x.device) >= self.p) / (1 - self.p)

    def forward(self, x, cs):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(_rotate(q, cs), _rotate(k, cs), v)
        x = x + self._drop(self.g1 * self.out(y.transpose(1, 2).reshape(B, T, D)))
        return x + self._drop(self.g2 * self.mlp(self.n2(x)))


class HealpixEmbedder(nn.Module):
    """``forward`` returns ``(image embedding [B, dim], token embeddings [B, T, dim])``."""

    def __init__(self, cfg: EmbedConfig):
        super().__init__()
        if cfg.dim % cfg.heads or (cfg.dim // cfg.heads) % 4:
            raise ValueError("dim / heads must be a multiple of 4.")
        self.cfg = cfg
        self.tokenizer = GroupTokenizer(cfg.group_shapes(), cfg.dim)
        self.cell = CellIdEncoder(cfg.image_level, cfg.dim)
        self.date = DateEncoder(cfg.dim)
        # cls, registers, unknown cell, unknown date, masked token
        self.lead = nn.Parameter(torch.randn(1 + cfg.registers, cfg.dim) * 0.02)
        self.unknown = nn.Parameter(torch.randn(2, cfg.dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(cfg.dim))
        rates = torch.linspace(0, cfg.drop_path, cfg.depth).tolist()
        self.blocks = nn.ModuleList([Block(cfg.dim, cfg.heads, r) for r in rates])
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)

    def forward(self, x: dict, xy, image_id=None, year=None, doy=None, *, cell_depth=None, date_known=None,
                mask=None):
        """``x``: normalised groups; ``xy``: ``[B, T, 2]`` token offsets.

        ``image_id`` / ``year`` and ``doy``: leave them out when unknown.  ``cell_depth``: level
        down to which each id is known (-1: unknown).  ``date_known``, ``mask``: booleans.
        """
        t = self.tokenizer(x)
        B = t.shape[0]
        if mask is not None:
            t = torch.where(mask[..., None], self.mask_token.to(t.dtype), t)
        cell, date = self.unknown[0].expand(B, -1), self.unknown[1].expand(B, -1)
        if image_id is not None and self.cfg.use_cell_id:
            e = self.cell(image_id, cell_depth)
            cell = e if cell_depth is None else torch.where(cell_depth[:, None] >= 0, e, cell)
        if year is not None and self.cfg.use_date:
            e = self.date(year, doy)
            date = e if date_known is None else torch.where(date_known[:, None], e, date)
        lead = torch.cat([self.lead.expand(B, -1, -1), cell[:, None], date[:, None]], 1)
        h = torch.cat([lead.to(t.dtype), t], 1)
        cs = rotary(xy, self.cfg.dim // self.cfg.heads)
        for b in self.blocks:
            h = b(h, cs)
        h = self.norm(h)
        return h[:, 0], h[:, lead.shape[1]:]

    @torch.no_grad()
    def embed(self, batch: dict, use_meta: bool = True):
        """Embeddings of a raw batch of :class:`~healpix_ai.embedding.data.TokenDataset`."""
        dev = self.mask_token.device
        x = self.tokenizer.normalise({n: batch[n].to(dev) for n in self.tokenizer.names})
        meta = {k: batch[k].to(dev) for k in ("image_id", "year", "doy")} if use_meta else {}
        return self(x, batch["xy"].to(dev), **meta)

    def save(self, path, **extra):
        from dataclasses import asdict
        torch.save({"config": asdict(self.cfg), "model": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu") -> "HealpixEmbedder":
        ck = torch.load(path, map_location=device, weights_only=True)
        m = cls(EmbedConfig(**ck["config"])).to(device)
        m.load_state_dict(ck["model"])
        return m.eval()
