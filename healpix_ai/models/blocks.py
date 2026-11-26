"""Building blocks on the full sphere at a HEALPix level (NESTED).

Every spatial operation is a healpix-analyse layer: ``HealPixConv`` (gauge
convolution, 3x3 stencil), ``HealPixConv(stride=2)`` to go one level
coarser, ``HealPixConvTranspose`` (its adjoint) to go one level finer,
``HealPixGroupNorm`` for the normalisation.  Tensors are ``[B, C, N]`` with
``N = 12 * 4**level``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from healpix_analyse import (
    HealPixConv,
    HealPixConvTranspose,
    HealPixGroupNorm,
    healpix_positional_encoding,
)


def _groups(c: int, g: int = 8) -> int:
    while c % g:
        g //= 2
    return max(g, 1)


class FiLM(nn.Module):
    """Per-channel scale and shift from a conditioning vector [B, D]."""

    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.lin = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, h, cond):
        s, b = self.lin(cond).unsqueeze(-1).chunk(2, dim=1)
        return h * (1 + s) + b


class ConvNormAct(nn.Module):
    def __init__(self, level, c_in, c_out, cond_dim=0, missing="centre", device=None):
        super().__init__()
        self.conv = HealPixConv(level, c_in, c_out, kernel_sz=3, missing=missing, device=device)
        self.norm = HealPixGroupNorm(_groups(c_out), c_out, device=device)
        self.film = FiLM(cond_dim, c_out) if cond_dim else None
        self.act = nn.GELU()

    def forward(self, x, cond=None):
        h = self.norm(self.conv(x))
        if self.film is not None:
            h = self.film(h, cond)
        return self.act(h)


class ResBlock(nn.Module):
    def __init__(self, level, c, cond_dim=0, device=None):
        super().__init__()
        self.a = ConvNormAct(level, c, c, cond_dim, device=device)
        self.b = ConvNormAct(level, c, c, cond_dim, device=device)

    def forward(self, x, cond=None):
        return x + self.b(self.a(x, cond), cond)


class Down(nn.Module):
    """level -> level - 1, learned (strided gauge convolution)."""

    def __init__(self, level, c_in, c_out, device=None):
        super().__init__()
        self.conv = HealPixConv(level, c_in, c_out, kernel_sz=3, stride=2, device=device)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    """level - 1 -> level, the adjoint of a strided convolution at ``level``."""

    def __init__(self, level, c_in, c_out, device=None):
        super().__init__()
        self.conv = HealPixConvTranspose(level, c_in, c_out, kernel_sz=3, device=device)

    def forward(self, x):
        return self.conv(x)


class PositionalEncoding(nn.Module):
    """Fixed [F, N] encoding of the cell positions, broadcast over the batch."""

    def __init__(self, level, n_frequencies=2, device=None):
        super().__init__()
        pe = healpix_positional_encoding(level, n_frequencies=n_frequencies, device=device)
        self.register_buffer("pe", torch.as_tensor(pe, dtype=torch.float32), persistent=False)

    @property
    def channels(self):
        return self.pe.shape[0]

    def forward(self, batch: int):
        return self.pe.unsqueeze(0).expand(batch, -1, -1)


def noise_embedding(c_noise: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding [B, dim] of a scalar per sample (as in EDM, c_noise = ln(sigma) / 4)."""
    half = dim // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=c_noise.device) / half)
    a = c_noise.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], dim=1)
