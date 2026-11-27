"""Interchangeable spatial operators for the latent-dynamics forecaster.

The forecaster of :mod:`healpix_ai.models.operator_forecaster` is written once
against this interface; only the spatial operator changes between families, so
that a comparison at matched parameter counts isolates the operator:

``gauge``  gauge-equivariant convolution on HEALPix (``HealPixConv``, 3x3 stencil
           in the local frame of each cell, 9 weights per input/output pair);
``gcn``    isotropic graph convolution on the HEALPix neighbour graph:
           y_i = W_s x_i + W_n mean_{j in N(i)} x_j (2 weights per pair);
``gat``    graph attention on the same graph (multi-head, attention from the
           node features only: no geometry on the edges);
``flat``   planar 3x3 convolution on a latitude-longitude grid (circular padding
           in longitude), the fields being projected from and back to HEALPix.

Every family uses the same resampling (mean of the 4 NESTED children / of 2x2
grid pixels, nearest-parent up-sampling) followed by a 1x1 channel mixing, the
same GroupNorm and GELU.  Internal layouts: ``[B, C, N]`` on HEALPix,
``[B, C, H, W]`` for ``flat`` with H = 2 * 2**level, W = 4 * 2**level.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import grid

FAMILIES = ("gauge", "gcn", "gat", "flat")


class Pointwise(nn.Module):
    """1x1 channel mixing for any layout [B, C, ...]."""

    def __init__(self, cin, cout, bias=True):
        super().__init__()
        self.lin = nn.Linear(cin, cout, bias=bias)

    def forward(self, x):
        return self.lin(x.movedim(1, -1)).movedim(-1, 1)


def _neighbours(level: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, 8] NESTED neighbour indices (missing -> the cell itself) and their validity."""
    from healpix_geo import nested
    nb = np.asarray(nested.neighbours(grid.cell_ids(level), int(level)), dtype=np.int64)
    valid = nb >= 0
    self_ids = np.arange(nb.shape[0])[:, None].repeat(8, 1)
    nb = np.where(valid, nb, self_ids)
    return (torch.as_tensor(nb, device=device), torch.as_tensor(valid, dtype=torch.float32, device=device))


class GraphConv(nn.Module):
    def __init__(self, level, cin, cout, device=None):
        super().__init__()
        idx, valid = _neighbours(level, device)
        self.register_buffer("idx", idx, persistent=False)
        self.register_buffer("w", valid / valid.sum(1, keepdim=True), persistent=False)
        self.self_lin = Pointwise(cin, cout)
        self.nb_lin = Pointwise(cin, cout, bias=False)

    def forward(self, x):                                   # [B, C, N]
        nb = x[:, :, self.idx]                              # [B, C, N, 8]
        mean = (nb * self.w).sum(-1)
        return self.self_lin(x) + self.nb_lin(mean)


class GraphAttention(nn.Module):
    """GAT over the cell and its 8 neighbours; attention from the features only."""

    def __init__(self, level, cin, cout, heads=4, device=None):
        super().__init__()
        heads = math.gcd(heads, cout)
        idx, valid = _neighbours(level, device)
        n = idx.shape[0]
        self.register_buffer("idx", torch.cat([torch.arange(n, device=idx.device)[:, None], idx], 1),
                             persistent=False)
        self.register_buffer("valid", torch.cat([torch.ones(n, 1, device=idx.device), valid], 1) > 0,
                             persistent=False)
        self.h, self.d = heads, cout // heads
        self.lin = Pointwise(cin, cout, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.d) / math.sqrt(self.d))
        self.a_dst = nn.Parameter(torch.randn(heads, self.d) / math.sqrt(self.d))
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x):                                   # [B, C, N]
        B, _, N = x.shape
        h = self.lin(x).view(B, self.h, self.d, N)          # [B, H, D, N]
        s_dst = torch.einsum("bhdn,hd->bhn", h, self.a_dst)
        s_src = torch.einsum("bhdn,hd->bhn", h, self.a_src)
        e = F.leaky_relu(s_dst[..., None] + s_src[:, :, self.idx], 0.2)   # [B, H, N, 9]
        e = e.masked_fill(~self.valid, float("-inf"))
        a = torch.softmax(e, dim=-1)
        out = (h[:, :, :, self.idx] * a[:, :, None]).sum(-1)               # [B, H, D, N]
        return out.reshape(B, self.h * self.d, N) + self.bias[None, :, None]


class GaugeConv(nn.Module):
    def __init__(self, level, cin, cout, device=None):
        super().__init__()
        from healpix_analyse import HealPixConv
        self.conv = HealPixConv(level, cin, cout, kernel_sz=3, device=device)

    def forward(self, x):
        return self.conv(x)


class FlatConv(nn.Module):
    def __init__(self, level, cin, cout, device=None):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=0)

    def forward(self, x):                                   # [B, C, H, W]
        x = F.pad(x, (1, 1, 0, 0), mode="circular")         # longitude wraps
        x = F.pad(x, (0, 0, 1, 1), mode="replicate")        # no wrap over the poles
        return self.conv(x)


class _Resample(nn.Module):
    def __init__(self, fn, cin, cout):
        super().__init__()
        self.fn, self.mix = fn, Pointwise(cin, cout)

    def forward(self, x):
        return self.mix(self.fn(x))


def _hp_down(x):
    return x.unflatten(-1, (x.shape[-1] // 4, 4)).mean(-1)


def _hp_up(x):
    return x.repeat_interleave(4, dim=-1)


def _grid_down(x):
    return F.avg_pool2d(x, 2)


def _grid_up(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


class HealpixToGrid(nn.Module):
    """[B, C, N] -> [B, C, H, W]: value of the HEALPix cell under each grid pixel centre."""

    def __init__(self, level, device=None):
        super().__init__()
        H, W = 2 * 2 ** level, 4 * 2 ** level
        lat = 90.0 - (np.arange(H) + 0.5) * 180.0 / H
        lon = (np.arange(W) + 0.5) * 360.0 / W
        LON, LAT = np.meshgrid(lon, lat)
        ids = grid.lonlat_to_cell(LON.ravel(), LAT.ravel(), level)
        self.register_buffer("ids", torch.as_tensor(ids, device=device), persistent=False)
        self.H, self.W = H, W

    def forward(self, x):
        return x[..., self.ids].unflatten(-1, (self.H, self.W))


class GridToHealpix(nn.Module):
    """[B, C, H, W] -> [B, C, N]: bilinear value of the grid at each cell centre."""

    def __init__(self, level, device=None):
        super().__init__()
        H, W = 2 * 2 ** level, 4 * 2 ** level
        lon, lat = grid.lonlat(level)
        fi = (90.0 - lat) * H / 180.0 - 0.5                 # fractional row
        fj = np.mod(lon, 360.0) * W / 360.0 - 0.5           # fractional column
        i0 = np.clip(np.floor(fi), 0, H - 1)
        i1 = np.clip(i0 + 1, 0, H - 1)
        wi = np.clip(fi - i0, 0.0, 1.0)
        j0 = np.floor(fj)
        wj = fj - j0
        j0m, j1m = np.mod(j0, W), np.mod(j0 + 1, W)
        idx = np.stack([i0 * W + j0m, i0 * W + j1m, i1 * W + j0m, i1 * W + j1m]).astype(np.int64)
        w = np.stack([(1 - wi) * (1 - wj), (1 - wi) * wj, wi * (1 - wj), wi * wj]).astype(np.float32)
        self.register_buffer("idx", torch.as_tensor(idx, device=device), persistent=False)
        self.register_buffer("w", torch.as_tensor(w, device=device), persistent=False)

    def forward(self, x):
        flat = x.flatten(-2)                                # [B, C, H*W]
        return (flat[..., self.idx] * self.w).sum(-2)       # [B, C, N]


class Ops:
    """Factory of the layers of one family."""

    def __init__(self, family: str, device=None):
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        self.family, self.device = family, device
        self._proj = {}

    @property
    def is_flat(self):
        return self.family == "flat"

    def local(self, level, cin, cout):
        cls = {"gauge": GaugeConv, "gcn": GraphConv, "gat": GraphAttention, "flat": FlatConv}[self.family]
        return cls(level, cin, cout, device=self.device)

    def down(self, level, cin, cout):
        return _Resample(_grid_down if self.is_flat else _hp_down, cin, cout)

    def up(self, level, cin, cout):
        return _Resample(_grid_up if self.is_flat else _hp_up, cin, cout)

    def norm(self, c):
        g = 8
        while c % g:
            g //= 2
        return nn.GroupNorm(max(g, 1), c)

    def to_internal(self, level):
        """Module [B, C, N] -> internal layout at ``level``."""
        return HealpixToGrid(level, self.device) if self.is_flat else nn.Identity()

    def to_healpix(self, level):
        return GridToHealpix(level, self.device) if self.is_flat else nn.Identity()
