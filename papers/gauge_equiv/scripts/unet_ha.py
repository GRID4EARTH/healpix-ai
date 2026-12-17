"""The Healpix_UNET U-Nets rebuilt on healpix-analyse layers.

Same skeleton as UNetSST_HealpixGeo / _GCN / _GAT (five levels, N channels per level,
double blocks Op -> GroupNorm -> ReLU twice, skip connections by concatenation, 1x1
output head), but the slow parts are replaced by healpix-analyse:

* gauge convolution: ``HealPixConv`` geometry and its fused Triton kernel
  (``gauge_conv``), with ONE kernel shared by the G gauges as in
  ``SphereConvolSharedGauge`` (the G responses are stacked as channels);
* resampling between levels: ``HealPixDown`` (smooth or maxpool, l1 or l2 weights)
  and ``HealPixUp`` instead of SphereDownGeo / SphereUpGeo, for every family.

The GCN and GAT layers are those of Healpix_UNET (plain PyTorch), unchanged.
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from healpix_analyse import HealPixConv, HealPixDown, HealPixUp
from healpix_analyse._conv_backend import gauge_conv


def _groups(c, gmax):
    g = min(gmax, c)
    while c % g:
        g -= 1
    return g


def _turned_phi(alpha_of):
    """Context manager: HealPixConv built inside uses the phi frame turned, at each cell, by
    alpha_of(theta, phi) about the outward normal (from the local south towards the local east).
    healpix-analyse has no such gauge type, so its rotation builder is wrapped for the time of
    the construction; the caller must pass cache_dir=None, the cache key knowing only phi."""
    import contextlib

    import healpix_analyse.convol as C

    @contextlib.contextmanager
    def cm():
        orig = C._build_rotation_matrices

        def turned(th, ph, G, gauge_type, device, dtype, ref_direction=None):
            R = orig(th, ph, G, "phi", device, dtype, ref_direction=None)             # [K, G, 3, 3]
            al = torch.as_tensor(alpha_of(np.asarray(th, float), np.asarray(ph, float)), device=device, dtype=dtype)
            c, s, z, o = torch.cos(al), torch.sin(al), torch.zeros_like(al), torch.ones_like(al)
            Rz = torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1),
                              torch.stack([z, z, o], -1)], -2)                       # [K, 3, 3]
            return torch.matmul(R, Rz[:, None])
        C._build_rotation_matrices = turned
        try:
            yield
        finally:
            C._build_rotation_matrices = orig
    return cm()


class SharedGaugeConv(nn.Module):
    """HealPixConv with one kernel shared by its G gauges, no bias: [B,Cin,K] -> [B,G*Cout,K]."""

    def __init__(self, level, cin, cout, kernel_sz=3, n_gauges=1, gauge_type="phi", device=None):
        super().__init__()
        self.G = int(n_gauges)
        sing = None
        if gauge_type.startswith("pref"):           # projected_ref towards (lon, lat) in degrees
            lon, lat = (float(v) for v in gauge_type[4:].split("_"))
            gauge_type, sing = "projected_ref", (lon, lat)
        if gauge_type[:3] in ("rot", "lat", "lon", "stp"):  # rot<deg>: constant; lat<deg>: <deg> cos(theta); lon<deg>: <deg> sin(theta) cos(phi); stp<deg>: +<deg> north of the equator, -<deg> south
            amp = math.radians(float(gauge_type[3:]))
            f = {"rot": lambda th, ph: np.full_like(th, amp), "lat": lambda th, ph: amp * np.cos(th),
                 "lon": lambda th, ph: amp * np.sin(th) * np.cos(ph),
                 "stp": lambda th, ph: np.where(th <= np.pi / 2, amp, -amp)}[gauge_type[:3]]
            with _turned_phi(f):
                geo = HealPixConv(level, cin, cout, kernel_sz=kernel_sz, n_gauges=self.G, gauge_type="phi",
                                  device=device, cache_dir=None)   # never the cached phi geometry
        else:
            geo = HealPixConv(level, cin, cout, kernel_sz=kernel_sz, n_gauges=self.G,
                              gauge_type=gauge_type, singularity_lonlat=sing, device=device)
        self.weight = nn.Parameter(geo.weight.detach()[:1].clone())     # [1, Cin, Cout, P], Kaiming
        geo.weight.requires_grad_(False); geo.bias.requires_grad_(False)   # frozen, unused: geometry only
        self.geo = geo                                                 # geometry buffers only

    def forward(self, x):
        W = self.weight.expand(self.G, -1, -1, -1).contiguous()
        return gauge_conv(x.contiguous(), W, None, self.geo._tap_idx, self.geo._tap_w,
                          **self.geo._backend_kwargs())


class GaugeDoubleConv(nn.Module):
    """SphereDoubleConvGeo of Healpix_UNET: (shared-gauge conv -> GroupNorm(8) -> ReLU) x 2."""

    def __init__(self, level, cin, cout, kernel_sz, n_gauges, gauge_type, device):
        super().__init__()
        G = n_gauges
        self.c1 = SharedGaugeConv(level, cin, cout, kernel_sz, G, gauge_type, device)
        self.c2 = SharedGaugeConv(level, cout * G, cout, kernel_sz, G, gauge_type, device)
        self.n1 = nn.GroupNorm(_groups(cout * G, 8), cout * G)
        self.n2 = nn.GroupNorm(_groups(cout * G, 8), cout * G)

    def forward(self, x):
        x = F.relu(self.n1(self.c1(x)), inplace=True)
        return F.relu(self.n2(self.c2(x)), inplace=True)


class SelfGCN(nn.Module):
    """GCN with a separate weight for the cell: Y = X W0 + A_hat X W1 (isotropic, no orientation).
    With W0 = -W1 it is a graph Laplacian, which the plain GCN layer Y = A_hat X W cannot form."""

    def __init__(self, level, cin, cout):
        super().__init__()
        from healpix_analyse import HealPixGCN
        self.agg = HealPixGCN(level, cin, cout)
        self.self_w = nn.Conv1d(cin, cout, 1, bias=False)

    def forward(self, x):
        return self.agg(x) + self.self_w(x)


class FusedGraphDoubleConv(nn.Module):
    """(HealPixGCN | HealPixGAT -> GroupNorm(4) -> ReLU) x 2, as GraphDoubleConv / DoubleGATBlock,
    with the fused healpix-analyse layers on the true 9-cell HEALPix neighbourhood."""

    def __init__(self, kind, level, cin, cout, device):
        super().__init__()
        from healpix_analyse import HealPixGAT, HealPixGCN
        mk = {"gcn": lambda a, b: HealPixGCN(level, a, b), "gcns": lambda a, b: SelfGCN(level, a, b),
              "gat": lambda a, b: HealPixGAT(level, a, b)}[kind]
        self.l1, self.l2 = mk(cin, cout).to(device), mk(cout, cout).to(device)
        g = 4
        while g > 1 and cout % g:
            g //= 2
        self.n1, self.n2 = nn.GroupNorm(g, cout), nn.GroupNorm(g, cout)

    def forward(self, x):
        x = F.relu(self.n1(self.l1(x)), inplace=True)
        return F.relu(self.n2(self.l2(x)), inplace=True)


class UNetHA(nn.Module):
    """One U-Net skeleton; ``family`` picks the double block (heal / gcn / gat)."""

    def __init__(self, family, in_channels, out_channels, N, level=5, n_levels=5, kernel_sz=3,
                 n_gauges=1, gauge_type="phi", down_mode="smooth", weight_norm="l2", graph_impl="old",
                 device=None):
        super().__init__()
        G = n_gauges if family == "heal" else 1
        f = [N] * n_levels
        lv = [level - i for i in range(n_levels)]

        def block(i, cin, cout):
            if family == "heal":
                return GaugeDoubleConv(lv[i], cin, cout, kernel_sz, G, gauge_type, device)
            nside = 2 ** lv[i]
            if graph_impl == "fused" and family in ("gcn", "gcns", "gat"):
                return FusedGraphDoubleConv(family, lv[i], cin, cout, device)
            if family == "gcn":
                from UNetSST_HealpixGCN import GraphDoubleConv, build_healpix_adjacency
                return GraphDoubleConv(build_healpix_adjacency(nside, device=device), cin, cout, groups=4)
            if family == "gat":
                from UNetSST_HealpixGAT import DoubleGATBlock, build_healpix_edge_index
                s, d = build_healpix_edge_index(nside)
                return DoubleGATBlock(cin, cout, torch.as_tensor(s, device=device),
                                      torch.as_tensor(d, device=device), heads=4, groups=4)
            raise ValueError(family)

        self.enc = nn.ModuleList([block(0, in_channels, f[0])] +
                                 [block(i + 1, f[i] * G, f[i + 1]) for i in range(n_levels - 1)])
        self.down = nn.ModuleList([HealPixDown(lv[i], mode=down_mode, weight_norm=weight_norm, device=device)
                                   for i in range(n_levels - 1)])
        self.up = nn.ModuleList([HealPixUp(lv[i + 1], weight_norm=weight_norm, device=device)
                                 for i in reversed(range(n_levels - 1))])
        self.dec = nn.ModuleList([block(i, (f[i + 1] + f[i]) * G, f[i]) for i in reversed(range(n_levels - 1))])
        self.head = nn.Conv1d(f[0] * G, out_channels, kernel_size=1)
        self.to(device)

    def forward(self, x):
        skips = [self.enc[0](x)]
        for i, down in enumerate(self.down):
            skips.append(self.enc[i + 1](down(skips[-1])[0]))
        y = skips[-1]
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            y = dec(torch.cat([up(y)[0], skips[-2 - j]], dim=1))
        return self.head(y)
