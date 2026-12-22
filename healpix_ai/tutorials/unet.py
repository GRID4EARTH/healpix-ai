"""U-Net: one answer per cell.  What is the sea-surface temperature under the clouds?

    python -m healpix_ai.tutorials.unet --out docs/figures
"""

from __future__ import annotations

import math

import numpy as np
import torch
from healpix_analyse import HealPixConv
from torch import nn

from ..models.blocks import ConvNormAct, Down, ResBlock, Up
from . import era5
from .common import cli, device, draw_map, fit, location, n_params, patterns
from .toy import Neighbours, RandomField, unit_vectors

LEVEL = 5


class UNet(nn.Module):
    """Down to a coarse level for the context, back up for the detail, with skip connections."""

    def __init__(self, level: int, c_in: int, c_out: int, widths=(32, 64, 96, 128), device=None):
        super().__init__()
        n = len(widths)
        self.register_buffer("where", location(level, device))
        # the first layer fills the missing cells of its stencil by the mean of the valid ones
        self.stem = ConvNormAct(level, c_in + 1 + 3, widths[0], missing="local_mean", device=device)
        self.enc = nn.ModuleList([ResBlock(level - i, widths[i], device=device) for i in range(n)])
        self.down = nn.ModuleList([Down(level - i, widths[i], widths[i + 1], device=device) for i in range(n - 1)])
        self.up = nn.ModuleList([Up(level - i, widths[i + 1], widths[i], device=device) for i in range(n - 1)])
        self.merge = nn.ModuleList([nn.Conv1d(2 * widths[i], widths[i], 1, device=device) for i in range(n - 1)])
        self.dec = nn.ModuleList([ResBlock(level - i, widths[i], device=device) for i in range(n - 1)])
        self.head = HealPixConv(level, widths[0], c_out, kernel_sz=3, device=device)

    def forward(self, x):                                          # [B, C, N], NaN = missing
        seen = torch.isfinite(x).all(1, keepdim=True).to(x.dtype)
        x = torch.cat([x, seen, self.where.expand(len(x), -1, -1)], 1)
        h = torch.nan_to_num(self.stem(x))
        skips = []
        for i, block in enumerate(self.enc):
            h = block(h)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        for i in reversed(range(len(self.up))):
            h = self.dec[i](self.merge[i](torch.cat([self.up[i](h), skips[i]], 1)))
        return self.head(h)                                        # [B, c_out, N]


class Clouds:
    """Random holes: cloud fields that hide about half of the sky, and one band without any orbit."""

    def __init__(self, level: int, device="cpu"):
        self.field, self.v = RandomField(level, 16, slope=1.5, device=device), unit_vectors(level).to(device)

    def __call__(self, n: int, generator=None):
        g, dev = generator, self.v.device
        cover = 0.3 + 0.4 * torch.rand(n, 1, generator=g, device=dev)
        clouds = self.field.to_map(self.field.noise(n, generator=g))
        limit = math.sqrt(2) * torch.erfinv(2 * cover - 1)
        pole = torch.randn(n, 3, generator=g, device=dev)
        band = ((pole / pole.norm(dim=1, keepdim=True)) @ self.v.T).abs() < 0.12
        return (clouds < limit) | band                             # [n, N], True where nothing is seen


class OptimalInterpolation:
    """The classic reference: the most likely map given the seen cells and the past variability.

    The past is summed up by ``k`` patterns (EOFs) and their variance; ``noise`` is the variance left
    out by the patterns, in units of its value on the training years.
    """

    def __init__(self, maps, k: int):
        e, var = patterns(maps)
        self.e, self.var, self.rest = e[:k], var[:k], var[k:].sum() / maps.shape[1]

    def __call__(self, x, noise: float):                           # [n, ocean cells], NaN = missing
        seen, r = torch.isfinite(x).to(x.dtype), self.rest * noise
        b = (torch.nan_to_num(x) @ self.e.T) / r
        a = torch.einsum("kn,bn,ln->bkl", self.e, seen, self.e) / r + torch.diag(1 / self.var)
        return torch.linalg.solve(a, b) @ self.e


def spread_out(x, nb: Neighbours, times: int):
    """The simple reference: each hole is filled step by step by the mean of its neighbours."""
    filled = x
    for _ in range(times):
        filled = torch.where(torch.isfinite(x), x, nb.smooth(filled))
    return torch.nan_to_num(filled)


def main(out, quick=False):
    dev = device()
    days, sst = era5.load("sst", quick=quick)
    a, _ = era5.anomalies(days, sst)
    land = torch.as_tensor(np.isnan(sst).any(0), device=dev)
    a = torch.as_tensor(a, device=dev).masked_fill(land, float("nan"))
    tr, va, te = (torch.as_tensor(np.nonzero(era5.period(days, p))[0], device=dev)
                  for p in (era5.TRAIN, era5.VALID, era5.TEST))
    scale = a[tr][:, ~land].std()
    a, clouds = a / scale, Clouds(LEVEL, dev)
    net = UNet(LEVEL, 2, 1, device=dev)

    def hide(i, generator=None):
        """The maps ``i`` with holes, as the network gets them, and the ocean cells to find."""
        hidden = clouds(len(i), generator)
        x = a[i].masked_fill(hidden, float("nan"))
        return torch.stack([x, land.to(x).expand_as(x)], 1), hidden & ~land

    def error(pred, i, where):
        d = (pred - torch.nan_to_num(a[i])) * where
        return d.square().sum() / where.sum()

    def loss():
        i = tr[torch.randint(len(tr), (4 if quick else 16,), device=dev)]
        x, hidden = hide(i)
        return error(net(x)[:, 0], i, ~land.expand_as(hidden))

    @torch.no_grad()
    def network(x):
        return torch.cat([net(b)[:, 0] for b in x.split(32)])
    seed = torch.Generator(dev)
    xv, hv = hide(va, seed.manual_seed(1))
    fit(net, loss, 2 if quick else 2000, lr=1e-3, name="unet", valid=lambda: error(network(xv), va, hv))

    # the references get their settings from the validation years
    ocean, nb = ~land, Neighbours(LEVEL, dev)

    def interpolate(oi, x, noise):
        full = torch.zeros(len(x), len(land), device=dev)
        full[:, ocean] = torch.cat([oi(b[:, 0][:, ocean], noise) for b in x.split(32)])
        return full
    steps = min((float(error(spread_out(xv[:, 0], nb, t), va, hv)), t) for t in ([2] if quick else [5, 10, 20, 40, 80, 160]))[1]
    best = None
    for k in ([10] if quick else [100, 200, 400, 600, 800]):
        oi = OptimalInterpolation(a[tr][:, ocean], k)
        for noise in ([1.0] if quick else [1.0, 3.0, 10.0, 30.0, 100.0]):
            e = float(error(interpolate(oi, xv, noise), va, hv))
            if best is None or e < best[0]:
                best = e, oi, k, noise
    x, hidden = hide(te, seed.manual_seed(2))
    fills = {"climatology": torch.zeros_like(x[:, 0]), "neighbours": spread_out(x[:, 0], nb, steps),
             "optimal interpolation": interpolate(best[1], x, best[3]), "U-Net": network(x)}
    near = torch.isfinite(nb.smooth(x[:, 0], 2)) & hidden          # within two cells of a seen one
    res = {"parameters": n_params(net), "train_maps": len(tr), "test_maps": len(te),
           "hidden_ocean": float(hidden.float().sum() / (~land).sum() / len(te)), "far": float((hidden & ~near).sum() / hidden.sum()),
           "rmse_celsius": {n: {w: float(error(f, te, m).sqrt() * scale) for w, m in
                                (("hidden", hidden), ("near", near), ("far", hidden & ~near))} for n, f in fills.items()},
           "settings": {"neighbours_steps": steps, "patterns": best[2], "noise": best[3]}}
    k = int(np.argmin(np.abs(days[te.cpu()] - np.datetime64("2015-12-01"))))
    figure(out / "unet.png", days[int(te[k])], a[te[k]] * scale, x[k, 0] * scale,
           {n: (fills[n][k] * scale).masked_fill(land, float("nan")) for n in ("neighbours", "optimal interpolation", "U-Net")},
           era5.land(LEVEL, quick))
    return "unet", res


def figure(path, day, truth, seen, fills, coast):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(12, 4.6), subplot_kw={"projection": "mollweide"}, layout="constrained")
    kw = {"coast": coast, "center": 200, "cmap": "RdBu_r", "vmin": -3, "vmax": 3}
    im = draw_map(ax[0, 0], truth.cpu(), f"truth, {day}", **kw)
    draw_map(ax[0, 1], seen.cpu(), "what is seen", **kw)
    draw_map(ax[0, 2], fills["neighbours"].cpu(), "filled from the neighbours", **kw)
    draw_map(ax[1, 0], fills["optimal interpolation"].cpu(), "optimal interpolation", **kw)
    draw_map(ax[1, 1], fills["U-Net"].cpu(), "U-Net", **kw)
    draw_map(ax[1, 2], (fills["U-Net"] - truth).cpu(), "U-Net minus truth", **kw)
    fig.colorbar(im, ax=ax, shrink=0.7, label="anomaly (°C)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    cli(__doc__, main)
