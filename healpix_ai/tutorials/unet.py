"""U-Net: one answer per cell.  What is the sea-surface temperature under the clouds?

    python -m healpix_ai.tutorials.unet --out docs/figures               # some clouds are missed: those cells are too cold
    python -m healpix_ai.tutorials.unet --out docs/figures --perfect     # every cloud is detected
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from healpix_analyse import HealPixConv
from torch import nn

from ..models.blocks import ConvNormAct, Down, ResBlock, Up
from . import era5
from .common import cli, device, draw_map, fit, location, n_params, trained
from .fast import speed_up
from .toy import Neighbours, RandomField, unit_vectors

LEVEL, MAPS = 5, 3                    # MAPS: the map to fill and the two before, 4 and 8 days earlier


class UNet(nn.Module):
    """Down to a coarse level for the context, back up for the detail, with skip connections."""

    def __init__(self, level: int, c_in: int, c_out: int, widths=(32, 64, 96, 128), device=None):
        super().__init__()
        n = len(widths)
        self.register_buffer("where", location(level, device))
        # the first layer fills the missing cells of its stencil by the mean of the valid ones
        self.stem = ConvNormAct(level, 2 * c_in + 3, widths[0], missing="local_mean", device=device)
        self.enc = nn.ModuleList([ResBlock(level - i, widths[i], device=device) for i in range(n)])
        self.down = nn.ModuleList([Down(level - i, widths[i], widths[i + 1], device=device) for i in range(n - 1)])
        self.up = nn.ModuleList([Up(level - i, widths[i + 1], widths[i], device=device) for i in range(n - 1)])
        self.merge = nn.ModuleList([nn.Conv1d(2 * widths[i], widths[i], 1, device=device) for i in range(n - 1)])
        self.dec = nn.ModuleList([ResBlock(level - i, widths[i], device=device) for i in range(n - 1)])
        self.head = HealPixConv(level, widths[0], c_out, kernel_sz=3, device=device)

    def forward(self, x):                                          # [B, C, N], NaN = missing
        x = torch.cat([x, torch.isfinite(x).to(x.dtype), self.where.expand(len(x), -1, -1)], 1)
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
    """The classic method: the best linear combination of the seen values around a cell.

    Each cell is estimated from its ``near`` closest ocean cells in the ``MAPS`` maps.  The covariances
    of all these values are measured on the training years, cell by cell.  ``noise`` is a variance added
    to the seen values, when the maps have a variance of 1: it makes the method careful.
    """

    def __init__(self, a, windows, ocean, near: int, noise: float = 0.01):
        """``a [T, N]`` the maps, ``windows [n, MAPS]`` the steps of the training windows."""
        self.cells, self.noise = torch.nonzero(ocean)[:, 0], noise
        v = unit_vectors(round(math.log(a.shape[1] / 12, 4))).to(a)[self.cells]
        self.around = torch.cat([self.cells[(b @ v.T).topk(near).indices] for b in v.split(1024)])      # itself first
        self.cov = []
        for near_cells in self.around.split(256):
            x = torch.stack([a[w][:, near_cells] for w in windows.T], 3)                                # [n, cells, near, MAPS]
            x = x.permute(1, 0, 3, 2).flatten(2)                                                        # [cells, n, MAPS * near]
            self.cov.append(x.transpose(1, 2) @ x / x.shape[1])
        self.cov = torch.cat(self.cov)

    def __call__(self, x):                                         # [B, MAPS, N], NaN = missing -> [B, N]
        out = torch.nan_to_num(x[:, 0])
        for m, y in zip(x, out):
            find = torch.nonzero(~torch.isfinite(m[0, self.cells]))[:, 0]
            for i in find.split(2048):
                o = m[:, self.around[i]].transpose(0, 1).flatten(1)                                     # [cells, MAPS * near]
                s, c = torch.isfinite(o).to(x.dtype), self.cov[i]
                k = c * s[:, :, None] * s[:, None, :] + torch.diag_embed(self.noise * s + (1 - s))
                w = torch.cholesky_solve((c[:, 0] * s)[:, :, None], torch.linalg.cholesky(k))[:, :, 0]
                y[self.cells[i]] = (w * torch.nan_to_num(o)).sum(1)
        return out


def miss_clouds(x, hidden, nb: Neighbours, share: float, cold: float, generator=None):
    """One seen cell out of ``1 / share``, among those that touch a cloud, holds a cloud that nobody saw.

    It reads too cold, by ``cold`` on average.  ``x`` and ``hidden`` are ``[..., N]``.
    """
    edge = hidden[..., nb.idx].any(-1) & ~hidden
    r = torch.rand((2, *x.shape), generator=generator, device=x.device)
    return x + torch.where(edge & (r[0] < share), cold * torch.log(r[1].clamp_min(1e-6)), 0.0)


def check(x, nb: Neighbours, limit: float):
    """The usual quality control: leave out the cells colder than the median of their neighbours by ``limit``."""
    return x.masked_fill(x < x[..., nb.idx].nanmedian(-1).values - limit, float("nan"))


def spread_out(x, nb: Neighbours, times: int, keep: float):
    """The simple method: a hidden cell takes its last seen value times ``keep``, or the mean of its neighbours."""
    filled = x[:, 0]
    for past in range(1, x.shape[1]):
        filled = torch.where(torch.isfinite(filled), filled, x[:, past] * keep ** past)
    known = filled
    for _ in range(times):
        filled = torch.where(torch.isfinite(known), known, nb.smooth(filled))
    return torch.nan_to_num(filled)


def main(out, quick=False, weights=None, perfect=False, seeds=1, steps=4000, draws=4, near=61, lr=1e-3, only_valid=False):
    dev, name = device(), "unet" + "_perfect" * perfect
    times, sst = era5.load("sst", quick=quick)
    a, _ = era5.anomalies(times, sst)
    land = torch.as_tensor(np.isnan(sst).any(0), device=dev)
    ocean = ~land
    a = torch.as_tensor(a, device=dev).masked_fill(land, float("nan"))
    parts = [np.nonzero(era5.period(times, p))[0] for p in (era5.TRAIN, era5.VALID, era5.TEST)]
    tr, va, te = (torch.as_tensor(p[MAPS - 1:], device=dev) for p in parts)       # each map needs those before it
    scale = a[tr][:, ocean].std()
    a, clouds, nb = a / scale, Clouds(LEVEL, dev), Neighbours(LEVEL, dev)
    before = torch.arange(MAPS, device=dev)                                        # 0: the map to fill, 1: the one before...

    def hide(i, generator=None):
        """The maps ``i`` and those before, each with its own clouds, and the ocean cells to find."""
        hidden = clouds(len(i) * MAPS, generator).view(len(i), MAPS, -1)
        x = a[i[:, None] - before].masked_fill(hidden, float("nan"))
        if not perfect:
            x = miss_clouds(x, hidden, nb, 0.2, 1.5 / scale, generator)            # 1.5 degrees too cold on average
        return x, hidden[:, 0] & ocean

    def error(pred, i, where):
        d = (pred - torch.nan_to_num(a[i])) * where
        return d.square().sum() / where.sum()

    seed = torch.Generator(dev)
    xv, hv = hide(va, seed.manual_seed(1))

    # ---- the simple methods; their settings come from the validation years ----
    limits = [math.inf] if perfect else [float(q / scale) for q in ((1.0,) if quick else (0.3, 0.5, 0.7, 1.0, 1.5, math.inf))]
    simple, steps_out, keep = min((float(error(spread_out(check(xv, nb, q), nb, s, k), va, hv)), q, s, k) for q in limits
                                  for s in ([2] if quick else [5, 20, 80]) for k in ([1.0] if quick else [0.7, 0.8, 0.9, 1.0]))[1:]
    oi = OptimalInterpolation(a, tr[:, None] - before, ocean, 7 if quick else near)
    few = slice(None, None, 1 if quick else 8)
    trials = {}
    for oi.noise in (0.003, 0.01, 0.03) if perfect else (0.01, 0.03, 0.1, 0.3):
        for limit in limits:
            trials[oi.noise, limit] = float(error(oi(check(xv[few], nb, limit)), va[few], hv[few]))
    oi.noise, limit = min(trials, key=trials.get)

    # ---- the network: it corrects the interpolation ----
    def inputs(x, guess):
        return torch.cat([x, guess.masked_fill(land, float("nan"))[:, None], land.to(x).expand(len(x), 1, -1)], 1)
    # the interpolation is slow, so the clouds of the training are drawn once, ``draws`` times for each map
    n_draws, pool = 1 if quick else draws, []
    needed = weights is None or not all((Path(weights) / f"{name}_{s}.pt").exists() for s in range(1 if quick else seeds))
    for d in range(n_draws if needed else 0):
        for i in tr.split(64):
            x, hidden = hide(i, seed.manual_seed(1000 + 100000 * d + int(i[0])))
            pool.append((x.half(), oi(check(x, nb, limit)).half(), i, hidden))
        print(f"clouds and interpolation of the training maps: {d + 1}/{n_draws}", flush=True)
    pool = [torch.cat(p) for p in zip(*pool)]
    gv = oi(check(xv, nb, limit))

    def train(number):
        torch.manual_seed(number)
        net = speed_up(UNet(LEVEL, MAPS + 2, 1, device=dev))
        nn.init.zeros_(net.head.weight)                            # it starts from the interpolation itself

        def loss():
            k = torch.randint(len(pool[0]), (2 if quick else 16,), device=dev)
            x, guess, i, find = pool[0][k].float(), pool[1][k].float(), pool[2][k], pool[3][k]
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                y = net(inputs(x, guess))[:, 0]
            return error(guess + y.float(), i, find)

        def valid():
            return error(gv + torch.cat([net(inputs(x, g))[:, 0] for x, g in zip(xv.split(32), gv.split(32))]), va, hv)
        return net, trained(weights, f"{name}_{number}", net, lambda: fit(net, loss, 2 if quick else steps, lr=lr, name="unet", valid=valid))
    nets = [train(s) for s in range(1 if quick else seeds)]
    res = {"parameters": n_params(nets[0][0]), "train_maps": len(tr), "test_maps": len(te),
           "settings": {"steps": steps_out, "keep": keep, "near": near, "noise": oi.noise, "limits_celsius": [str(round(float(q * scale), 2)) for q in (simple, limit)]},
           "validation_celsius": {"neighbours": float(error(spread_out(check(xv, nb, simple), nb, steps_out, keep), va, hv) ** 0.5 * scale),
                                  "optimal interpolation": float(error(gv, va, hv) ** 0.5 * scale),
                                  "U-Net": [float(v ** 0.5 * scale) for _, v in nets]}}
    if only_valid:
        return name + "_valid", res

    # ---- the test years ----
    x, hidden = hide(te, seed.manual_seed(2))
    guess = oi(check(x, nb, limit))
    with torch.no_grad():
        each = [guess + torch.cat([net(inputs(b, g))[:, 0] for b, g in zip(x.split(32), guess.split(32))]) for net, _ in nets]
    fills = {"climatology": torch.zeros_like(guess), "neighbours": spread_out(check(x, nb, simple), nb, steps_out, keep), "optimal interpolation": guess, "U-Net": each[0]}
    near = torch.isfinite(nb.smooth(x[:, 0], 2)) & hidden          # within two cells of a seen one
    places = {"hidden": hidden, "near": near, "far": hidden & ~near}
    res |= {"hidden_ocean": float(hidden.float().sum() / ocean.sum() / len(te)), "far": float((hidden & ~near).sum() / hidden.sum()),
            "rmse_celsius": {n: {w: float(error(f, te, m).sqrt() * scale) for w, m in places.items()} for n, f in fills.items()},
            "unet_seeds": [float(error(f, te, hidden).sqrt() * scale) for f in each]}
    each_map = {n: ((fills[n] - torch.nan_to_num(a[te])).square() * hidden).sum(1) for n in ("optimal interpolation", "U-Net")}
    res["maps_where_unet_is_better"] = float((each_map["U-Net"] < each_map["optimal interpolation"]).float().mean())
    k = int(np.argmin(np.abs(times[te.cpu()] - np.datetime64("2015-12-01T00", "h"))))
    figure(out / f"{name}.png", times[int(te[k])].astype("datetime64[D]"), a[te[k]] * scale, x[k, 0] * scale,
           {n: (fills[n][k] * scale).masked_fill(land, float("nan")) for n in ("neighbours", "optimal interpolation", "U-Net")},
           era5.land(LEVEL, quick))
    return name, res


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
    cli(__doc__, main, ("perfect", "every cloud is detected"))
