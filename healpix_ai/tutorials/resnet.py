"""ResNet: one answer per map.  How strong is El Niño, judging by one day of weather?

    python -m healpix_ai.tutorials.resnet --out docs/figures
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .. import grid
from ..models.blocks import ConvNormAct, Down, ResBlock
from . import era5
from .common import cli, device, draw_map, fit, n_params, patterns


class ResNet(nn.Module):
    """Residual blocks, one level coarser between two stages, then a mean over the sphere.

    With ``weights=True`` each channel learns its own map of weights for this mean.  With a plain
    mean the network cannot tell where on Earth a pattern is: a convolution is the same everywhere.
    """

    def __init__(self, level: int, c_in: int, n_out: int, widths=(32, 64, 128), weights: bool = True,
                 dropout: float = 0.2, device=None):
        super().__init__()
        self.stem = ConvNormAct(level, c_in, widths[0], device=device)
        stages = [ResBlock(level, widths[0], device=device)]
        for i in range(1, len(widths)):
            stages += [Down(level - i + 1, widths[i - 1], widths[i], device=device),
                       ResBlock(level - i, widths[i], device=device)]
        self.stages = nn.Sequential(*stages)
        n = 12 * 4 ** (level - len(widths) + 1)
        self.weights = nn.Parameter(torch.full((widths[-1], n), 1 / n, device=device)) if weights else None
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(widths[-1], n_out, device=device)

    def forward(self, x):                          # [B, C, N]
        h = self.stages(self.stem(x))              # [B, widths[-1], N / 4**(len(widths) - 1)]
        h = h.mean(-1) if self.weights is None else (h * self.weights).sum(-1)
        return self.head(self.drop(h))             # [B, n_out]


def nino34(quick=False):
    """The index: anomaly of the sea-surface temperature in 5S-5N, 170W-120W (deg C)."""
    days, sst = era5.load("sst_coarse", quick=quick)
    lon, lat = grid.lonlat(4)
    box = (np.abs(lat) <= 5) & (lon % 360 >= 190) & (lon % 360 <= 240)
    index, _ = era5.anomalies(days, np.nanmean(sst[:, box], 1, keepdims=True))
    return days, index[:, 0]


def ridge(x, y, train, valid):
    """The classic reference: a linear regression, its penalty chosen on the validation years."""
    a, mean = x.flatten(1), y[train].mean()
    e, var = patterns(a[train])
    p = a @ e.T
    b = p[train].T @ (y[train] - mean) / len(train)
    best = None
    for penalty in 10.0 ** np.arange(-3, 4, 0.5):
        f = p @ (b / (var + penalty)) + mean
        err = float((f[valid] - y[valid]).square().mean())
        if best is None or err < best[0]:
            best = err, f
    return best[1]


def scores(pred, y) -> dict:
    """RMS error, correlation, and share of the days put in the right phase (Niña, neutral, Niño)."""
    phase = [torch.bucketize(v, torch.tensor([-0.5, 0.5], device=y.device)) for v in (pred, y)]
    return {"rmse": float((pred - y).square().mean().sqrt()), "correlation": float(torch.corrcoef(torch.stack([pred, y]))[0, 1]),
            "right_phase": float((phase[0] == phase[1]).float().mean())}


def main(out, quick=False):
    dev = device()
    days, index = nino34(quick)
    y = torch.as_tensor(index, device=dev)
    tr, va, te = (torch.as_tensor(np.nonzero(era5.period(days, p))[0], device=dev)
                  for p in (era5.TRAIN, era5.VALID, era5.TEST))
    maps = []
    for name in ("msl", "u10"):                                    # the weather of the day, no ocean temperature
        a = torch.as_tensor(era5.anomalies(*era5.load(name, quick=quick))[0], device=dev)
        maps.append(a / a[tr].std())
    x = torch.stack(maps, 1)                                       # [days, 2, 3072]

    res = {"train_days": len(tr), "test_days": len(te), "scores": {}}
    preds = {"linear regression": ridge(x, y, tr, va)}
    res["scores"]["always the mean"] = {"rmse": float((y[te] - y[tr].mean()).square().mean().sqrt()),
                                        "right_phase": float((y[te].abs() <= 0.5).float().mean())}
    for name, weights in (("ResNet, plain mean", False), ("ResNet", True)):
        torch.manual_seed(0)
        net = ResNet(4, 2, 1, weights=weights, device=dev)

        def loss():
            i = tr[torch.randint(len(tr), (64,), device=dev)]
            return F.mse_loss(net(x[i])[:, 0], y[i])

        def predict(i):
            return torch.cat([net(x[j])[:, 0] for j in i.split(256)])
        fit(net, loss, 2 if quick else 1500, lr=1e-3, name=name, weight_decay=0.05,
            valid=lambda: F.mse_loss(predict(va), y[va]))
        with torch.no_grad():
            preds[name] = torch.zeros_like(y)
            preds[name][te] = predict(te)
    res["parameters"] = n_params(net)
    for name, p in preds.items():
        res["scores"][name] = scores(p[te], y[te])
    figure(out / "resnet.png", days, x, y, te, preds, tr, quick)
    return "resnet", res


def figure(path, days, x, y, te, preds, tr, quick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(12, 5.6), layout="constrained")
    coast = era5.land(5, quick)
    strong, day = x[tr[y[tr] > 1]] if (y[tr] > 1).any() else x[tr], te[y[te].argmax()]
    panels = [(x[day, 0], f"{days[int(day)]}: pressure anomaly of one day", 2.5),
              (strong[:, 0].mean(0), "mean of the strong El Niño days: pressure", 1),
              (strong[:, 1].mean(0), "the same: eastward wind", 1)]
    for k, (m, title, v) in enumerate(panels):
        ax = fig.add_subplot(2, 3, k + 1, projection="mollweide")
        draw_map(ax, m.cpu(), title, coast, center=200, cmap="RdBu_r", vmin=-v, vmax=v)
        ax.add_patch(Rectangle(np.radians([-10, -5]), *np.radians([50, 10]), fill=False, lw=1.2))
    ax = fig.add_subplot(2, 1, 2)
    t = te.cpu().numpy()

    def smooth(v):
        return np.convolve(v[te].cpu().numpy(), np.ones(15) / 15, "same") if len(t) > 15 else v[te].cpu()
    ax.axhspan(-0.5, 0.5, color="0.93")
    ax.plot(days[t], y[te].cpu(), "k", lw=1.5, label="truth, from the ocean")
    ax.plot(days[t], smooth(preds["linear regression"]), "C1", lw=1, label="linear regression")
    ax.plot(days[t], smooth(preds["ResNet"]), "C0", lw=1, label="ResNet")
    ax.set_ylabel("Niño 3.4 (°C)")
    ax.legend(fontsize=8, ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    cli(__doc__, main)
