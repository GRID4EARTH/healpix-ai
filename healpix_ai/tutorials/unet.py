"""U-Net: one answer per cell.  Where are the storms, including under a gap in the data?

    python -m healpix_ai.tutorials.unet --out docs/figures
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from healpix_analyse import HealPixConv
from torch import nn

from ..models.blocks import ConvNormAct, Down, ResBlock, Up
from .common import cli, device, draw_map, fit, n_params
from .toy import Neighbours, StormMaps


class UNet(nn.Module):
    """Down to a coarse level for the context, back up for the detail, with skip connections."""

    def __init__(self, level: int, c_in: int, c_out: int, widths=(16, 32, 64), device=None):
        super().__init__()
        n = len(widths)
        # the first layer fills the missing cells of its stencil by the mean of the valid ones
        self.stem = ConvNormAct(level, c_in + 1, widths[0], missing="local_mean", device=device)
        self.enc = nn.ModuleList([ResBlock(level - i, widths[i], device=device) for i in range(n)])
        self.down = nn.ModuleList([Down(level - i, widths[i], widths[i + 1], device=device) for i in range(n - 1)])
        self.up = nn.ModuleList([Up(level - i, widths[i + 1], widths[i], device=device) for i in range(n - 1)])
        self.merge = nn.ModuleList([nn.Conv1d(2 * widths[i], widths[i], 1, device=device) for i in range(n - 1)])
        self.dec = nn.ModuleList([ResBlock(level - i, widths[i], device=device) for i in range(n - 1)])
        self.head = HealPixConv(level, widths[0], c_out, kernel_sz=3, device=device)

    def forward(self, x):                                          # [B, C, N], NaN = missing
        seen = torch.isfinite(x).all(1, keepdim=True).to(x.dtype)
        h = torch.nan_to_num(self.stem(torch.cat([x, seen], 1)))
        skips = []
        for i, block in enumerate(self.enc):
            h = block(h)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        for i in reversed(range(len(self.up))):
            h = self.dec[i](self.merge[i](torch.cat([self.up[i](h), skips[i]], 1)))
        return self.head(h)                                        # [B, c_out, N]


def segmentation_loss(logits, mask):
    """Cross-entropy, plus the Dice loss: storms cover a few per cent of the cells."""
    y, p = mask.float(), torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice


def iou(pred, mask, where) -> float:
    """Intersection over union, on the cells ``where``."""
    return float((pred & mask & where).sum() / ((pred | mask) & where).sum().clamp_min(1))


def main(out, quick=False):
    dev = device()
    level, steps, n_test = 4, 5 if quick else 800, 100 if quick else 2000
    data = StormMaps(level, dev)
    net = UNet(level, 1, 1, device=dev)

    def loss():
        x, _, mask = data.sample(32, gap=True)
        return segmentation_loss(net(x)[:, 0], mask)
    fit(net.parameters(), loss, steps, name="unet")

    def test_set(seed):
        x, _, mask = data.sample(n_test, gap=True, generator=torch.Generator(dev).manual_seed(seed))
        return x, mask
    nb = Neighbours(level, dev)

    def everywhere(x, mask):
        """Regions of the score: seen cells, the edge of the gap (its first two cells), its heart."""
        miss = torch.isnan(x[:, 0])
        edge = torch.isfinite(nb.smooth(x[:, 0], 2)) & miss
        return {"seen": ~miss, "gap_edge": edge, "gap_heart": miss & ~edge}

    @torch.no_grad()
    def network(x):
        return torch.cat([net(b)[:, 0] for b in x.split(100)])

    def compact(x, fine, coarse):                                  # the baseline: threshold this map
        return torch.nan_to_num(nb.without_background(x[:, 0], fine, coarse))

    net.eval()
    xt, mt = test_set(99)
    x, mask = test_set(1234)
    seen = everywhere(xt, mt)["seen"]
    # both decisions get their threshold from other maps than the test ones
    lt = network(xt)
    cut = max((iou(lt > c, mt, seen), c) for c in torch.linspace(-3, 3, 25).tolist())[1]
    best = max((iou(c < t, mt, seen), fine, coarse, t) for fine in range(4) for coarse in (4, 8, 16, 32)
               for c in [compact(xt, fine, coarse)] for t in [round(-0.1 * i, 1) for i in range(1, 41)])
    pred, base = network(x) > cut, compact(x, *best[1:3]) < best[3]
    where = everywhere(x, mask)
    res = {"parameters": n_params(net), "steps": steps, "test_maps": n_test,
           "storm_cells": float(mask.float().mean()), "gap_cells": float((~where["seen"]).float().mean()),
           "unet_iou": {k: iou(pred, mask, w) for k, w in where.items()},
           "threshold_iou": {k: iou(base, mask, w) for k, w in where.items()},
           "threshold": {"smoothing": best[1:3], "value": best[3]}}
    figure(out / "unet.png", x, mask, pred, base, where, level)
    return "unet", res


def figure(path, x, mask, pred, base, where, level):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(12, 3.8), subplot_kw={"projection": "mollweide"})
    cut = ((mask & where["gap_edge"]).sum(1) > 5) & ((mask & where["seen"]).sum(1) > 40)
    for r, k in enumerate(torch.nonzero(cut).ravel()[:2].tolist()):    # the first maps with storms seen and hidden
        draw_map(ax[r, 0], x[k, 0].cpu(), level, "input (grey: missing)" * (r == 0), cmap="RdBu_r", vmin=-4, vmax=4)
        for j, (m, t) in enumerate(((mask, "true storms"), (pred, "U-Net"), (base, "threshold"))):
            draw_map(ax[r, j + 1], m[k].cpu().float(), level, t * (r == 0), cmap="Greys", vmin=0, vmax=1.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    cli(__doc__, main)
