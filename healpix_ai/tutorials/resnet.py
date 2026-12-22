"""ResNet: one answer per map.  How many storms are there on this planet?

    python -m healpix_ai.tutorials.resnet --out docs/figures
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..models.blocks import ConvNormAct, Down, ResBlock
from .common import cli, device, draw_map, fit, n_params
from .toy import Neighbours, StormMaps


class ResNet(nn.Module):
    """Residual blocks, one level coarser between two stages, then the mean over the sphere."""

    def __init__(self, level: int, c_in: int, n_out: int, widths=(16, 32, 64), device=None):
        super().__init__()
        self.stem = ConvNormAct(level, c_in, widths[0], device=device)
        stages = [ResBlock(level, widths[0], device=device)]
        for i in range(1, len(widths)):
            stages += [Down(level - i + 1, widths[i - 1], widths[i], device=device),
                       ResBlock(level - i, widths[i], device=device)]
        self.stages = nn.Sequential(*stages)
        self.head = nn.Linear(widths[-1], n_out, device=device)

    def forward(self, x):                          # [B, C, N]
        h = self.stages(self.stem(x))              # [B, widths[-1], N / 4**(len(widths) - 1)]
        return self.head(h.mean(-1))               # [B, n_out]


def count_minima(nb: Neighbours, x, settings):
    """Baseline: remove the background, then count the local minima deeper than each threshold."""
    fine, coarse, thresholds = settings
    s = nb.without_background(x[:, 0], fine, coarse)
    lows = nb.minima(s)
    return [(lows & (s < t)).sum(-1).clamp_max(StormMaps.max_storms) for t in thresholds]


def scores(pred, count) -> dict:
    return {"accuracy": float((pred == count).float().mean()),
            "mean_error": float((pred - count).abs().float().mean())}


def main(out, quick=False):
    dev = device()
    level, steps, n_test = 4, 5 if quick else 1000, 200 if quick else 4000
    data = StormMaps(level, dev)
    net = ResNet(level, 1, data.max_storms + 1, device=dev)

    def loss():
        x, count, _ = data.sample(32)
        return F.cross_entropy(net(x), count)
    fit(net.parameters(), loss, steps, name="resnet")

    g = torch.Generator(dev).manual_seed(1234)
    x, count, mask = data.sample(n_test, generator=g)
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(b).argmax(1) for b in x.split(100)])

    # the baseline gets its settings from other maps than the test ones
    nb = Neighbours(level, dev)
    xt, ct, _ = data.sample(n_test, generator=torch.Generator(dev).manual_seed(99))
    cuts = [round(-0.1 * i, 1) for i in range(1, 41)]
    best = max((scores(p, ct)["accuracy"], fine, coarse, t) for fine in range(4) for coarse in (4, 8, 16)
               for t, p in zip(cuts, count_minima(nb, xt, (fine, coarse, cuts))))
    base = count_minima(nb, x, (best[1], best[2], best[3:]))[0]
    confusion = torch.zeros(5, 5, dtype=torch.long, device=dev).index_put_((count, pred), torch.ones_like(count), True)
    res = {"parameters": n_params(net), "steps": steps, "test_maps": n_test,
           "resnet": scores(pred, count), "minima": {**scores(base, count), "smoothing": best[1:3], "threshold": best[3]},
           "constant": max((scores(torch.full_like(count, c), count) for c in range(5)), key=lambda r: r["accuracy"]),
           "confusion_true_by_predicted": confusion.tolist()}
    figure(out / "resnet.png", x, mask, count, pred, base, confusion, level)
    return "resnet", res


def figure(path, x, mask, count, pred, base, confusion, level):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 3))
    for i in range(3):
        k = int(torch.nonzero(count == (1, 3, 4)[i])[0])
        ax = fig.add_subplot(1, 4, i + 1, projection="mollweide")
        draw_map(ax, x[k, 0].cpu(), level, f"{count[k]} storm{'s' * (count[k] > 1)}: ResNet {pred[k]}, minima {base[k]}",
                 outline=mask[k].cpu(), cmap="RdBu_r", vmin=-4, vmax=4)
    ax = fig.add_subplot(1, 4, 4)
    c = (confusion / confusion.sum(1, keepdim=True).clamp_min(1)).cpu()
    ax.imshow(c, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            if c[i, j] >= 0.005:
                ax.text(j, i, f"{100 * c[i, j]:.0f}", ha="center", va="center", color="w" if c[i, j] > 0.5 else "k", fontsize=8)
    ax.set_xlabel("storms, ResNet")
    ax.set_ylabel("storms, truth")
    ax.set_title("% of the maps", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    cli(__doc__, main)
