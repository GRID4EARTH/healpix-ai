"""Training loop, command line and maps shared by the tutorials."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .. import grid


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit(params, loss_fn, steps: int, lr: float = 2e-3, name: str = "", weight_decay: float = 1e-4):
    """Minimise ``loss_fn()`` (which draws its own batch) with AdamW and a cosine learning rate."""
    params = [p for p in params if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    warm, t0, mean = max(steps // 20, 1), time.time(), None
    for k in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * k / steps))
        loss = loss_fn()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        mean = loss.item() if mean is None else 0.95 * mean + 0.05 * loss.item()
        if (k + 1) % max(steps // 8, 1) == 0:
            print(f"{name} step {k + 1}/{steps}  loss {mean:.4f}  {time.time() - t0:.0f} s", flush=True)
    return mean


def n_params(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def cli(doc: str, main):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/tutorials", help="directory of the scores and of the figure")
    p.add_argument("--quick", action="store_true", help="a few steps only, to see that it runs")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()
    name, res = main(out, a.quick)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def draw_map(ax, x, level: int, title: str = "", outline=None, **kw):
    """One HEALPix map on a Mollweide axis (``subplot_kw={"projection": "mollweide"}``).

    ``outline`` is a mask whose edge is drawn.
    """
    lon, lat = np.linspace(-180, 180, 361), np.linspace(-90, 90, 181)
    lo, la = np.meshgrid((lon[1:] + lon[:-1]) / 2, (lat[1:] + lat[:-1]) / 2)
    cells = grid.lonlat_to_cell(lo.ravel(), la.ravel(), level).reshape(lo.shape)
    ax.set_facecolor("0.8")                                                   # missing data
    im = ax.pcolormesh(np.radians(lon), np.radians(lat), np.asarray(x, dtype=float)[cells], rasterized=True, **kw)
    if outline is not None and np.asarray(outline).any():
        ax.contour(np.radians(lo), np.radians(la), np.asarray(outline, dtype=float)[cells], [0.5], colors="k", linewidths=1)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return im
