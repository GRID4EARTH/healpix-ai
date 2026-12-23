"""Training loop, command line and maps shared by the tutorials."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .. import grid


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit(net, loss_fn, steps: int, lr: float = 2e-3, name: str = "", weight_decay: float = 1e-2, valid=None,
        checks: int = 10, average: float = 0.995):
    """Minimise ``loss_fn()`` (which draws its own batch) with AdamW and a cosine learning rate.

    With ``valid``, a function that scores the network on the validation years, the weights kept at
    the end are those of the best of ``checks`` scores: training longer cannot make things worse.
    What is scored and kept is a moving average of the weights over the last ``1 / (1 - average)``
    steps, steadier than the weights themselves.
    """
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    warm, t0, mean, best, kept = max(steps // 20, 1), time.time(), None, float("inf"), None
    smooth = [p.detach().clone() for p in params]
    for k in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * k / steps))
        loss = loss_fn()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(smooth, params, 1 - min(average, (k + 1) / (k + 10)))
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"{name}: the loss is {loss.item()} at step {k + 1}; look for NaN in the maps")
        mean = loss.item() if mean is None else 0.95 * mean + 0.05 * loss.item()
        if (k + 1) % max(steps // checks, 1) == 0:
            text = ""
            if valid is not None:
                now = [p.detach().clone() for p in params]
                net.eval()
                with torch.no_grad():
                    torch._foreach_copy_(params, smooth)
                    v = float(valid())
                text = f"  validation {v:.4f}"
                if v < best:
                    best, kept, text = v, copy.deepcopy(net.state_dict()), text + " *"
                with torch.no_grad():
                    torch._foreach_copy_(params, now)
                net.train()
            print(f"{name} step {k + 1}/{steps}  loss {mean:.4f}{text}  {time.time() - t0:.0f} s", flush=True)
    if kept is not None:
        net.load_state_dict(kept)
    net.eval()
    return best


def trained(weights, name: str, net, train):
    """Run ``train()``, which trains ``net``, and keep the result in the directory ``weights``.

    If the file is already there, read it instead.  Returns the best validation score.
    """
    path = None if weights is None else Path(weights) / f"{name}.pt"
    if path is not None and path.exists():
        d = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(d["net"])
        net.eval()
        print(f"{name}: weights read from {path}", flush=True)
        return d["best"]
    best = float(train())
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": net.state_dict(), "best": best}, path)
    return best


def n_params(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def location(level: int, device=None) -> torch.Tensor:
    """``[3, N]``: the cell centres as unit vectors.  Extra channels that tell a network where it is."""
    from .toy import unit_vectors
    return unit_vectors(level).T.to(device)


def patterns(x):
    """The patterns (EOFs) of maps ``x [n, p]``, strongest first, ``[k, p]``, and their variance ``[k]``."""
    x = x.double()
    if len(x) < x.shape[1]:
        _, s, e = torch.linalg.svd(x, full_matrices=False)
        return e.float(), (s ** 2 / len(x)).float()
    var, e = torch.linalg.eigh(x.T @ x / len(x))
    return e.T.flip(0).float(), var.flip(0).clamp_min(0).float()


def cli(doc: str, main, *flags):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/tutorials", help="directory of the scores and of the figures")
    p.add_argument("--quick", action="store_true", help="a few steps on random maps, to see that it runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", help="directory that keeps the trained networks; those already there are not trained again")
    for f, text in flags:
        p.add_argument(f"--{f}", action="store_true", help=text)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()
    name, res = main(out, a.quick, weights=a.weights, **{f: getattr(a, f) for f, _ in flags})
    res["minutes"] = round((time.time() - t0) / 60, 1)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def draw_map(ax, x, title: str = "", coast=None, center: float = 0.0, **kw):
    """One HEALPix map on a Mollweide axis (``subplot_kw={"projection": "mollweide"}``).

    ``coast`` is a land fraction, at any level, whose edge is drawn; ``center`` is the longitude in
    the middle of the map.
    """
    lon, lat = np.linspace(-180, 180, 481), np.linspace(-90, 90, 241)
    lo, la = np.meshgrid((lon[1:] + lon[:-1]) / 2, (lat[1:] + lat[:-1]) / 2)

    def pixels(m):
        level = round(math.log(len(m) / 12, 4))
        return np.asarray(m, dtype=float)[grid.lonlat_to_cell((lo.ravel() + center) % 360, la.ravel(), level)].reshape(lo.shape)
    ax.set_facecolor("0.8")                                                   # missing data
    im = ax.pcolormesh(np.radians(lon), np.radians(lat), pixels(x), rasterized=True, **kw)
    if coast is not None:
        ax.contour(np.radians(lo), np.radians(la), pixels(coast), [0.5], colors="k", linewidths=0.6)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return im
