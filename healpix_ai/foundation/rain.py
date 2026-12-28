"""Is the masked model useful?  Second test: the rain, learned from a few maps.

The question: how much rain fell in each cell of 100 km between two maps 6 hours apart, from the wind,
the pressure, the temperature and the humidity of these maps.  The model never reads the rain when it is
pretrained.  The rain of ERA5 is computed by a forecast model from the same analyses, it is not observed:
the test measures what the methods get out of the maps, not how well they know the real rain.

A method receives ``n`` maps of rain and nothing else: it learns on three quarters of them, the last quarter
serves its choices (when to stop, the ridge, the threshold for heavy rain)::

    pretrained; pretrained, frozen; untrained, frozen; from scratch        as in few_labels
    ResNet                 whole maps
    network, cell by cell  a small network that reads one cell, with the quantities a meteorologist would
                           compute first: relative humidity, convergence of the wind and of the moisture
    regression             a linear regression on the same numbers and their squares

Scores: the squared error of log(1 + mm) divided by that of the usual rain of the cell and half-year
(1 = the usual rain, 0 = perfect), and for 10 mm or more hits / (hits + misses + false alarms).

    python -m healpix_ai.foundation.rain --weights runs/foundation/masked_0.pt --out runs/foundation
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import grid
from ..tutorials import resnet, storms
from ..tutorials.common import fit
from ..tutorials.fast import speed_up
from ..tutorials.toy import Neighbours
from . import data, windows as win
from .few_labels import StormHead, network
from .references import CENTRAL, N_WINDOWS
from .train import autocast

BUDGETS = (4, 20, 100, 1750)
HEAVY = 10.0                                                       # mm in 6 hours
CUTS = np.log1p(np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15.0]))
NETWORKS = ("pretrained", "pretrained, frozen", "untrained, frozen", "from scratch")
METHODS = (*NETWORKS, "ResNet", "network, cell by cell", "regression")
NPIX = 12 * 4 ** data.LEVEL


class Maps:
    """The fields of a split and the rain that goes with some of its maps."""

    def __init__(self, d: dict, rows, rain, constants, every: int = 1):
        self.d, self.rows, self.rain, self.constants = d, np.asarray(rows), rain, np.asarray(constants, np.float32)
        t, late = d["time"], self.rows > 0
        ok = np.zeros(len(self.rows), bool)
        k = self.rows[late]
        ok[late] = (t[k] - t[k - 1]).astype("timedelta64[h]").astype(int) == 6
        self.usable = np.nonzero(ok)[0][::every]                                             # the map before is there
        self.kept = {}

    @classmethod
    def load(cls, split: str, every: int = 1) -> "Maps":
        return cls(data.load(split), *data.load_rain(split), data.constants(), every)

    def answer(self, i) -> np.ndarray:
        """``[n, 49152]``: log(1 + mm)."""
        return np.log1p(np.stack([self.rain[k] for k in i]).astype(np.float32))

    def raw(self, i):
        """The two maps, in physical units: ``[n, 2, 5, 49152]`` and ``[n, 2, 5 levels, 5 variables, 3072]``."""
        def two(x):
            return np.stack([np.stack([x[k - 1], x[k]]) for k in self.rows[i]])
        return (np.stack([two(x) for x in self.d["surface"].values()], 2).astype(np.float32),
                np.stack([two(x) for x in self.d["upper"].values()], 3).astype(np.float32))

    def cells(self, k) -> np.ndarray:
        """``[49152, 100]``: the :func:`features` of one map, kept in memory (20 MB): several methods read them."""
        if k not in self.kept:
            self.kept[k] = features(self, [k])[0]
        return self.kept[k]

    def half(self, i) -> np.ndarray:
        """0 from November to April, 1 from May to October."""
        month = self.d["time"][self.rows[i]].astype("datetime64[M]").astype(int) % 12
        return ((month >= 4) & (month < 10)).astype(int)


def usual_rain(m: Maps) -> np.ndarray:
    """``[2, 49152]``: mean of log(1 + mm) in each cell for the two halves of the year, a little smoothed."""
    half, out = m.half(np.arange(len(m.rows))), np.zeros((2, NPIX), np.float32)
    for h in (0, 1):
        k = np.nonzero(half == h)[0]
        if len(k):
            out[h] = sum(m.answer([j])[0] for j in k) / len(k)
    return Neighbours(data.LEVEL).smooth(torch.as_tensor(out)).numpy()


# ---- the numbers of one cell -------------------------------------------------------
def features(m: Maps, i) -> np.ndarray:
    """``[n, 49152, 100]``: the fields of the cell, relative humidity, convergence of the wind and of the moisture."""
    s, u = m.raw(i)
    n, lat = len(s), grid.lonlat(data.LEVEL)[1]
    f6, f4 = storms.DivergenceCurl(data.LEVEL), storms.DivergenceCurl(data.TOKEN_LEVEL)
    t, q = u[:, :, :, 1], u[:, :, :, 4]
    p = np.array(data.PRESSURE, np.float32)[:, None]
    humid = q / 1000 * p / 0.622 / (6.112 * np.exp(17.67 * t / (t + 243.5))) * 100           # %
    div4 = np.asarray(f4(u[:, :, :, 2].reshape(-1, u.shape[-1]), u[:, :, :, 3].reshape(-1, u.shape[-1]))[0]).reshape(q.shape) * 1e5
    div, curl = (np.asarray(a).reshape(n, 2, NPIX) * 1e5 for a in f6(s[:, :, 0].reshape(-1, NPIX), s[:, :, 1].reshape(-1, NPIX)))
    place = np.concatenate([m.constants, [np.sin(np.radians(lat)), np.cos(2 * np.radians(lat))]])
    fine = np.concatenate([s.reshape(n, 10, NPIX), div, curl * np.sign(lat), div * s[:, :, 4], np.broadcast_to(place, (n, *place.shape))], 1)
    coarse = np.concatenate([u.reshape(n, 50, -1), humid.reshape(n, 10, -1), div4.reshape(n, 10, -1), (div4 * q).reshape(n, 10, -1)], 1)
    return np.nan_to_num(np.concatenate([fine, np.repeat(coarse, win.PIXELS, 2)], 1).transpose(0, 2, 1)).astype(np.float32)


class Cells:
    """What is learned cell by cell from the labelled maps; at most four million cells are read."""

    def __init__(self, m: Maps, learn, hold, dev, seed: int, most: float = 4e6):
        rng, some, x, y = np.random.default_rng(seed), max(int(most / len(learn)), 1), [], []
        for k in range(0, len(learn), 8):
            pick = rng.permutation(NPIX)[:some]
            x.append(torch.as_tensor(features(m, learn[k:k + 8])[:, pick]).flatten(0, 1))
            y.append(torch.as_tensor(m.answer(learn[k:k + 8])[:, pick]).flatten())
        x, self.y, self.dev = torch.cat(x).to(dev), torch.cat(y).to(dev), dev
        self.mean, self.std = x.mean(0), x.std(0).clamp_min(1e-6)
        self.x = self.norm(x)
        self.m, self.hold = m, hold

    def norm(self, x):
        return ((x - self.mean) / self.std).clamp(-6, 6)

    def maps(self, f, m: Maps, i):
        """``f`` applied to every cell of whole maps."""
        with torch.no_grad():
            return torch.stack([f(self.norm(torch.as_tensor(m.cells(int(k)), device=self.dev))) for k in i]).float()

    def regression(self):
        def both(x):
            return torch.cat([x, x ** 2, x.new_ones(len(x), 1)], 1)
        a = b = 0
        for x, y in zip(self.x.split(500000), self.y.split(500000)):
            x = both(x).double()
            a, b = a + x.T @ x / len(self.x), b + x.T @ y.double() / len(self.x)
        y, best = torch.as_tensor(self.m.answer(self.hold), device=self.dev), None
        for ridge in (1e-4, 1e-3, 1e-2, 1e-1):
            w = torch.linalg.solve(a + ridge * torch.eye(len(a), dtype=a.dtype, device=a.device), b).float()
            e = float(((self.maps(lambda x: both(x) @ w, self.m, self.hold).clamp_min(0) - y) ** 2).mean())
            if best is None or e < best[0]:
                best = e, w
        return lambda x: both(x) @ best[1]

    def network(self, steps: int = 3000):
        net = nn.Sequential(nn.Linear(self.x.shape[1], 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1)).to(self.dev)
        x = self.norm(torch.as_tensor(features(self.m, self.hold[:40])[:, ::8], device=self.dev).flatten(0, 1))
        y = torch.as_tensor(self.m.answer(self.hold[:40])[:, ::8], device=self.dev).flatten()

        def loss():
            i = torch.randint(len(self.x), (8192,), device=self.dev)
            return ((net(self.x[i])[:, 0] - self.y[i]) ** 2).mean()
        fit(net, loss, steps, name="network, cell by cell", valid=lambda: ((net(x)[:, 0] - y) ** 2).mean(), average=0.99)
        return lambda x: net(x)[:, 0]


# ---- the networks that see the neighbours ------------------------------------------
def rain_head(net: StormHead, level: float) -> StormHead:
    """The storm head with other answers: 16 numbers, the rain of the cells of level 6 in each cell of level 4."""
    last = nn.Linear(net.head[-1].in_features, win.PIXELS).to(net.head[-1].weight.device)
    with torch.no_grad():
        last.weight.mul_(0.1)
        last.bias.fill_(level)                                                               # starts from the mean rain
    net.head[-1] = last
    return net


class WholeMaps(nn.Module):
    """The ResNet of the tutorial with the fields themselves as input, not their anomalies."""

    def __init__(self, m: Maps, level: float, dev, widths=(32, 64, 96), blocks=(1, 1, 2)):
        super().__init__()
        s, u = m.raw(m.usable[:: max(len(m.usable) // 40, 1)])                               # their size: no rain is read
        for k, v in {"ms": s.mean((0, 1, 3))[:, None], "ss": s.std((0, 1, 3))[:, None] + 1e-6, "mu": u.mean((0, 1, 4))[..., None],
                     "su": u.std((0, 1, 4))[..., None] + 1e-6}.items():
            self.register_buffer(k, torch.as_tensor(v))
        c = m.constants
        self.register_buffer("ground", torch.as_tensor((c - c.mean(1, keepdims=True)) / (c.std(1, keepdims=True) + 1e-6)))
        self.net = speed_up(resnet.ResNet(data.LEVEL, 62, win.PIXELS, widths, blocks))
        with torch.no_grad():
            self.net.head.bias.fill_(level)
        self.to(dev)

    def forward(self, s, u):                                                                 # -> [B, 49152]
        s, u = ((a.float() - m) / d for a, m, d in ((s, self.ms, self.ss), (u, self.mu, self.su)))
        x = torch.cat([s.flatten(1, 2), u.flatten(1, 3).repeat_interleave(win.PIXELS, 2), self.ground.expand(len(s), -1, -1)], 1)
        return self.net(x).transpose(1, 2).flatten(1)


def learn_windows(net, m: Maps, w: win.Windows, learn, hold, batch: int = 128):
    dev = w.device
    rows = torch.as_tensor(m.rows, device=dev)
    kept = {int(k): torch.as_tensor(m.answer([k])[0], device=dev).view(-1, win.PIXELS).half() for k in (*learn, *hold[:40])}
    where = {k: j for j, k in enumerate(kept)}
    y = torch.stack(list(kept.values()))

    def error(maps, centres):
        with autocast(dev):
            out = net(w.cut(rows[maps], centres)).transpose(1, 2)                            # [B, 16 cells, 16]
        at = torch.as_tensor([where[int(k)] for k in maps], device=dev)
        return ((out.float() - y[at[:, None], w.cells[centres, :CENTRAL]].float()) ** 2).mean()
    ids = torch.as_tensor(np.asarray(learn), device=dev)
    pairs = torch.cartesian_prod(torch.as_tensor(np.asarray(hold[:40]), device=dev), torch.arange(N_WINDOWS, device=dev))
    return (lambda: error(ids[torch.randint(len(ids), (batch,), device=dev)], torch.randint(N_WINDOWS, (batch,), device=dev)),
            lambda: sum(error(*p.T) * len(p) for p in pairs.split(384)) / len(pairs))


def learn_maps(net, m: Maps, learn, hold, dev, rng, batch: int = 4):
    def error(i):
        with autocast(dev):
            out = net(*(torch.as_tensor(a, device=dev) for a in m.raw(i)))
        return ((out.float() - torch.as_tensor(m.answer(i), device=dev)) ** 2).mean()
    parts = [hold[:40][k:k + 8] for k in range(0, len(hold[:40]), 8)]
    return lambda: error(rng.choice(learn, batch)), lambda: sum(error(i) * len(i) for i in parts) / sum(map(len, parts))


@torch.no_grad()
def outputs(net, m: Maps, w, i, dev) -> torch.Tensor:
    """``[n, 49152]`` for the maps ``i`` of ``m``."""
    out = []
    for k in i:
        with autocast(dev):
            if isinstance(net, StormHead):
                q = net(w.cut(torch.full((N_WINDOWS,), int(m.rows[k]), device=dev), torch.arange(N_WINDOWS, device=dev)))
                out.append(q.transpose(1, 2).float().flatten())                              # centres and cells are in NESTED order
            else:
                out.append(net(*(torch.as_tensor(a, device=dev) for a in m.raw([k])))[0].float())
    return torch.stack(out)


# ---- the scores --------------------------------------------------------------------
def hits(out, y, cut: float) -> float:
    a, b = out >= cut, y >= np.log1p(HEAVY)
    return float((a & b).sum() / max((a | b).sum(), 1))


def score(out, y, usual, cut: float) -> dict:
    lat = np.abs(grid.lonlat(data.LEVEL)[1])
    e, v = (out - y) ** 2, (usual - y) ** 2
    bands = {"error": lat < 91, "error, tropics": lat < 25, "error, middle latitudes": (lat > 30) & (lat < 60)}
    return {**{k: float(e[:, b].mean() / v[:, b].mean()) for k, b in bands.items()}, "heavy rain": hits(out, y, cut)}


def run(method, n, draw, m, w, tests, usual, weights, steps, dev) -> dict:
    """One training and its scores.  ``m`` and ``w``: the training years; ``tests``: ``{split: (Maps, Windows)}``."""
    seed = 1000 * n + draw
    torch.manual_seed(seed)
    m.kept.clear()                                                  # each run draws other maps
    pick = np.random.default_rng((n, draw)).choice(m.usable, min(n, len(m.usable)), replace=False)
    hold, learn = pick[: len(pick) // 4], pick[len(pick) // 4:]
    if method in ("regression", "network, cell by cell"):
        c = Cells(m, learn, hold[:40], dev, seed)
        f = c.regression() if method == "regression" else c.network(2 * steps)

        def answer(maps, _, i):
            return c.maps(f, maps, i)
    else:
        level = float(m.answer(learn[:50]).mean())
        if method == "ResNet":
            net, lr = WholeMaps(m, level, dev), 2e-3
            loss, valid = learn_maps(net, m, learn, hold, dev, np.random.default_rng(seed))
        else:
            net, lr = network(method, weights, dev)
            loss, valid = learn_windows(rain_head(net, level), m, w, learn, hold)
        fit(net, loss, steps, lr=lr, name=f"{method}, {n} maps, draw {draw}", valid=valid, average=0.99)

        def answer(maps, windows, i):
            return outputs(net, maps, windows, i, dev)
    hold = hold[:40]
    out, y = answer(m, w, hold).clamp_min(0).cpu().numpy(), m.answer(hold)
    cut = CUTS[int(np.argmax([hits(out, y, c) for c in CUTS]))]
    res = {"method": method, "maps": n, "draw": draw, "threshold": float(np.expm1(cut))}
    for s, (maps, windows) in tests.items():
        i = maps.usable
        res[s] = score(answer(maps, windows, i).clamp_min(0).cpu().numpy(), maps.answer(i), usual[maps.half(i)], cut)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--out", default="runs/foundation")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--tests", nargs="+", default=["test2016", "test2021"])
    a = p.parse_args()
    from .train import prepare
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = prepare(dev, splits=("train", *a.tests))[1]
    m, tests = Maps.load("train"), {s: (Maps.load(s, every=5), w[s]) for s in a.tests}
    usual = usual_rain(m)
    path = Path(a.out) / "rain.jsonl"                                                        # a line per run; a rerun goes on
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["method"], r["maps"], r["draw"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    t0 = time.monotonic()
    for n in a.budgets:
        for draw in range(a.draws):
            for method in a.methods:
                if (method, n, draw) in done:
                    continue
                r = run(method, n, draw, m, w["train"], tests, usual, a.weights, a.steps, dev)
                with path.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                print(method, n, draw, {s: round(r[s]["error"], 3) for s in tests}, f"{time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
