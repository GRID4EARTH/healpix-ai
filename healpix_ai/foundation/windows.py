"""From maps to tokens: anomalies of ERA5, cut in windows of 64 cells of 410 km.

A window is a cell of level 2 or 3 and the cells of level 4 around it, 64 in all: about 3700 km across.
In each of them, at each of two times 6 hours apart, there are nine tokens:

    wind, pressure, temperature, moisture       the 4 x 4 cells of level 6 inside the cell of level 4
    one per pressure level                      five numbers: height, temperature, wind, humidity

The tokens are the HEALPix cells themselves, in NESTED order.  They tile the sphere without overlap,
so a hidden token cannot be read in its neighbours.

What is cut is the anomaly: the map minus the usual value of the season and of the hour in each cell,
divided by the usual size of the anomalies at this latitude.  Both are fitted on the training years.
"""

from __future__ import annotations

import numpy as np
import torch

from .. import grid
from ..embedding.tokens import R_AUTHALIC, _unit, cell_size, children
from ..tutorials import era5
from . import data

SURFACE_GROUPS = {"wind": ("u10", "v10"), "pressure": ("msl",), "temperature": ("t2m",), "moisture": ("tcwv",)}
GROUPS = (*SURFACE_GROUPS, *(f"{p} hPa" for p in data.PRESSURE))
N_TIMES, N_PLACES, N_GROUPS, N_VALUES = 2, 64, len(GROUPS), 32     # tokens hold up to 32 numbers
N_TOKENS = N_TIMES * N_PLACES * N_GROUPS
PIXELS = 4 ** (data.LEVEL - data.TOKEN_LEVEL)
CENTRES = (2, 3)                                                   # levels of the cells in the middle


def used() -> torch.Tensor:
    """``[G, V]`` booleans: the numbers that exist in the tokens of each group."""
    m = torch.zeros(N_GROUPS, N_VALUES, dtype=torch.bool)
    for g, names in enumerate(SURFACE_GROUPS.values()):
        m[g, : PIXELS * len(names)] = True
    m[len(SURFACE_GROUPS):, : len(data.UPPER)] = True
    return m


# ---- the usual values --------------------------------------------------------------
def terms(times) -> np.ndarray:
    """``[T, 20]``: a constant and two harmonics of the year, for each of the four hours of the day."""
    hour = (times.astype("datetime64[h]") - times.astype("datetime64[D]")).astype(int)
    s = era5.seasons(times, 2)
    return np.concatenate([s * (hour == h)[:, None] for h in (0, 6, 12, 18)], 1).astype(np.float32)


class Normaliser:
    """The usual value in each cell, and the usual size of the anomalies at each latitude."""

    def __init__(self, usual: dict, size: dict):
        self.usual, self.size = usual, size

    @classmethod
    def fit(cls, d: dict, block: int = 512) -> "Normaliser":
        s = terms(d["time"])
        inverse = np.linalg.pinv(s.T @ s)
        usual, size = {}, {}
        for name, x in {**d["surface"], **d["upper"]}.items():
            c = sum(np.tensordot(s[i:i + block].T, np.asarray(x[i:i + block], np.float32), 1) for i in range(0, len(x), block))
            c = np.tensordot(inverse, c, 1).astype(np.float32)
            var = sum(((np.asarray(x[i:i + block], np.float32) - np.tensordot(s[i:i + block], c, 1)) ** 2).sum(0)
                      for i in range(0, len(x), block)) / len(x)
            usual[name], size[name] = c, cls._by_latitude(var)
        return cls(usual, size)

    @staticmethod
    def _by_latitude(var, step: float = 5.0) -> np.ndarray:
        """Root mean square over bands of latitude, read back by interpolation at the latitude of the cells."""
        lat = grid.lonlat(round(np.log(var.shape[-1] / 12) / np.log(4)))[1]
        middle = np.arange(-90 + step / 2, 90, step)
        band = np.clip(((lat + 90) // step).astype(int), 0, len(middle) - 1)
        n = np.bincount(band, minlength=len(middle))
        out = [np.interp(lat, middle[n > 0], np.sqrt(np.bincount(band, v, len(middle))[n > 0] / n[n > 0]))
               for v in var.reshape(-1, var.shape[-1])]
        return np.maximum(np.reshape(out, var.shape), 1e-3).astype(np.float32)

    def __call__(self, name: str, times, x) -> np.ndarray:
        return (np.asarray(x, np.float32) - np.tensordot(terms(times), self.usual[name], 1)) / self.size[name]

    def save(self, path):
        np.savez(path, **{f"usual_{k}": v for k, v in self.usual.items()}, **{f"size_{k}": v for k, v in self.size.items()})

    @classmethod
    def load(cls, path) -> "Normaliser":
        z = np.load(path)
        return cls(*({k[len(p):]: z[k] for k in z.files if k.startswith(p)} for p in ("usual_", "size_")))


# ---- the windows -------------------------------------------------------------------
def window(level: int):
    """The cells and their places for all the windows centred on the cells of ``level``.

    Returns ``cells [n, 64]``, ids at level 4, the children of the centre first, in NESTED order,
    then the others by distance, and ``xy [n, 64, 2]``, east and north offsets from the centre in cells of level 4.
    """
    ids = np.arange(12 * 4 ** level)
    c, lon, lat = _unit(ids, level)
    v, _, _ = _unit(np.arange(12 * 4 ** data.TOKEN_LEVEL), data.TOKEN_LEVEL)
    near = c @ v.T
    inside = children(ids, level, data.TOKEN_LEVEL)
    np.put_along_axis(near, inside, 3 - np.arange(inside.shape[1]) / inside.shape[1], 1)      # before all the others
    cells = np.argsort(-near, 1, kind="stable")[:, :N_PLACES]
    d = v[cells] - c[:, None]
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
    xy = np.stack([np.einsum("npk,nk->np", d, east), np.einsum("npk,nk->np", d, north)], -1)
    return cells, (xy * R_AUTHALIC / cell_size(data.TOKEN_LEVEL)).astype(np.float32)


class Windows:
    """All the maps of a split, ready to be cut.  ``cut`` gives a batch of windows.

    ``maps [T, 3072, G, V]`` in half precision: 0.9 MB per map and time, on ``device``.
    """

    def __init__(self, d: dict, norm: Normaliser, constants=None, device="cpu", block: int = 256):
        self.time, self.device = d["time"], torch.device(device)
        n, cells = len(self.time), 12 * 4 ** data.TOKEN_LEVEL
        # numbers that exist only: 5 x 16 of the surface, 5 x 5 of the upper air
        self.surface = torch.empty(n, cells, len(data.SURFACE), PIXELS, dtype=torch.float16, device=self.device)
        self.upper = torch.empty(n, cells, len(data.PRESSURE), len(data.UPPER), dtype=torch.float16, device=self.device)
        for i in range(0, n, block):
            t = self.time[i:i + block]
            for k, name in enumerate(data.SURFACE):
                x = norm(name, t, d["surface"][name][i:i + block]).reshape(len(t), cells, PIXELS)
                self.surface[i:i + block, :, k] = torch.as_tensor(x).half().to(self.device)
            for k, name in enumerate(data.UPPER):
                x = norm(name, t, d["upper"][name][i:i + block])
                self.upper[i:i + block, ..., k] = torch.as_tensor(x).half().to(self.device).transpose(1, 2)
        if constants is None:
            constants = np.zeros((2, 12 * 4 ** data.LEVEL), np.float32)
        self.ground = torch.as_tensor(np.asarray(constants, np.float32).reshape(2, cells, PIXELS), device=self.device).transpose(0, 1).flatten(1)
        tables = [window(v) for v in CENTRES]
        self.first = {v: k for v, k in zip(CENTRES, np.cumsum([0, *(len(t[0]) for t in tables)]))}
        self.cells = torch.as_tensor(np.concatenate([t[0] for t in tables]), device=self.device)
        self.xy = torch.as_tensor(np.concatenate([t[1] for t in tables]), device=self.device)
        # the centre as an id of the finest level, and how many of its digits are known
        self.ids = torch.as_tensor(np.concatenate([np.arange(len(t[0])) << 2 * (CENTRES[-1] - v) for v, t in zip(CENTRES, tables)]), device=self.device)
        self.depth = torch.as_tensor(np.concatenate([np.full(len(t[0]), v) for v, t in zip(CENTRES, tables)]), device=self.device)
        day = self.time.astype("datetime64[D]")
        self.date = torch.as_tensor(np.stack([self.time.astype("datetime64[Y]").astype(int), (day - self.time.astype("datetime64[Y]")).astype(int) + 1,
                                              (self.time - day).astype(int)], 1), device=self.device)
        step = np.diff(self.time).astype("timedelta64[h]").astype(int)
        self.usable = torch.as_tensor(np.nonzero(step == 6)[0] + 1, device=self.device)            # the map before is there

    def cut(self, t, w) -> dict:
        """The windows ``w [B]`` at the times ``t [B]`` and 6 hours before (first in the batch)."""
        t, w = (torch.as_tensor(a, device=self.device) for a in (t, w))
        when = torch.stack([t - 1, t], 1)[:, :, None]
        cells = self.cells[w]
        s, u = self.surface[when, cells[:, None]].float(), self.upper[when, cells[:, None]].float()   # [B, 2, 64, 5, .]
        x = s.new_zeros(len(t), N_TIMES, N_PLACES, N_GROUPS, N_VALUES)
        k = 0
        for g, names in enumerate(SURFACE_GROUPS.values()):
            x[:, :, :, g, : PIXELS * len(names)] = s[:, :, :, k: k + len(names)].flatten(3)
            k += len(names)
        x[:, :, :, len(SURFACE_GROUPS):, : len(data.UPPER)] = u
        return {"x": x, "xy": self.xy[w], "ground": self.ground[cells], "id": self.ids[w], "depth": self.depth[w], "date": self.date[t]}

    def draw(self, n: int, generator=None) -> dict:
        """A random batch: any time, any centre of the two levels (as many of each)."""
        def r(m):
            return torch.randint(m, (n,), device=self.device, generator=generator)
        a, b = (12 * 4 ** v for v in CENTRES)
        return self.cut(self.usable[r(len(self.usable))], torch.where(r(2) == 0, r(a), a + r(b)))
