"""A toy planet: maps of storms, and a weather whose best possible forecast is known.

Everything is generated on the fly at a low level (4: 3072 cells of 3.7 degrees), so the
tutorials need no download and never run out of training data.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import grid


def unit_vectors(level: int) -> torch.Tensor:
    """Cell centres as unit vectors, ``[N, 3]`` (the toy planet is a sphere)."""
    lon, lat = (np.radians(a) for a in grid.lonlat(level))
    return torch.as_tensor(np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1),
                           dtype=torch.float32)


class RandomField:
    """Gaussian random fields of unit variance with a power spectrum ``C_l ~ l**-slope``.

    A field is kept as its spherical-harmonic coefficients ``a [..., K]`` (complex, ``m >= 0``)
    and turned into a map by :meth:`to_map`.
    """

    def __init__(self, level: int = 4, lmax: int = 10, slope: float = 2.0, device="cpu"):
        from scipy.special import sph_harm_y
        lon, lat = (np.radians(a) for a in grid.lonlat(level))
        lm = np.array([(l, m) for l in range(1, lmax + 1) for m in range(l + 1)])
        self.l, self.m = (torch.as_tensor(lm[:, i], dtype=torch.float32, device=device) for i in (0, 1))
        y = np.stack([sph_harm_y(l, m, np.pi / 2 - lat, lon) * (1 if m == 0 else 2) for l, m in lm])
        self.y_re = torch.as_tensor(y.real, dtype=torch.float32, device=device)
        self.y_im = torch.as_tensor(y.imag, dtype=torch.float32, device=device)
        c = self.l ** -slope
        weight = torch.where(self.m == 0, 1.0, 2.0)
        self.cl = c * 4 * math.pi / (weight * c).sum()
        self.level, self.device = level, device

    def noise(self, *shape, generator=None) -> torch.Tensor:
        """Random coefficients with the spectrum of the field."""
        r = torch.randn(*shape, len(self.l), 2, generator=generator, device=self.device)
        im = torch.where(self.m == 0, 0.0, r[..., 1] * math.sqrt(0.5))        # m = 0 is real
        re = torch.where(self.m == 0, r[..., 0], r[..., 0] * math.sqrt(0.5))
        return torch.complex(re, im) * self.cl.sqrt()

    def to_map(self, a) -> torch.Tensor:
        """``[..., K]`` -> ``[..., N]``."""
        return a.real @ self.y_re - a.imag @ self.y_im


class ToyWeather(RandomField):
    """Waves carried around the planet by a wind, damped, and stirred by noise.

    One step multiplies each coefficient by ``rho * exp(-i m (U - c / (l (l + 1))))`` and adds
    noise that keeps the spectrum constant.  This is the linear barotropic vorticity equation:
    ``U`` is the wind (radians of longitude per step), the second term is the westward drift of
    the Rossby waves.  ``U`` is drawn once per sequence and never shown: one map does not tell
    it, several maps do.
    """

    def __init__(self, level: int = 4, lmax: int = 10, *, wind=(0.0, 0.3), rossby: float = 0.6,
                 memory: float = 30.0, device="cpu"):
        super().__init__(level, lmax, device=device)
        self.wind, self.rho = wind, math.exp(-1 / memory)
        self.drift = rossby / (self.l * (self.l + 1))

    def _turn(self, wind, k=1):
        return torch.polar(torch.ones(()).to(self.l), -k * self.m * (torch.as_tensor(wind)[..., None] - self.drift))

    def simulate(self, n: int, steps: int, generator=None):
        """Coefficients ``[n, steps, K]`` and the hidden wind ``[n]``."""
        lo, hi = self.wind
        u = lo + (hi - lo) * torch.rand(n, generator=generator, device=self.device)
        a, turn, amp = [self.noise(n, generator=generator)], self._turn(u), math.sqrt(1 - self.rho ** 2)
        for _ in range(steps - 1):
            a.append(self.rho * turn * a[-1] + amp * self.noise(n, generator=generator))
        return torch.stack(a, 1), u

    # ---- references --------------------------------------------------------------
    def spread(self, leads) -> torch.Tensor:
        """RMS error of the best forecast when the wind is known: the noise alone."""
        return torch.sqrt(1 - self.rho ** (2 * torch.as_tensor(leads, dtype=torch.float32)))

    def forecast_known_wind(self, last, u, steps: int):
        return torch.stack([self.rho ** k * self._turn(u, k) * last for k in range(1, steps + 1)], 1)

    def forecast_from_history(self, hist, steps: int, n_wind: int = 301):
        """The exact conditional mean given the maps ``hist [n, h, K]`` (Bayes on a grid of winds).

        With ``h = 1`` it is the best forecast from one map, which knows only the range of the wind.
        """
        w = torch.linspace(*self.wind, n_wind, device=self.device)
        turn = self._turn(w)                                                  # [W, K]
        logp = torch.zeros(len(hist), n_wind, device=self.device)
        var = self.cl * (1 - self.rho ** 2) * torch.where(self.m == 0, 2.0, 1.0)
        for t in range(hist.shape[1] - 1):
            r = hist[:, t + 1, None] - self.rho * turn * hist[:, t, None]
            logp -= (r.abs() ** 2 / var).sum(-1)
        p = torch.softmax(logp, 1).to(turn.dtype)
        return torch.stack([self.rho ** k * (p @ self._turn(w, k)) * hist[:, -1] for k in range(1, steps + 1)], 1)


class StormMaps:
    """Maps with 0 to 4 storms (compact lows) on a red-noise background.

    ``sample`` returns ``x [n, 1, N]``, ``count [n]`` and ``mask [n, N]`` (the cells within 1.5
    radii of a centre).  With ``gap=True`` a satellite-like swath is missing (NaN in ``x``).
    """

    max_storms = 4

    def __init__(self, level: int = 4, device="cpu"):
        self.field = RandomField(level, 16, device=device)
        self.v, self.level, self.device = unit_vectors(level).to(device), level, device

    def _points(self, *shape, generator=None):
        p = torch.randn(*shape, 3, generator=generator, device=self.device)
        return p / p.norm(dim=-1, keepdim=True)

    def sample(self, n: int, *, gap: bool = False, generator=None):
        g, k = generator, self.max_storms
        c = self._points(n, k, generator=g)
        for _ in range(100):                          # redraw the maps with two centres closer than 35 deg
            d = (c @ c.mT) - 2 * torch.eye(k, device=self.device)
            bad = (d > math.cos(math.radians(35))).flatten(1).any(1)
            if not bad.any():
                break
            c[bad] = self._points(int(bad.sum()), k, generator=g)
        count = torch.randint(0, k + 1, (n,), generator=g, device=self.device)
        here = torch.arange(k, device=self.device) < count[:, None]
        radius = torch.deg2rad(5 + 3 * torch.rand(n, k, 1, generator=g, device=self.device))
        depth = 2 + 1.5 * torch.rand(n, k, 1, generator=g, device=self.device)
        dist = torch.arccos((c @ self.v.T).clamp(-1, 1))                      # [n, k, N]
        storms = (depth * torch.exp(-0.5 * (dist / radius) ** 2) * here[..., None]).sum(1)
        mask = ((dist < 1.5 * radius) & here[..., None]).any(1)
        x = self.field.to_map(self.field.noise(n, generator=g)) - storms
        x = x + 0.2 * torch.randn(x.shape, generator=g, device=self.device)
        if gap:                                       # the band seen by no orbit, along a great circle
            pole = self._points(n, generator=g)
            width = torch.deg2rad(8 + 8 * torch.rand(n, 1, generator=g, device=self.device))
            x = x.masked_fill((pole @ self.v.T).abs() < torch.sin(width), float("nan"))
        return x[:, None], count, mask


class Neighbours:
    """The 8 neighbours of every cell, for the baselines: smoothing and local minima."""

    def __init__(self, level: int, device="cpu"):
        from healpix_geo import nested
        nb = np.asarray(nested.neighbours(grid.cell_ids(level), level)).astype(np.int64)
        me = np.arange(len(nb))[:, None]
        self.idx = torch.as_tensor(np.where(nb < 0, me, nb), device=device)

    def smooth(self, x, times: int = 1):
        """Mean of a cell and its neighbours, ignoring the missing ones."""
        for _ in range(times):
            s = torch.cat([x[..., None], x[..., self.idx]], -1)
            x = torch.nanmean(s, -1)
        return x

    def without_background(self, x, fine: int, coarse: int):
        """A lightly smoothed map minus a strongly smoothed one: what is left is compact."""
        s = self.smooth(x, fine)
        return s - self.smooth(s, coarse - fine)

    def minima(self, x):
        return (x[..., None] < x[..., self.idx]).sum(-1) >= 7                 # 7 neighbours at a few corners
