"""What the masked model has to beat, and the questions both are asked.  Fixed before any training.

The questions are asked on the 192 windows centred on the cells of level 2.  Their 16 central cells
of level 4 tile the sphere, and only the hidden tokens of these cells at the last time are scored.

The references are linear.  Knowing the covariance of all the numbers of a window, fitted on the
training years for each latitude, the best linear estimate of the hidden numbers is

    hidden = C(hidden, seen) (C(seen, seen) + ridge)^-1 seen

With the same field as the only input this is optimal interpolation.  With everything it is the best that
a linear method can do; where a field is hidden everywhere, it is the regression from the other fields.
"""

from __future__ import annotations

import numpy as np
import torch

from . import windows as win

CENTRAL = 16
SURFACE = tuple(range(len(win.SURFACE_GROUPS)))
UPPER = tuple(range(len(win.SURFACE_GROUPS), win.N_GROUPS))
N_WINDOWS = 12 * 4 ** win.CENTRES[0]                                # the first of the table of Windows


def questions() -> dict:
    """``{name: hidden [2, 64, G]}``: the tokens hidden in every window."""
    out, none = {}, torch.zeros(win.N_TIMES, win.N_PLACES, win.N_GROUPS, dtype=torch.bool)
    out["hole"] = none.clone()
    out["hole"][:, :CENTRAL] = True                                 # a hole of 1600 km, all fields, both times
    out["next map"] = none.clone()
    out["next map"][1] = True                                       # the last map, from the one 6 hours before
    for g in SURFACE:
        name = "no " + win.GROUPS[g]
        out[name] = none.clone()
        out[name][:, :, g] = True                                   # one field, everywhere and at both times
    out["surface only"] = none.clone()
    out["surface only"][:, :, list(UPPER)] = True
    g = torch.Generator().manual_seed(0)
    rand = torch.rand(win.N_TOKENS, generator=g).argsort() >= win.N_TOKENS // 4
    out["random"] = rand.view_as(none)                              # three tokens in four
    return out


def scored(hide) -> torch.Tensor:
    m = torch.zeros_like(hide)
    m[1, :CENTRAL] = hide[1, :CENTRAL]
    return m


def numbers(tokens) -> torch.Tensor:
    """Booleans on tokens ``[2, 64, G]`` -> positions of their numbers in the flat window."""
    return torch.nonzero((tokens[..., None] & win.used()).flatten())[:, 0]


class Covariance:
    """Covariance of the numbers of a window, one matrix per latitude of the centre."""

    def __init__(self, w: win.Windows, samples: int = 200000, seed: int = 0, block: int = 1024, rings=None):
        self.all = numbers(torch.ones(win.N_TIMES, win.N_PLACES, win.N_GROUPS, dtype=torch.bool))
        self.position = torch.full((win.N_TOKENS * win.N_VALUES,), -1)
        self.position[self.all] = torch.arange(len(self.all))
        self.ring = rings_of_centres()
        self.windows, self.samples, self.block, self.seed = w, samples, block, seed
        self.rings = range(int(self.ring.max()) + 1) if rings is None else rings

    def __call__(self, ring: int) -> torch.Tensor:
        """``[n, n]`` for the centres of one latitude; computed when asked, one matrix is 0.7 GB."""
        w, rng = self.windows, np.random.default_rng((self.seed, ring))
        centres = np.nonzero(self.ring == ring)[0]
        n = min(self.samples, len(centres) * len(w.usable))
        pick = rng.choice(len(centres) * len(w.usable), n, replace=False)
        c = torch.zeros(len(self.all), len(self.all), device=w.device)
        index = self.all.to(w.device)
        for i in range(0, n, self.block):
            p = pick[i:i + self.block]
            x = w.cut(w.usable[torch.as_tensor(p // len(centres), device=w.device)], centres[p % len(centres)])["x"]
            x = x.flatten(1)[:, index]
            c.addmm_(x.T, x)
        return c / n


def rings_of_centres() -> np.ndarray:
    """The rank of the latitude of each of the 192 centres, from the north."""
    from .. import grid
    return np.unique(np.round(-grid.lonlat(win.CENTRES[0])[1], 6), return_inverse=True)[1]


class Linear:
    """The estimate of the hidden numbers of one question, for one latitude.

    ``kind``: "same field" reads the other places and times of the field it answers about, "all fields"
    reads everything that is seen.
    """

    def __init__(self, cov, position, hide, kind: str, ridges=(0.001, 0.003, 0.01, 0.03, 0.1, 0.3), groups=None):
        self.parts, self.ridges = [], ridges
        target = scored(hide)
        asked = groups or torch.nonzero(target.any(0).any(0))[:, 0].tolist()
        for some in ([asked] if kind == "all fields" else [[g] for g in asked]):
            a, b = ~hide, torch.zeros_like(hide)
            if kind == "same field":
                a = a & (torch.arange(win.N_GROUPS) == some[0])
            b[..., some] = target[..., some]
            seen, ask = numbers(a), numbers(b)
            if not len(seen):
                continue
            i, j = (position[k].to(cov.device) for k in (seen, ask))
            if min(i.min(), j.min()) < 0:
                raise ValueError("the covariance does not hold all the numbers of the question")
            c, r = cov[i][:, i], cov[i][:, j]
            for ridge in ridges:
                chol = torch.linalg.cholesky(c + ridge * torch.eye(len(i), device=c.device, dtype=c.dtype))
                self.parts.append((ridge, seen.to(c.device), ask.to(c.device), torch.cholesky_solve(r, chol).float()))

    def __call__(self, x) -> dict:
        """``x [B, 2, 64, G, V]`` -> ``{ridge: same shape}``, zero (the usual value) where nothing is said."""
        flat = x.flatten(1)
        out = {r: torch.zeros_like(flat) for r in self.ridges}
        for ridge, seen, ask, a in self.parts:
            out[ridge][:, ask] = flat[:, seen] @ a
        return {r: v.view_as(x) for r, v in out.items()}


def persistence(x, hide):
    """The nearest thing in time: the same token at the other time if it is seen, else the usual value."""
    other = x.flip(1)
    return torch.where(hide[..., None] & ~hide.flip(0)[..., None], other, torch.zeros_like(x))


class Errors:
    """Sums of squared errors by question, method and field; ``table`` gives the part of the variance left."""

    def __init__(self):
        self.sum, self.n = {}, {}
        self.used = win.used()

    def add(self, question: str, method: str, out, x, hide):
        m = (scored(hide)[..., None] & self.used).to(x.device)
        for name, y in ((method, out), ("usual value", torch.zeros_like(x))):
            e = (((y - x) ** 2) * m).double().sum((0, 1, 2, 4)).cpu()
            key = question, name
            self.sum[key] = self.sum.get(key, 0) + e
            self.n[key] = self.n.get(key, 0) + len(x) * m.sum((0, 1, 3)).cpu()

    def table(self) -> dict:
        """``{question: {method: {field: mean squared error, in units of the usual anomalies}}}``."""
        res = {}
        for (q, m), s in self.sum.items():
            n = self.n[q, m]
            res.setdefault(q, {})[m] = {win.GROUPS[g]: float(s[g] / n[g]) for g in range(win.N_GROUPS) if n[g]}
        return res
