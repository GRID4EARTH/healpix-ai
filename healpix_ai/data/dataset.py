"""Training windows of normalised pentad anomalies.

A sample starting at pentad ``t`` holds

* ``state``   [n_hist + K, S, N]  state anomalies t-n_hist+1 .. t+K (NaN over land
  for the ocean variables): the first ``n_hist`` are inputs, the last ``K``
  the targets of a K-step rollout;
* ``forcing`` [n_hist + K, F, N]  forcing anomalies over the same pentads.  With
  ``forcing_mode="prescribed"`` the forcing of pentad t+k is the ERA5 one (the
  ocean answers a known atmosphere: not a forecast, t2m and the fluxes reveal
  the SST); with ``"climatology"`` every forcing anomaly after pentad t is zero
  (the atmosphere is known only up to the start: a true forecast);
* ``season``  [n_hist + K, 4]     sin/cos of the pentad of year;
* ``t0``      index of pentad t.

Anomalies are divided by their train-period std (``stats.json``), so every
channel is of order one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .calendar import seasonal_features


FORCING_MODES = ("climatology", "prescribed")


def apply_forcing_mode(forcing: np.ndarray, n_hist: int, mode: str) -> np.ndarray:
    """forcing [W, F, N] over pentads t-n_hist+1 .. t+K: zero after t in climatology mode."""
    if mode == "climatology":
        forcing = np.array(forcing, copy=True)
        forcing[n_hist:] = 0.0
    return forcing


class PentadData:
    """The arrays of one level, memory-mapped."""

    def __init__(self, root: Path | str, level: int, in_memory: bool = False):
        d = Path(root) / f"L{level}"
        self.level = level
        mode = None if in_memory else "r"
        self.anom = np.load(d / "anomalies.npy", mmap_mode=mode)
        self.times = np.load(d / "times.npy")
        self.stats = json.loads((d / "stats.json").read_text())
        self.names = self.stats["variables"]
        self.std = np.array([self.stats["anomaly_std"][n] for n in self.names], np.float32)
        st = d / "static.npy"
        self.static = np.load(st) if st.exists() else None
        self.clim = np.load(d / "climatology.npy", mmap_mode="r")

    def index(self, names):
        return [self.names.index(n) for n in names]

    def years_mask(self, y0: int, y1: int) -> np.ndarray:
        return (self.times[:, 0] >= y0) & (self.times[:, 0] <= y1)


class RolloutDataset(Dataset):
    def __init__(self, data: PentadData, state_vars, forcing_vars, years, n_hist: int = 2,
                 rollout: int = 1, stride: int = 1, forcing_mode: str = "climatology"):
        if forcing_mode not in FORCING_MODES:
            raise ValueError(f"forcing_mode must be one of {FORCING_MODES}")
        self.forcing_mode = forcing_mode
        self.d = data
        self.si = data.index(state_vars)
        self.fi = data.index(forcing_vars)
        self.n_hist, self.rollout = int(n_hist), int(rollout)
        sel = np.flatnonzero(data.years_mask(*years))
        lo, hi = sel.min(), sel.max()
        # every pentad of the window inside the period (contiguous: one series)
        starts = np.arange(lo + self.n_hist - 1, hi - self.rollout + 1)
        self.starts = starts[::stride]
        self.season = seasonal_features(data.times[:, 1])

    def set_rollout(self, k: int):
        """Curriculum: lengthen the rollout; the starts shrink at the end of the period."""
        k = int(k)
        hi = self.starts.max() + self.rollout
        self.rollout = k
        self.starts = self.starts[self.starts <= hi - k]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        t = int(self.starts[i])
        sl = slice(t - self.n_hist + 1, t + self.rollout + 1)
        block = np.asarray(self.d.anom[sl])                          # [W, V, N]
        state = block[:, self.si] / self.d.std[self.si, None]
        forcing = apply_forcing_mode(block[:, self.fi] / self.d.std[self.fi, None],
                                     self.n_hist, self.forcing_mode)
        return {
            "state": torch.from_numpy(np.ascontiguousarray(state, dtype=np.float32)),
            "forcing": torch.from_numpy(np.nan_to_num(forcing).astype(np.float32)),
            "season": torch.from_numpy(self.season[sl]),
            "t0": t,
        }
