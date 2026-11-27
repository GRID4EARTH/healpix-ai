"""Training windows of normalised pentad anomalies.

A sample starting at pentad ``t`` holds

* ``state``   [n_hist + K, S, N]  state anomalies t-n_hist+1 .. t+K (NaN over land
  for the ocean variables): the first ``n_hist`` are inputs, the last ``K``
  the targets of a K-step rollout;
* ``forcing`` [n_hist + K, F, N]  forcing anomalies over the same pentads (the
  forcing of pentad t+k is known when stepping t+k-1 -> t+k: prescribed ERA5);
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
                 rollout: int = 1, stride: int = 1):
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
        forcing = block[:, self.fi] / self.d.std[self.fi, None]
        return {
            "state": torch.from_numpy(np.ascontiguousarray(state, dtype=np.float32)),
            "forcing": torch.from_numpy(np.nan_to_num(forcing).astype(np.float32)),
            "season": torch.from_numpy(self.season[sl]),
            "t0": t,
        }
