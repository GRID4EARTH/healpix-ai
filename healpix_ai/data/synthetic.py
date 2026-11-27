"""A synthetic stand-in for the daily ERA5 files, to test the whole chain.

The SST anomaly follows a damped response to a smooth atmospheric forcing
plus an "ENSO-like" oscillating pattern, with an annual cycle and a land
mask (NaN), in the layout written by :mod:`healpix_ai.era5.fetch`.
"""

from __future__ import annotations

import calendar
import json
from pathlib import Path

import numpy as np

from .. import grid
from ..era5.variables import VARIABLES


def write_synthetic(out: Path, level: int, years, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / f"L{level}").mkdir(parents=True, exist_ok=True)
    lon, lat = grid.lonlat(level)
    N = lon.size
    land = ((np.mod(lon, 360) > 20) & (np.mod(lon, 360) < 60) & (np.abs(lat) < 50)).astype(np.float32)
    enso = np.exp(-((lat / 10) ** 2) - ((np.mod(lon, 360) - 220) / 40) ** 2)
    cycle_amp = 2 + 0.1 * np.abs(lat)
    V = len(VARIABLES)
    sst_anom = np.zeros(N)
    f_state = rng.standard_normal(N) * 0.0
    day_count = 0
    for y in range(years[0], years[1] + 1):
        n = 366 if calendar.isleap(y) else 365
        arr = np.empty((n, V, N), np.float32)
        for d in range(n):
            phase = 2 * np.pi * d / n
            f_state = 0.9 * f_state + 0.3 * rng.standard_normal(N)      # weather noise
            osc = np.sin(2 * np.pi * day_count / (365 * 4.0))           # 4-year "ENSO"
            sst_anom = 0.98 * sst_anom + 0.01 * f_state + 0.02 * osc * enso
            sst = 290 + 10 * np.cos(np.deg2rad(lat)) + cycle_amp * np.cos(phase) + 3 * sst_anom
            arr[d, 0] = np.where(land > 0.5, np.nan, sst)
            for i in range(1, V):
                arr[d, i] = (i * 1.0 + np.cos(phase) + f_state * (1 + 0.1 * i)).astype(np.float32)
            arr[d, V - 1] = np.where(land > 0.5, np.nan, np.clip(-sst_anom, 0, 1))   # "sea ice"
            day_count += 1
        np.save(out / f"L{level}" / f"{y}.npy", arr)
    np.save(out / f"L{level}" / "static.npy", np.stack([land, (land < 0.5).astype(np.float32)]))
    (out / "meta.json").write_text(json.dumps({
        "variables": [dict(name=v.name, units=v.units, ocean=v.ocean) for v in VARIABLES],
        "synthetic": True}))
