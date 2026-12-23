"""ERA5 on HEALPix for the tutorials: public, read without an account, downloaded once.

The source is the low-resolution copy of ERA5 published by WeatherBench 2 (6-hourly, from 1959),
read over HTTPS.  Each field is put on HEALPix cells and kept in ``data/tutorials`` (or
``$HEALPIX_AI_DATA``), so the download happens once.

    python -m healpix_ai.tutorials.era5          # everything the U-Net and forecast tutorials need
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import grid

STORE = "https://storage.googleapis.com/weatherbench2/datasets/era5/"
COARSE = STORE + "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"               # 5.6 degrees
FINE = STORE + "1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"          # 1.5 degree
FIRST = np.datetime64("1959-01-01T00", "h")                                             # the first map of the stores
YEARS = (1979, 2022)
TRAIN, VALID, TEST = (1979, 2009), (2010, 2014), (2015, 2022)

# name: variable of the store, pressure level, scale, offset.  One map every 12 hours, HEALPix level 4.
FIELDS = {
    "msl": ("mean_sea_level_pressure", None, 0.01, -1000.0),                             # hPa above 1000
    "t2m": ("2m_temperature", None, 1.0, -273.15),                                       # deg C
    "u10": ("10m_u_component_of_wind", None, 1.0, 0.0),                                  # m/s, eastward
    "v10": ("10m_v_component_of_wind", None, 1.0, 0.0),                                  # m/s, northward
    "tcwv": ("total_column_water_vapour", None, 1.0, 0.0),                               # kg/m2
    # height of a pressure level, in decametres, minus a round value that keeps the numbers small
    "z200": ("geopotential", 200, 1 / 98.0665, -1200.0),
    "z300": ("geopotential", 300, 1 / 98.0665, -930.0),
    "z500": ("geopotential", 500, 1 / 98.0665, -565.0),
    "z700": ("geopotential", 700, 1 / 98.0665, -303.0),
    "z850": ("geopotential", 850, 1 / 98.0665, -145.0),
}
LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)               # of the store
SST_DAYS = 4                                                                             # days between two maps of "sst"


def _get(session, url: str) -> bytes | None:
    for attempt in range(5):
        try:
            r = session.get(url, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def _open(store: str, workers: int = 16):
    import requests
    from numcodecs import get_codec
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
    meta = json.loads(_get(session, f"{store}/.zmetadata"))["metadata"]

    def read(var, key):
        a = meta[f"{var}/.zarray"]
        raw = _get(session, f"{store}/{var}/{key}")
        if raw is None:
            return np.full(a["chunks"], np.nan, a["dtype"])
        if a["compressor"]:
            raw = get_codec(a["compressor"]).decode(raw)
        return np.frombuffer(raw, a["dtype"]).reshape(a["chunks"], order=a["order"])
    return session, read, meta


# ---- from longitude-latitude to HEALPix --------------------------------------------
def bilinear(lon, lat, level: int):
    """Reading of a regular grid at the cell centres: ``(i, j, w)``, each ``[4, N]``."""
    clon, clat = grid.lonlat(level)
    x = ((clon - lon[0]) / (lon[1] - lon[0])) % len(lon)
    y = np.clip((clat - lat[0]) / (lat[1] - lat[0]), 0, len(lat) - 1)
    i0, j0 = np.floor(x).astype(int), np.minimum(np.floor(y).astype(int), len(lat) - 2)
    fx, fy = x - i0, y - j0
    i = np.stack([i0, i0 + 1, i0, i0 + 1]) % len(lon)
    return i, np.stack([j0, j0, j0 + 1, j0 + 1]), np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])


def regrid(x, ijw):
    """``[..., lon, lat]`` -> ``[..., N]``; land (NaN) is left out, NaN where it is the majority."""
    i, j, w = ijw
    v = x[..., i, j]
    ok = np.isfinite(v)
    s = (ok * w).sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s >= 0.5, np.where(ok, v * w, 0).sum(-2) / s, np.nan)


# ---- the files ---------------------------------------------------------------------
def cache_dir() -> Path:
    return Path(os.environ.get("HEALPIX_AI_DATA", "data/tutorials"))


def _steps(hours: int):
    """Positions in a store of the maps of ``YEARS``, one every ``hours``, and their times."""
    first, last = (np.datetime64(f"{y}-01-01T00", "h") for y in (YEARS[0], YEARS[1] + 1))
    times = np.arange(first, last, np.timedelta64(hours, "h"))
    return (times - FIRST).astype(int) // 6, times


def download(names, workers: int = 16):
    """The maps of ``names``, which share one variable of the store: ``(times, [len(names), T, N])``."""
    var = FIELDS[names[0]][0]
    _, read, meta = _open(COARSE, workers)
    ijw = bilinear(read("longitude", "0"), read("latitude", "0"), 4)
    per = meta[f"{var}/.zarray"]["chunks"][0]
    index, times = _steps(12)
    out = np.empty((len(names), len(index), 3072), np.float16)

    def one(c):
        here = index // per == c
        x = read(var, f"{c}.0.0.0" if FIELDS[names[0]][1] else f"{c}.0.0")[index[here] % per]
        for k, n in enumerate(names):
            _, level, scale, offset = FIELDS[n]
            out[k, here] = regrid(x if level is None else x[:, LEVELS.index(level)], ijw) * scale + offset
    chunks, t0 = np.unique(index // per), time.time()
    with ThreadPoolExecutor(workers) as pool:
        for k, _ in enumerate(pool.map(one, chunks)):
            if (k + 1) % (len(chunks) // 4) == 0:
                print(f"downloading {', '.join(names)}: {k + 1}/{len(chunks)}  {time.time() - t0:.0f} s", flush=True)
    return times, out


def download_sst(workers: int = 16):
    """The sea-surface temperature at level 5, means of two days, one map every ``SST_DAYS`` days."""
    var = "sea_surface_temperature"
    _, read, meta = _open(FINE, workers)
    ijw = bilinear(read("longitude", "0"), read("latitude", "0"), 5)
    assert meta[f"{var}/.zarray"]["chunks"][0] == 8                                      # two days in a chunk
    index, times = _steps(24)
    pick = index % (4 * SST_DAYS) == 0
    with ThreadPoolExecutor(workers) as pool:
        x = np.stack(list(pool.map(lambda c: regrid(read(var, f"{c}.0.0").mean(0), ijw) - 273.15, index[pick] // 8)))
    there = np.isfinite(x).any(1)                                                        # the store has no SST in 2022
    return times[pick][there], x[there].astype(np.float16)


def load(name: str, quick: bool = False):
    """``(times, x)``: the times ``[T]`` (datetime64, hours) and the maps ``[T, N]`` (float32) of a field."""
    if quick:
        return fake(name)
    path = cache_dir() / f"{name}_12h.npy" if name != "sst" else cache_dir() / f"sst_{SST_DAYS}d.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == "sst":
            times, x = download_sst()
            np.savez(path.with_suffix(".tmp.npz"), hours=times.astype(np.int64), x=x)
            path.with_suffix(".tmp.npz").replace(path)
        else:
            names = [n for n, f in FIELDS.items() if f[0] == FIELDS[name][0]]            # all the levels at once
            for n, x in zip(names, download(names)[1]):
                part = cache_dir() / f"{n}_12h.tmp.npy"
                np.save(part, x)
                part.replace(cache_dir() / f"{n}_12h.npy")
    if name == "sst":
        z = np.load(path)
        return z["hours"].astype("datetime64[h]"), z["x"].astype(np.float32)
    return _steps(12)[1], np.load(path).astype(np.float32)


def constant(name: str, level: int, quick: bool = False) -> np.ndarray:
    """``"land"`` (fraction) or ``"height"`` (of the ground, km) in the cells ``[N]``."""
    lon, lat = grid.lonlat(level)
    if quick:
        return ((np.abs((lon % 360) - 60) < 40) * (0.5 if name == "height" else 1.0)).astype(np.float32)
    path = cache_dir() / f"{name}_L{level}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _, read, _ = _open(FINE)
        x = read({"land": "land_sea_mask", "height": "geopotential_at_surface"}[name], "0.0")
        x = regrid(x, bilinear(read("longitude", "0"), read("latitude", "0"), level))
        np.save(path, (x / 9806.65 if name == "height" else x).astype(np.float32))
    return np.load(path)


def land(level: int, quick: bool = False) -> np.ndarray:
    """Land fraction of the cells ``[N]``, for the coastlines and the masks."""
    return constant("land", level, quick)


def fake(name: str):
    """Random maps in the place of ERA5, to test the code without a download."""
    level, step = (5, 24 * SST_DAYS) if name == "sst" else (4, 12)
    times = np.concatenate([np.arange(np.datetime64(f"{y}-01-01T00", "h"), np.datetime64(f"{y}-0{m}-01T00", "h"), step)
                            for y, m in ((1979, 3), (1980, 3), (2010, 2), (2015, 2))])
    rng = np.random.default_rng(len(name))
    lon, lat = (np.radians(a) for a in grid.lonlat(level))
    waves = np.stack([np.cos(k * lon + p) * np.cos(lat) for k in (1, 2, 3) for p in (0, 1.5)])
    x = 10 + 0.3 * np.cumsum(rng.normal(size=(len(times), 6)), 0) @ waves + 0.2 * rng.normal(size=(len(times), len(lon)))
    if name == "sst":
        x[:, land(level, quick=True) > 0.5] = np.nan
    return times, x.astype(np.float32)


# ---- anomalies ---------------------------------------------------------------------
def year_of(times):
    return times.astype("datetime64[Y]").astype(int) + 1970


def period(times, years) -> np.ndarray:
    """Which maps belong to the years ``(first, last)``."""
    y = year_of(times)
    return (y >= years[0]) & (y <= years[1])


def seasons(times, harmonics: int = 3) -> np.ndarray:
    """``[T, 1 + 2 harmonics]``: a constant and the sines and cosines of the day of the year."""
    p = 2 * math.pi * (times.astype("datetime64[D]") - times.astype("datetime64[Y]")).astype(int) / 365.25
    return np.stack([np.ones_like(p)] + [f(k * p) for k in range(1, harmonics + 1) for f in (np.cos, np.sin)], 1)


def usual_terms(times) -> np.ndarray:
    """The terms of the usual value of a cell: an annual cycle for each hour of the day (0 and 12 UTC)."""
    hour = (times.astype("datetime64[h]") - times.astype("datetime64[D]")).astype(int)
    s = seasons(times)
    return np.concatenate([s * (hour < 12)[:, None], s * (hour >= 12)[:, None]], 1)


def anomalies(times, x, train=TRAIN):
    """Maps minus the usual value of the season and hour in each cell, fitted on the training years only."""
    tr, s = period(times, train), usual_terms(times)
    usual = (np.linalg.pinv(s[tr]) @ x[tr]).astype(np.float32)                           # NaN cells stay NaN
    out = np.empty(x.shape, np.float32)
    for i in range(0, len(x), 4096):
        out[i:i + 4096] = x[i:i + 4096] - s[i:i + 4096].astype(np.float32) @ usual
    return out, usual


if __name__ == "__main__":
    for f in (*FIELDS, "sst"):
        d, v = load(f)
        print(f, v.shape, d[0], d[-1], "mean", round(float(np.nanmean(v)), 2), "std", round(float(np.nanstd(v)), 2),
              "missing", round(float(np.isnan(v).mean()), 3))
