"""ERA5 on HEALPix for the tutorials: small, public, downloaded once.

The source is the low-resolution copy of ERA5 published by WeatherBench 2 (6-hourly, from 1959),
read over HTTPS without an account.  Each variable is averaged in time, put on HEALPix cells and
kept in ``data/tutorials`` (or ``$HEALPIX_AI_DATA``), so the download happens once.

    python -m healpix_ai.tutorials.era5          # everything the tutorials need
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
FINE = STORE + "1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"     # 1.5 degree
YEARS = (1979, 2022)
TRAIN, VALID, TEST = (1979, 2009), (2010, 2014), (2015, 2022)

# name: ARCO name, store, HEALPix level, days between two maps, days averaged, scale, offset
FIELDS = {
    "msl": ("mean_sea_level_pressure", COARSE, 4, 1, 1, 0.01, -1000.0),            # hPa above 1000
    "t2m": ("2m_temperature", COARSE, 4, 1, 1, 1.0, -273.15),                      # deg C
    "u10": ("10m_u_component_of_wind", COARSE, 4, 1, 1, 1.0, 0.0),                 # m/s, eastward
    "sst_coarse": ("sea_surface_temperature", COARSE, 4, 1, 1, 1.0, -273.15),      # deg C, NaN on land
    "sst": ("sea_surface_temperature", FINE, 5, 10, 2, 1.0, -273.15),
}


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


def cache_dir() -> Path:
    return Path(os.environ.get("HEALPIX_AI_DATA", "data/tutorials"))


def fake(name: str):
    """Random maps in the place of ERA5, to test the code without a download."""
    level = FIELDS[name][2]
    days = np.concatenate([np.arange(f"{y}-01-01", f"{y}-03-01", dtype="datetime64[D]") for y in (1979, 1980, 2010, 2015)])
    days = days[:: FIELDS[name][3]]
    rng = np.random.default_rng(len(name))
    lon, lat = (np.radians(a) for a in grid.lonlat(level))
    waves = np.stack([np.cos(k * lon + p) * np.cos(lat) for k in (1, 2, 3) for p in (0, 1.5)])
    x = 10 + 0.3 * np.cumsum(rng.normal(size=(len(days), 6)), 0) @ waves + 0.2 * rng.normal(size=(len(days), len(lon)))
    if "sst" in name:
        x[:, land(level, quick=True) > 0.5] = np.nan
    return days, x.astype(np.float32)


def land(level: int, quick: bool = False) -> np.ndarray:
    """Land fraction of the cells ``[N]``, for the coastlines and the masks."""
    lon, lat = grid.lonlat(level)
    if quick:
        return (np.abs((lon % 360) - 60) < 40).astype(np.float32)
    path = cache_dir() / f"land_L{level}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        session, read, _ = _open(FINE)
        x = read("land_sea_mask", "0.0")
        np.save(path, regrid(x, bilinear(read("longitude", "0"), read("latitude", "0"), level)).astype(np.float32))
    return np.load(path)


def load(name: str, workers: int = 16, quick: bool = False):
    """``(days, x)``: the dates ``[T]`` (datetime64) and the maps ``[T, N]`` (float32) of a field."""
    if quick:
        return fake(name)
    path = cache_dir() / f"{name}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        days, x = download(name, workers)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, days=days.astype("datetime64[D]").astype(np.int32), x=x.astype(np.float16))
        tmp.replace(path)
    z = np.load(path)
    days, x = z["days"].astype("datetime64[D]"), z["x"].astype(np.float32)
    there = np.isfinite(x).any(1)                                              # the store has no "sst" in 2022
    return days[there], x[there]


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


def download(name: str, workers: int = 16):
    arco, store, level, every, window, scale, offset = FIELDS[name]
    _, read, meta = _open(store, workers)
    ijw = bilinear(read("longitude", "0"), read("latitude", "0"), level)
    per_chunk = meta[f"{arco}/.zarray"]["chunks"][0] // 4                            # days in a chunk
    day0 = np.datetime64("1959-01-01")                                             # the first map of the store
    first, last = np.datetime64(f"{YEARS[0]}-01-01"), np.datetime64(f"{YEARS[1]}-12-31")
    want = np.arange(int((first - day0).astype(int)), int((last - day0).astype(int)) + 1)
    if every > 1:                                                                  # one whole chunk per map
        want = want[(want % every == 0) & (want + window - 1 <= want[-1])]
        assert window == per_chunk and every % per_chunk == 0
    chunks = np.unique(want // per_chunk)

    def one(c):
        x = read(arco, f"{c}.0.0").reshape(per_chunk // window, 4 * window, *meta[f"{arco}/.zarray"]["shape"][1:])
        return c * per_chunk + window * np.arange(len(x)), regrid(x.mean(1), ijw) * scale + offset

    t0, days, out = time.time(), [], []
    with ThreadPoolExecutor(workers) as pool:
        for k, (d, x) in enumerate(pool.map(one, chunks)):
            keep = np.isin(d, want)
            days.append(d[keep])
            out.append(x[keep].astype(np.float32))
            if k % max(len(chunks) // 4, 1) == 0:
                print(f"downloading {name}: {k}/{len(chunks)}  {time.time() - t0:.0f} s", flush=True)
    return day0 + np.concatenate(days), np.concatenate(out)


# ---- anomalies ---------------------------------------------------------------------
def year_of(days):
    return days.astype("datetime64[Y]").astype(int) + 1970


def period(days, years) -> np.ndarray:
    """Which maps belong to the years ``(first, last)``."""
    y = year_of(days)
    return (y >= years[0]) & (y <= years[1])


def seasons(days, harmonics: int = 3) -> np.ndarray:
    """``[T, 1 + 2 harmonics]``: a constant and the sines and cosines of the day of the year."""
    p = 2 * math.pi * (days - days.astype("datetime64[Y]")).astype(int) / 365.25
    return np.stack([np.ones_like(p)] + [f(k * p) for k in range(1, harmonics + 1) for f in (np.cos, np.sin)], 1)


def anomalies(days, x, train=TRAIN):
    """Maps minus the usual annual cycle of each cell, which is fitted on the training years only."""
    tr, s = period(days, train), seasons(days)
    cycle = np.linalg.pinv(s[tr]) @ x[tr]                                      # NaN cells stay NaN
    return (x - s @ cycle).astype(np.float32), cycle.astype(np.float32)


if __name__ == "__main__":
    for f in FIELDS:
        d, v = load(f)
        print(f, v.shape, d[0], d[-1], "mean", round(float(np.nanmean(v)), 2), "std", round(float(np.nanstd(v)), 2),
              "missing", round(float(np.isnan(v).mean()), 3))
