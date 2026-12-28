"""ERA5 for the masked model: five surface fields and five upper-air variables, on HEALPix.

The maps come from the public copies of ERA5 of WeatherBench 2, one every 6 hours:

* surface, from the 0.7 degree copy, on cells of 100 km (level 6);
* upper air, five variables on five pressure levels, from the 5.6 degree copy, on cells of 410 km (level 4).

The files of the 0.7 degree copy hold two days each.  One file in two is read in the training and
validation years, all of them in the test years.  A download that stops goes on where it was.

    python -m healpix_ai.foundation.data                             # about 36 GB to transfer, 9 GB kept
    python -m healpix_ai.foundation.data --splits test2016 --first 2 # the first two files only, to try
    python -m healpix_ai.foundation.data --fields rain               # about 2.8 GB more, for the rain test

The rain is never an input of the masked model.  It is the answer of a test.  ERA5 does not observe it: a
forecast model computes it.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import grid
from ..tutorials import era5, storms

LEVEL, TOKEN_LEVEL = 6, 4                                          # surface maps, upper-air maps
# name: variable of the store, scale, offset
SURFACE = {
    "u10": ("10m_u_component_of_wind", 1.0, 0.0),                  # m/s
    "v10": ("10m_v_component_of_wind", 1.0, 0.0),                  # m/s
    "msl": ("mean_sea_level_pressure", 0.01, -1000.0),             # hPa above 1000
    "t2m": ("2m_temperature", 1.0, -273.15),                       # deg C
    "tcwv": ("total_column_water_vapour", 1.0, 0.0),               # kg/m2
}
UPPER = {
    "z": ("geopotential", 1 / 98.0665, 0.0),                       # decametres
    "t": ("temperature", 1.0, -273.15),                            # deg C
    "u": ("u_component_of_wind", 1.0, 0.0),                        # m/s
    "v": ("v_component_of_wind", 1.0, 0.0),                        # m/s
    "q": ("specific_humidity", 1000.0, 0.0),                       # g/kg
}
PRESSURE = (200, 300, 500, 700, 850)                               # hPa
# round heights of the pressure levels, removed from z so that half precision is enough
HEIGHT = (1200.0, 930.0, 565.0, 303.0, 145.0)
# split: its years, and one two-day file read in how many
SPLITS = {"train": (range(1998, 2010), 2), "valid": (range(2012, 2014), 2),
          "test2016": (range(2016, 2017), 1), "test2021": (range(2021, 2022), 1)}
RAIN = ("total_precipitation_6hr", 1000.0)                         # mm in the 6 hours that end at the time of the map
RAIN_FILES = 250                                                   # rain files read in the training years, evenly spread
PER_FILE = 8                                                       # maps in a file of the 0.7 degree copy


def steps(split: str, first: int | None = None) -> np.ndarray:
    """Positions in the stores (6-hourly, from 1959-01-01) of the maps of a split, whole files only."""
    years, every = SPLITS[split]
    start = np.concatenate([np.arange(f"{y}-01-01T00", f"{y + 1}-01-01T00", 6, dtype="datetime64[h]") for y in years])
    k = (start - era5.FIRST).astype(int) // 6
    files, n = np.unique(k // PER_FILE, return_counts=True)
    files = files[n == PER_FILE]                                   # a file across two splits belongs to neither
    files = files[files % every == 0][:first]
    return (files[:, None] * PER_FILE + np.arange(PER_FILE)).ravel()


def times(split: str, first: int | None = None) -> np.ndarray:
    return era5.FIRST + 6 * steps(split, first).astype("timedelta64[h]")


def _paths(split, name, first):
    stem = f"foundation_{split}_{name}" + ("" if first is None else f"_first{first}")
    return [era5.cache_dir() / f"{stem}{e}" for e in (".npy", ".part.npy", ".done.npy")]


def _fill(split, name, shape, jobs, work, workers, first):
    """Run ``work(job, out)`` for the jobs not done yet; each fills its own rows of the array."""
    final, part, mark = _paths(split, name, first)
    final.parent.mkdir(parents=True, exist_ok=True)
    again = part.exists() and mark.exists()
    done = np.load(mark) if again else np.zeros(len(jobs), bool)
    out = np.lib.format.open_memmap(part, "r+" if again else "w+", np.float16, shape)
    todo, t0 = np.nonzero(~done)[0], time.time()
    with ThreadPoolExecutor(workers) as pool:
        for b in range(0, len(todo), 8 * workers):
            now = todo[b: b + 8 * workers]
            list(pool.map(lambda i: work(jobs[i], out), now))
            out.flush()
            done[now] = True
            np.save(mark, done)
            print(f"{split} {name}: {done.sum()}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    del out
    part.replace(final)
    mark.unlink(missing_ok=True)


def download_surface(split: str, name: str, workers: int = 12, first: int | None = None):
    var, scale, offset = SURFACE[name]
    k = steps(split, first)
    if _paths(split, name, first)[0].exists():
        return
    _, read, meta = era5._open(storms.WIND, workers)
    if meta[f"{var}/.zarray"]["chunks"][0] != PER_FILE:
        raise ValueError(f"the files of {var} do not hold {PER_FILE} maps")
    ijw = era5.bilinear(read("longitude", "0"), read("latitude", "0"), LEVEL)

    def work(job, out):
        i, f = job
        out[i * PER_FILE: (i + 1) * PER_FILE] = era5.regrid(read(var, f"{f}.0.0"), ijw) * scale + offset
    _fill(split, name, (len(k), 12 * 4 ** LEVEL), list(enumerate(k[::PER_FILE] // PER_FILE)), work, workers, first)


def download_upper(split: str, name: str, workers: int = 12, first: int | None = None):
    var, scale, offset = UPPER[name]
    k = steps(split, first)
    if _paths(split, name, first)[0].exists():
        return
    _, read, meta = era5._open(era5.COARSE, workers)
    ijw = era5.bilinear(read("longitude", "0"), read("latitude", "0"), TOKEN_LEVEL)
    per = meta[f"{var}/.zarray"]["chunks"][0]
    if tuple(read("level", "0")) != era5.LEVELS:
        raise ValueError("the pressure levels of the store have changed")
    at = [era5.LEVELS.index(p) for p in PRESSURE]
    shift = -np.array(HEIGHT)[:, None] if name == "z" else offset

    def work(c, out):
        here = np.nonzero(k // per == c)[0]
        out[here] = era5.regrid(read(var, f"{c}.0.0.0")[k[here] % per][:, at], ijw) * scale + shift
    _fill(split, name, (len(k), len(PRESSURE), 12 * 4 ** TOKEN_LEVEL), np.unique(k // per), work, workers, first)


def rain_rows(split: str, first: int | None = None) -> np.ndarray:
    """Places, in the maps of a split, of those that have rain: all of them, or 250 files in the training years."""
    files = np.arange(len(steps(split, first)) // PER_FILE)
    if split == "train" and len(files) > RAIN_FILES:
        files = files[np.linspace(0, len(files) - 1, RAIN_FILES).round().astype(int)]
    return (files[:, None] * PER_FILE + np.arange(PER_FILE)).ravel()


def download_rain(split: str, workers: int = 12, first: int | None = None):
    var, scale = RAIN
    k = steps(split, first)[rain_rows(split, first)]
    if _paths(split, "rain", first)[0].exists():
        return
    _, read, meta = era5._open(storms.WIND, workers)
    if meta[f"{var}/.zarray"]["chunks"][0] != PER_FILE:
        raise ValueError(f"the files of {var} do not hold {PER_FILE} maps")
    ijw = era5.bilinear(read("longitude", "0"), read("latitude", "0"), LEVEL)

    def work(job, out):
        i, f = job
        out[i * PER_FILE: (i + 1) * PER_FILE] = np.maximum(era5.regrid(read(var, f"{f}.0.0"), ijw) * scale, 0)
    _fill(split, "rain", (len(k), 12 * 4 ** LEVEL), list(enumerate(k[::PER_FILE] // PER_FILE)), work, workers, first)


def load_rain(split: str, first: int | None = None):
    """``(rows, rain)``: the maps of the split that have rain, and their rain ``[len(rows), 49152]`` in mm."""
    return rain_rows(split, first), np.load(_paths(split, "rain", first)[0], mmap_mode="r")


def load(split: str, first: int | None = None) -> dict:
    """``{"time", "surface": {name: [T, 49152]}, "upper": {name: [T, 5, 3072]}}``, read from disk when used."""
    def one(name):
        return np.load(_paths(split, name, first)[0], mmap_mode="r")
    return {"time": times(split, first), "surface": {n: one(n) for n in SURFACE}, "upper": {n: one(n) for n in UPPER}}


def constants() -> np.ndarray:
    """``[2, 49152]``: land fraction and height of the ground (km)."""
    return np.stack([era5.constant("land", LEVEL), era5.constant("height", LEVEL)])


def fake(n: int = 16, seed: int = 0) -> dict:
    """Smooth random waves that move, to test the code without a download."""
    rng = np.random.default_rng(seed)

    def waves(level):
        lon, lat = (np.radians(a) for a in grid.lonlat(level))
        a, p, w = rng.normal(size=4), rng.uniform(0, 6, 4), rng.uniform(0.05, 0.3, 4)
        t = np.arange(n)[:, None]
        return 5 * sum(a[i] * np.cos((i + 1) * lon + p[i] + w[i] * t) * np.cos(lat) for i in range(4))
    return {"time": np.datetime64("2005-08-01T00", "h") + 6 * np.arange(n).astype("timedelta64[h]"),
            "surface": {k: waves(LEVEL).astype(np.float16) for k in SURFACE},
            "upper": {k: np.stack([waves(TOKEN_LEVEL) for _ in PRESSURE], 1).astype(np.float16) for k in UPPER}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--fields", nargs="+", default=[*SURFACE, *UPPER], choices=[*SURFACE, *UPPER, "rain"])
    p.add_argument("--first", type=int, help="only the first files of each split")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    for split in a.splits:
        for name in a.fields:
            if name == "rain":
                download_rain(split, a.workers, a.first)
            else:
                (download_surface if name in SURFACE else download_upper)(split, name, a.workers, a.first)


if __name__ == "__main__":
    main()
