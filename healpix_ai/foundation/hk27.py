"""One week of ERA5 already on HEALPix, 1 to 7 September 2024, as input of the masked model.

These data are a trial production, not an official product: hourly ERA5 converted from its native grid to
HEALPix cells.  They are read from an Icechunk store over HTTPS, without an account
(``pip install icechunk zarr``).

    python -m healpix_ai.foundation.hk27            # reads the week once, less than 1 GB

Two things make them comparable with the maps the model has learned from:

* the heights of the pressure levels are given above the ground: the height of the ground is added, from
  the 0.25 degree copy of ERA5, because a coarser one leaves errors of tens of metres in the mountains;
* the upper air of the training maps comes from means over 5.6 degrees.  The same means are taken
  here, from cells of 200 km (level 5), then read in the same way.

Contains modified Copernicus Climate Change Service information.
"""

from __future__ import annotations

import numpy as np

from .. import grid
from ..tutorials import era5
from . import data

STORE = ("https://data.grid4earth.eu/trials/jmdelouis-2026-12-22-era5-hk27-week/converted-mosaic/"
         "reanalysis-era5-hk27/p2026-12-01/ERA5_HK27_20240901_20240907.icechunk")
# our name: name there, scale, offset
SURFACE = {"u10": ("uas", 1.0, 0.0), "v10": ("vas", 1.0, 0.0), "msl": ("pres_msl", 0.01, -1000.0),
           "t2m": ("tas", 1.0, -273.15), "tcwv": ("prw", 1.0, 0.0)}
UPPER = {"z": ("gpsm", 0.1, 0.0), "t": ("ta", 1.0, -273.15), "u": ("ua", 1.0, 0.0), "v": ("va", 1.0, 0.0), "q": ("hus", 1000.0, 0.0)}


GROUND = era5.STORE + "1959-2023_01_10-wb13-6h-1440x721.zarr"
FROM = 5                                                           # level at which the upper air is read


def ground(level: int = FROM) -> np.ndarray:
    """Height of the ground in decametres, ``[N]``: means of the points of the 0.25 degree grid in each cell."""
    _, read, meta = era5._open(GROUND)
    a = meta["geopotential_at_surface/.zarray"]
    if a["chunks"] != a["shape"]:
        raise ValueError("the height of the ground is in several files")
    lon, lat = read("longitude", "0"), read("latitude", "0")
    x = read("geopotential_at_surface", "0.0")
    if x.shape != (len(lon), len(lat)):
        x = x.T
    lo, la = np.meshgrid(lon, np.clip(lat, -89.95, 89.95), indexing="ij")
    cell, w = grid.lonlat_to_cell(lo.ravel(), la.ravel(), level), np.cos(np.radians(la)).ravel()
    n = 12 * 4 ** level
    return np.bincount(cell, w * x.ravel(), n) / np.bincount(cell, w, n) / 98.0665


def as_coarse(x, points: int = 16) -> np.ndarray:
    """``[..., N]`` -> level 4 by way of means over the 64 x 32 boxes of the coarse copy of ERA5."""
    level = round(np.log(x.shape[-1] / 12) / np.log(4))
    lon, lat = np.arange(64) * 5.625, -87.1875 + 5.625 * np.arange(32)
    d = ((np.arange(points) + 0.5) / points - 0.5) * 5.625
    lo, la = np.meshgrid((lon[:, None] + d).ravel(), (lat[:, None] + d).ravel(), indexing="ij")
    cell = grid.lonlat_to_cell(lo.ravel() % 360, la.ravel(), level).reshape(64, points, 32, points)
    w = np.cos(np.radians(la)).reshape(cell.shape)
    boxes = np.zeros((*x.shape[:-1], 64, 32))
    for i in range(points):                                          # sixteen small sums rather than a big one
        boxes += (x[..., cell[:, i]] * w[:, i]).sum(-1)
    return era5.regrid(boxes / w.sum((1, 3)), era5.bilinear(lon, lat, data.TOKEN_LEVEL))


def download(path):
    import icechunk
    import zarr
    g = zarr.open_group(icechunk.Repository.open(icechunk.http_storage(STORE)).readonly_session("main").store, mode="r")["PT1H"]
    fine, upper = g[str(data.LEVEL)], g[str(FROM)]
    t = fine["time"]
    unit, origin = t.attrs["units"].split(" since ")
    hours = np.asarray(t[:]) / {"hours": 1, "minutes": 60, "seconds": 3600}[unit]
    time = np.datetime64(origin.replace(" ", "T")[:13], "h") + hours.astype(int).astype("timedelta64[h]")
    pick = np.nonzero(time.astype(int) % 6 == 0)[0]
    level = upper["pressure_level"]
    p = np.asarray(level[:], float) / (100 if level.attrs.get("units") == "Pa" else 1)
    at = [int(np.nonzero(p == q)[0][0]) for q in data.PRESSURE]
    out = {"time": time[pick].astype("datetime64[h]").astype(np.int64)}
    for name, (var, scale, offset) in SURFACE.items():
        out[name] = (fine[var][:][pick] * scale + offset).astype(np.float32)
        print(name, out[name].shape, flush=True)
    height = ground()
    for name, (var, scale, offset) in UPPER.items():
        x = upper[var][:][pick][:, at] * scale + offset
        x = as_coarse(x + height if name == "z" else x)
        out[name] = (x - np.array(data.HEIGHT)[:, None] if name == "z" else x).astype(np.float32)
        print(name, out[name].shape, flush=True)
    np.savez(path, **out)


def load() -> dict:
    """The week in the form of :func:`healpix_ai.foundation.data.load`, 28 maps."""
    path = era5.cache_dir() / "foundation_hk27.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download(path)
    z = np.load(path)
    return {"time": z["time"].astype("datetime64[h]"), "surface": {n: z[n] for n in SURFACE}, "upper": {n: z[n] for n in UPPER}}


if __name__ == "__main__":
    d = load()
    print(d["time"][0], d["time"][-1], len(d["time"]))
    for n, x in {**d["surface"], **d["upper"]}.items():
        print(n, "mean", round(float(x.mean()), 3), "std", round(float(x.std()), 3), "missing", float(np.isnan(x).mean()))
