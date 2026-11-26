"""Daily means of ERA5 on HEALPix, one file per year, from ARCO-ERA5.

ARCO-ERA5 (``gs://gcp-public-data-arco-era5``, public, read over HTTPS
without credentials) stores the hourly 0.25 deg fields with one time step
per Zarr chunk.  A daily mean is the mean of ``--hours`` samples per day
(default 00, 06, 12, 18 UTC); for the heat fluxes each sample is the
accumulation over the hour before it, so the daily flux is a mean of four
one-hour fluxes, not of the full day.  The day is binned onto every
requested HEALPix level (see :mod:`healpix_ai.era5.regrid`).

Output, per level ``L``::

    <out>/L<L>/<year>.npy      float32 [n_days, n_vars, 12 * 4**L]
    <out>/L<L>/static.npy      float32 [2, 12 * 4**L]: land fraction, ocean validity of SST
    <out>/meta.json            variables, units, levels, source

Files are written to ``.tmp`` and renamed at the end, so a killed job leaves
no partial year and a rerun skips the years that are done.

Example (one year, levels 7 and 5)::

    python -m healpix_ai.era5.fetch --out $SCRATCH/era5hp --year 1990 --levels 7 5
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .regrid import ERA5_NLAT, ERA5_NLON, LatLonToHealpix
from .variables import STATIC_ARCO, VARIABLES

STORE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
EPOCH = dt.datetime(1900, 1, 1)   # ARCO time axis: hours since 1900-01-01


class ArcoReader:
    """Reads one 0.25 deg time step of one variable (one Zarr v2 chunk)."""

    def __init__(self, store: str = STORE, workers: int = 16, retries: int = 5):
        import requests
        from numcodecs import get_codec

        self.store = store.rstrip("/")
        self.session = requests.Session()   # honours HTTPS_PROXY / https_proxy
        adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
        self.session.mount("https://", adapter)
        self.retries = retries
        self.pool = ThreadPoolExecutor(workers)
        meta = self._get_json(".zmetadata")["metadata"]
        self.codecs, self.fill = {}, {}
        for name in [v.arco for v in VARIABLES] + [STATIC_ARCO]:
            za = meta[f"{name}/.zarray"]
            if za["shape"][1:] != [ERA5_NLAT, ERA5_NLON] or za["chunks"] != [1, ERA5_NLAT, ERA5_NLON]:
                raise RuntimeError(f"unexpected layout for {name}: {za['shape']} {za['chunks']}")
            if za.get("filters"):
                raise RuntimeError(f"filters not supported for {name}: {za['filters']}")
            self.codecs[name] = get_codec(za["compressor"])
            self.fill[name] = za.get("fill_value")

    def _get(self, key: str) -> bytes | None:
        url = f"{self.store}/{key}"
        for attempt in range(self.retries):
            try:
                r = self.session.get(url, timeout=120)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                return r.content
            except Exception:   # network hiccup: back off and retry
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        return None

    def _get_json(self, key: str):
        return json.loads(self._get(key))

    def field(self, name: str, hour_index: int) -> np.ndarray:
        raw = self._get(f"{name}/{hour_index}.0.0")
        if raw is None:   # chunk absent: the fill value
            fill = self.fill[name]
            return np.full((ERA5_NLAT, ERA5_NLON), np.nan if fill in (None, "NaN") else fill, np.float32)
        buf = self.codecs[name].decode(raw)
        return np.frombuffer(buf, dtype="<f4").reshape(ERA5_NLAT, ERA5_NLON)

    def fields(self, requests_: list[tuple[str, int]]) -> list[np.ndarray]:
        return list(self.pool.map(lambda nr: self.field(*nr), requests_))


def hour_index(day: dt.date, hour: int) -> int:
    t = dt.datetime(day.year, day.month, day.day, hour)
    return int((t - EPOCH).total_seconds() // 3600)


def days_of_year(year: int) -> list[dt.date]:
    d0 = dt.date(year, 1, 1)
    n = (dt.date(year + 1, 1, 1) - d0).days
    return [d0 + dt.timedelta(days=i) for i in range(n)]


def daily_mean(reader: ArcoReader, day: dt.date, hours) -> np.ndarray:
    """[n_vars, 721, 1440] daily mean on the ERA5 grid, converted units."""
    reqs = [(v.arco, hour_index(day, h)) for v in VARIABLES for h in hours]
    flds = reader.fields(reqs)
    out = np.empty((len(VARIABLES), ERA5_NLAT, ERA5_NLON), np.float32)
    k = 0
    for i, v in enumerate(VARIABLES):
        stack = np.stack(flds[k:k + len(hours)])
        k += len(hours)
        if not v.ocean and not np.isfinite(stack).any():
            raise RuntimeError(f"{v.arco} is empty on {day}: beyond the end of ARCO-ERA5?")
        # every sample of an ocean variable has the same land NaN; a plain mean keeps them
        out[i] = stack.mean(axis=0) * v.scale
    return out


def write_static(reader: ArcoReader, ops: dict[int, LatLonToHealpix], out: Path, sample_day: dt.date):
    lsm = reader.field(STATIC_ARCO, hour_index(sample_day, 0))
    sst = reader.field("sea_surface_temperature", hour_index(sample_day, 0))
    for L, op in ops.items():
        path = out / f"L{L}" / "static.npy"
        if path.exists():
            continue
        land = op.fraction(lsm)
        sst_ok = np.isfinite(op(sst, ocean=True)).astype(np.float32)
        np.save(path, np.stack([land, sst_ok]))


def fetch_year(out: Path, year: int, levels, hours, workers: int, days: int | None = None):
    out.mkdir(parents=True, exist_ok=True)
    for L in levels:
        (out / f"L{L}").mkdir(exist_ok=True)
    todo = [L for L in levels if not (out / f"L{L}" / f"{year}.npy").exists()]
    meta = {
        "source": STORE, "hours_utc": list(hours), "levels": list(levels),
        "variables": [dict(name=v.name, arco=v.arco, units=v.units, ocean=v.ocean, role=v.role)
                      for v in VARIABLES],
        "static": ["land_fraction", "sst_valid"], "ordering": "NESTED", "ellipsoid": "WGS84",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    reader = ArcoReader(workers=workers)
    ops = {L: LatLonToHealpix(L) for L in levels}
    write_static(reader, ops, out, dt.date(year, 1, 1))
    if not todo:
        print(f"{year}: done already", flush=True)
        return
    dlist = days_of_year(year)[:days] if days else days_of_year(year)
    mm = {L: np.lib.format.open_memmap(out / f"L{L}" / f"{year}.npy.tmp", mode="w+",
                                       dtype=np.float32, shape=(len(dlist), len(VARIABLES), 12 * 4 ** L))
          for L in todo}
    t0 = time.time()
    for d, day in enumerate(dlist):
        f = daily_mean(reader, day, hours)
        for L in todo:
            for i, v in enumerate(VARIABLES):
                mm[L][d, i] = ops[L](f[i], ocean=v.ocean)
        if d % 30 == 0:
            print(f"{year} day {d + 1}/{len(dlist)}  {time.time() - t0:.0f} s", flush=True)
    for L in todo:
        mm[L].flush()
        del mm[L]
        tmp = out / f"L{L}" / f"{year}.npy.tmp"
        os.replace(tmp, out / f"L{L}" / f"{year}.npy")
    print(f"{year}: {len(dlist)} days in {time.time() - t0:.0f} s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--year", type=int, nargs="+", required=True)
    p.add_argument("--levels", type=int, nargs="+", default=[7, 5])
    p.add_argument("--hours", type=int, nargs="+", default=[0, 6, 12, 18])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--days", type=int, default=None, help="only the first N days (tests)")
    a = p.parse_args(argv)
    for y in a.year:
        fetch_year(a.out, y, a.levels, a.hours, a.workers, a.days)


if __name__ == "__main__":
    sys.exit(main())
