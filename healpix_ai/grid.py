"""Full-sphere HEALPix helpers (NESTED ordering, level = log2(nside))."""

from __future__ import annotations

import numpy as np
from healpix_geo import nested

ELLIPSOID = "WGS84"   # the default of healpix-analyse; ERA5 latitudes are geodetic


def npix(level: int) -> int:
    return 12 * 4 ** int(level)


def cell_ids(level: int) -> np.ndarray:
    return np.arange(npix(level), dtype=np.uint64)


def lonlat(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Centres of every cell, degrees (lon in [0, 360) or [-180, 180) as healpix-geo gives)."""
    lon, lat = nested.healpix_to_lonlat(cell_ids(level), int(level), ellipsoid=ELLIPSOID)
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)


def lonlat_to_cell(lon, lat, level: int) -> np.ndarray:
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    ids = nested.lonlat_to_healpix(lon, lat, int(level), ellipsoid=ELLIPSOID)
    return np.asarray(ids, dtype=np.int64)


def box_cells(level: int, lon_min, lon_max, lat_min, lat_max) -> np.ndarray:
    """Cells whose centre is in a lon/lat box; lon bounds in [-180, 360)."""
    lon, lat = lonlat(level)
    lon = np.mod(lon, 360.0)
    lo, hi = np.mod(lon_min, 360.0), np.mod(lon_max, 360.0)
    in_lon = (lon >= lo) & (lon <= hi) if lo <= hi else (lon >= lo) | (lon <= hi)
    return np.flatnonzero(in_lon & (lat >= lat_min) & (lat <= lat_max))


def nino34_cells(level: int) -> np.ndarray:
    """Nino 3.4 box: 5S-5N, 170W-120W."""
    return box_cells(level, -170.0, -120.0, -5.0, 5.0)
