"""Area-weighted binning of the ERA5 0.25 deg grid onto HEALPix cells.

Each 0.25 deg grid point falls in one HEALPix cell; the cell value is the
mean of its points weighted by their area (cos latitude), NaN points left
out.  At level 7 (about 0.46 deg) a cell holds 3 to 4 points at the
equator and many more near the poles.  A cell that holds no point (rare,
at the finest levels) takes the value of the grid point nearest to its
centre.

For an ocean variable (NaN over land) the cell is NaN when less than
``min_valid`` of its area is valid, so that coastal cells are not the mean
of one or two sea points.
"""

from __future__ import annotations

import numpy as np

from .. import grid

ERA5_NLAT, ERA5_NLON, ERA5_DEG = 721, 1440, 0.25


def era5_lonlat():
    lat = 90.0 - ERA5_DEG * np.arange(ERA5_NLAT)          # 90 .. -90
    lon = ERA5_DEG * np.arange(ERA5_NLON)                  # 0 .. 359.75
    return lon, lat


class LatLonToHealpix:
    """Binning operator from the ERA5 grid [721, 1440] to a HEALPix level."""

    def __init__(self, level: int, min_valid: float = 0.5):
        self.level = int(level)
        self.min_valid = float(min_valid)
        lon, lat = era5_lonlat()
        LON, LAT = np.meshgrid(lon, lat)
        self.ids = grid.lonlat_to_cell(LON.ravel(), LAT.ravel(), level)
        # area of a grid point: cos(lat), with half a row at the poles
        w = np.cos(np.deg2rad(LAT.ravel()))
        pole = np.abs(LAT.ravel()) == 90.0
        w[pole] = np.sin(np.deg2rad(ERA5_DEG / 2)) / 2
        self.w = w
        n = grid.npix(level)
        self.wsum = np.bincount(self.ids, weights=w, minlength=n)
        empty = np.flatnonzero(self.wsum == 0)
        if empty.size:
            clon, clat = grid.lonlat(level)
            i = np.clip(np.rint((90.0 - clat[empty]) / ERA5_DEG), 0, ERA5_NLAT - 1).astype(int)
            j = np.rint(np.mod(clon[empty], 360.0) / ERA5_DEG).astype(int) % ERA5_NLON
            self.empty, self.empty_src = empty, i * ERA5_NLON + j
        else:
            self.empty = self.empty_src = np.empty(0, dtype=np.int64)

    def __call__(self, field: np.ndarray, ocean: bool = False) -> np.ndarray:
        x = np.asarray(field, dtype=np.float64).reshape(-1)
        ok = np.isfinite(x)
        wv = np.where(ok, self.w, 0.0)
        n = self.wsum.size
        num = np.bincount(self.ids, weights=wv * np.where(ok, x, 0.0), minlength=n)
        den = np.bincount(self.ids, weights=wv, minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = num / den
        frac = np.divide(den, self.wsum, out=np.zeros(n), where=self.wsum > 0)
        if ocean:
            out[frac < self.min_valid] = np.nan
        else:
            out[den == 0] = np.nan
        if self.empty.size:
            out[self.empty] = x[self.empty_src]
        return out.astype(np.float32)

    def fraction(self, field: np.ndarray) -> np.ndarray:
        """Area-weighted mean of a [0, 1] field (e.g. the land-sea mask)."""
        x = np.nan_to_num(np.asarray(field, dtype=np.float64).reshape(-1))
        n = self.wsum.size
        num = np.bincount(self.ids, weights=self.w * x, minlength=n)
        out = np.divide(num, self.wsum, out=np.zeros(n), where=self.wsum > 0)
        if self.empty.size:
            out[self.empty] = x[self.empty_src]
        return out.astype(np.float32)
