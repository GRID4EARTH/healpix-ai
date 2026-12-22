"""From HEALPix maps to tokens: north-up patches centred on the cells of the token level.

A token is a square patch centred on one cell of ``token_level``, ``overlap`` times as
wide as this cell (``2**(level - token_level)`` pixels), cut by :class:`healpix_analyse.HealPixPatches`.  An
image is the set of the tokens of one cell of ``image_level``, in NESTED order:
its sub-cells are contiguous slices, which gives the crops and the masks.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
from healpix_geo import nested

from .config import patch_width

ELLIPSOID = "WGS84"
R_AUTHALIC = 6371007.2


def cell_size(level: int) -> float:
    """Side (m) of a square with the area of a cell."""
    return R_AUTHALIC * float(np.sqrt(4 * np.pi / (12 * 4.0 ** level)))


def children(ids, level: int, to_level: int) -> np.ndarray:
    """NESTED descendants, ``[n, 4**(to_level - level)]``."""
    q = 4 ** (to_level - level)
    return np.asarray(ids, dtype=np.int64)[:, None] * q + np.arange(q, dtype=np.int64)


def _unit(ids, level):
    lon, lat = nested.healpix_to_lonlat(np.asarray(ids, dtype=np.uint64).ravel(), int(level), ellipsoid=ELLIPSOID)
    lon, lat = np.radians(np.asarray(lon)), np.radians(np.asarray(lat))
    v = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    return v, lon, lat


def token_offsets(image_ids, image_level: int, token_level: int) -> np.ndarray:
    """East and north offsets of the tokens from the image centre, in token sizes: ``[n, T, 2]``."""
    image_ids = np.asarray(image_ids, dtype=np.int64)
    c, lon, lat = _unit(image_ids, image_level)
    v, _, _ = _unit(children(image_ids, image_level, token_level), token_level)
    v = v.reshape(len(image_ids), -1, 3) - c[:, None]
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
    s = R_AUTHALIC / cell_size(token_level)
    return np.stack([np.einsum("ntk,nk->nt", v, east), np.einsum("ntk,nk->nt", v, north)], -1).astype(np.float32) * s


def date_features(date) -> tuple[int, int]:
    """``(year - 1970, day of year)`` of a date, datetime64 or ISO string."""
    d = np.datetime64(date, "D").astype(dt.date)
    return d.year - 1970, d.timetuple().tm_yday


def extract_tokens(values, cell_ids, level: int, token_ids, token_level: int, *, min_weight: float = 0.5,
                   mode: str = "gauge", overlap: float = 1.0, batch: int = 8192, device="cpu") -> np.ndarray:
    """Cut the tokens ``token_ids`` out of a map.

    Parameters
    ----------
    values : ``[C, K]`` array, NaN where there is no data.
    cell_ids : ``[K]`` strictly increasing NESTED ids at ``level``.
    mode : "gauge" (north-up, bilinear reading) or "nested" (the cells as they are).
    overlap : width of the patch in cells of the token level.  North-up squares do not tile the
        diamond-shaped cells: with 1, 4 to 12 % of the ground is read by no token; 1.5 reads it all.

    Returns
    -------
    ``[T, C, N, N]`` float32
        Row 0 to the north and column 0 to the west in gauge mode.  Bilinear weights are
        renormalised over the valid cells; a pixel with less than ``min_weight`` of valid weight is NaN.
    """
    import torch
    from healpix_analyse import HealPixPatches

    values = np.asarray(values)
    cell_ids = np.asarray(cell_ids, dtype=np.int64)
    token_ids = np.asarray(token_ids, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != cell_ids.size:
        raise ValueError("values must be [C, K] with K = len(cell_ids).")
    if np.any(np.diff(cell_ids) <= 0):
        raise ValueError("cell_ids must be strictly increasing: sort the map first.")
    if mode == "nested" and overlap != 1:
        raise ValueError("nested tokens tile the cells: overlap must be 1.")
    C, N = values.shape[0], patch_width(level, token_level, overlap)
    wide = 2 ** math.ceil(math.log2(N))                  # HealPixPatches cuts powers of 2: crop the centre
    cut = slice((wide - N) // 2, (wide + N) // 2)
    out = np.empty((token_ids.size, C, N, N), np.float32)
    for i in range(0, token_ids.size, batch):
        tid = token_ids[i:i + batch]
        # the patches read their own cell and its nearest neighbours only
        ring = np.asarray(nested.kth_neighbourhood(tid.astype(np.uint64), token_level, math.ceil(overlap))).astype(np.int64)
        ring = np.unique(ring)
        dom = children(ring[ring >= 0], token_level, level).ravel()
        pos = np.minimum(np.searchsorted(cell_ids, dom), cell_ids.size - 1)
        x = np.where(cell_ids[pos] == dom, values[:, pos], np.nan).astype(np.float32)
        ok = np.isfinite(x)
        kw = {"ellipsoid": ELLIPSOID} if mode == "gauge" else {}
        op = HealPixPatches(level, wide, cell_ids=dom, centre_ids=tid, centres=token_level, mode=mode,
                            backend="torch", device=device, **kw)
        # [2, C, K]: the values with 0 for the holes, and the mask; one channel batch at a time
        xx = torch.as_tensor(np.stack([np.where(ok, x, 0.0), ok.astype(np.float32)]), device=device)
        y = op(xx)[:, :, 0, :, cut, cut].cpu().numpy()                     # [2, M, C, N, N]
        with np.errstate(invalid="ignore", divide="ignore"):
            y = np.where(y[1] >= min_weight, y[0] / y[1], np.nan)
        out[i:i + batch] = np.swapaxes(y, -1, -2) if mode == "gauge" else y
    return out
