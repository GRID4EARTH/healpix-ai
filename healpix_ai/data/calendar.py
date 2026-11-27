"""Pentads: 73 five-day periods per year, the time step of the model.

Day ``d`` (0-based day of year) belongs to pentad ``d // 5`` of a 365-day
year; in a leap year 29 February joins the pentad of 28 February (pentad 11,
then six days long), so every year has exactly 73 pentads and pentad ``p``
covers the same dates every year.
"""

from __future__ import annotations

import calendar

import numpy as np

PENTADS_PER_YEAR = 73


def pentad_of_days(year: int) -> np.ndarray:
    """Pentad index (0..72) of every day of ``year``."""
    n = 366 if calendar.isleap(year) else 365
    d = np.arange(n)
    if n == 366:
        d = np.where(d >= 59, d - 1, d)   # day 59 = 29 Feb -> 58 (28 Feb), later days shift back
    return np.minimum(d // 5, PENTADS_PER_YEAR - 1)


def seasonal_features(slot: np.ndarray, n_harmonics: int = 2) -> np.ndarray:
    """[..., 2 * n_harmonics] sin/cos of the pentad of year."""
    a = 2 * np.pi * (np.asarray(slot, dtype=np.float64) + 0.5) / PENTADS_PER_YEAR
    feats = []
    for k in range(1, n_harmonics + 1):
        feats += [np.sin(k * a), np.cos(k * a)]
    return np.stack(feats, axis=-1).astype(np.float32)


def harmonic_fit(values: np.ndarray, n_harmonics: int = 3) -> np.ndarray:
    """Smooth a [73, ...] annual cycle by least squares on 1 + 2*n_harmonics terms.

    NaN slots are left out of the fit of their column; a column with too few
    valid slots stays NaN.
    """
    P = values.shape[0]
    a = 2 * np.pi * (np.arange(P) + 0.5) / P
    cols = [np.ones(P)]
    for k in range(1, n_harmonics + 1):
        cols += [np.sin(k * a), np.cos(k * a)]
    A = np.stack(cols, axis=1)                     # [P, M]
    flat = values.reshape(P, -1).astype(np.float64)
    ok = np.isfinite(flat)
    out = np.full_like(flat, np.nan)
    full = ok.all(axis=0)
    if full.any():                                 # the common case: one solve for all columns
        coef, *_ = np.linalg.lstsq(A, flat[:, full], rcond=None)
        out[:, full] = A @ coef
    for j in np.flatnonzero(~full & (ok.sum(axis=0) >= A.shape[1] + 2)):
        m = ok[:, j]
        coef, *_ = np.linalg.lstsq(A[m], flat[m, j], rcond=None)
        out[:, j] = A @ coef
    return out.reshape(values.shape).astype(np.float32)
