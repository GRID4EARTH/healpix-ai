"""Scores of anomaly forecasts on HEALPix (equal-area cells: plain means)."""

from __future__ import annotations

import numpy as np


def _valid(f, o):
    return np.isfinite(f) & np.isfinite(o)


def rmse(f: np.ndarray, o: np.ndarray, axis=None) -> np.ndarray:
    m = _valid(f, o)
    d2 = np.where(m, (f - o) ** 2, 0.0)
    return np.sqrt(d2.sum(axis=axis) / np.maximum(m.sum(axis=axis), 1))


def acc(f: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Spatial anomaly correlation per map, over the last axis (cells), centred."""
    m = _valid(f, o)
    n = np.maximum(m.sum(-1, keepdims=True), 1)
    fz = np.where(m, f, 0.0)
    oz = np.where(m, o, 0.0)
    fc = np.where(m, f - fz.sum(-1, keepdims=True) / n, 0.0)
    oc = np.where(m, o - oz.sum(-1, keepdims=True) / n, 0.0)
    num = (fc * oc).sum(-1)
    den = np.sqrt((fc ** 2).sum(-1) * (oc ** 2).sum(-1))
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def lead_scores(forecast: np.ndarray, truth: np.ndarray, times_ok: np.ndarray) -> dict:
    """forecast, truth [n_leads, T, N] -> per-lead RMSE (all cells and times) and mean ACC."""
    f, o = forecast[:, times_ok], truth[:, times_ok]
    return {
        "rmse": [float(rmse(f[k], o[k])) for k in range(f.shape[0])],
        "acc": [float(np.nanmean(acc(f[k], o[k]))) for k in range(f.shape[0])],
    }


def index_correlation(forecast: np.ndarray, truth: np.ndarray, cells: np.ndarray,
                      times_ok: np.ndarray) -> list[float]:
    """Correlation in time of a box-mean index (e.g. Nino 3.4) per lead."""
    out = []
    for k in range(forecast.shape[0]):
        fi = np.nanmean(forecast[k][times_ok][:, cells], axis=1)
        oi = np.nanmean(truth[k][times_ok][:, cells], axis=1)
        ok = np.isfinite(fi) & np.isfinite(oi)
        out.append(float(np.corrcoef(fi[ok], oi[ok])[0, 1]) if ok.sum() > 2 else float("nan"))
    return out
