"""Reference forecasts: persistence, damped persistence and a LIM.

All work on anomaly arrays [T, N] of one variable (NaN = land), one pentad
per step, and return forecasts [n_leads, T, N] where ``out[k-1, t]`` is the
forecast of pentad ``t + k`` issued at pentad ``t`` (NaN where ``t + k`` is
past the end).

HEALPix cells have equal areas, so no area weight enters the EOFs or the
scores.
"""

from __future__ import annotations

import numpy as np


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[: x.shape[0] - k] = x[k:]
    return out


def persistence(anom: np.ndarray, n_leads: int) -> np.ndarray:
    return np.stack([anom for _ in range(n_leads)])


def damped_persistence(anom: np.ndarray, n_leads: int, train: np.ndarray) -> np.ndarray:
    """x(t+k) = r^k x(t), r the per-pixel lag-1 autocorrelation of the train pentads."""
    a = anom[train]
    a0, a1 = a[:-1], a[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nansum(a0 * a1, axis=0) / np.nansum(a0 * a0, axis=0)
    r = np.clip(np.nan_to_num(r), 0.0, 1.0)
    return np.stack([anom * r ** k for k in range(1, n_leads + 1)])


class LIM:
    """Linear inverse model on the leading EOFs (Penland & Sardeshmukh 1995).

    dx/dt = L x + noise, fitted from the lag-``tau0`` covariance of the
    principal components: G(tau0) = C(tau0) C(0)^-1, L = log(G) / tau0;
    the forecast at lead k is exp(L k) x(t).
    """

    def __init__(self, n_eofs: int = 30, tau0: int = 1):
        self.n_eofs, self.tau0 = int(n_eofs), int(tau0)

    def fit(self, anom: np.ndarray, train: np.ndarray) -> "LIM":
        a = anom[train]
        self.cells = np.flatnonzero(np.isfinite(a).all(axis=0))   # ocean cells
        x = a[:, self.cells].astype(np.float64)
        self.mean = x.mean(axis=0)
        x = x - self.mean
        # EOFs from the SVD of the data matrix
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        self.eofs = vt[: self.n_eofs]                               # [M, n]
        self.explained = (s[: self.n_eofs] ** 2).sum() / (s ** 2).sum()
        pc = x @ self.eofs.T                                        # [T, M]
        c0 = pc[:-self.tau0].T @ pc[:-self.tau0] / (len(pc) - self.tau0)
        ct = pc[self.tau0:].T @ pc[:-self.tau0] / (len(pc) - self.tau0)
        G = ct @ np.linalg.inv(c0)
        w, V = np.linalg.eig(G)
        self.L = (V @ np.diag(np.log(w.astype(complex))) @ np.linalg.inv(V)).real / self.tau0
        lam = np.linalg.eigvals(self.L)
        self.unstable = bool((lam.real >= 0).any())
        return self

    def propagator(self, k: int) -> np.ndarray:
        w, V = np.linalg.eig(self.L)
        return (V @ np.diag(np.exp(w * k)) @ np.linalg.inv(V)).real

    def forecast(self, anom: np.ndarray, n_leads: int) -> np.ndarray:
        x = np.nan_to_num(anom[:, self.cells].astype(np.float64) - self.mean)
        pc = x @ self.eofs.T
        out = np.full((n_leads,) + anom.shape, np.nan, np.float32)
        for k in range(1, n_leads + 1):
            f = pc @ self.propagator(k).T
            out[k - 1][:, self.cells] = (f @ self.eofs + self.mean).astype(np.float32)
        return out


def targets(anom: np.ndarray, n_leads: int) -> np.ndarray:
    """[n_leads, T, N]: the verifying anomaly of each forecast."""
    return np.stack([_shift(anom, k) for k in range(1, n_leads + 1)])
