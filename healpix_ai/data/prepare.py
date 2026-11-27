"""Daily HEALPix files -> pentad means -> per-pixel climatology -> anomalies.

Input: ``<raw>/L<L>/<year>.npy`` [days, V, N] from :mod:`healpix_ai.era5.fetch`.
Output in ``<out>/L<L>/``::

    pentads.npy      float32 [T, V, N]   pentad means (T = 73 * n_years)
    times.npy        int32   [T, 2]      (year, pentad of year)
    climatology.npy  float32 [73, V, N]  per-pixel annual cycle of the train years,
                                         smoothed by 3 harmonics
    anomalies.npy    float32 [T, V, N]   pentads - climatology - linear trend
    trend.npy        float32 [2, V, N]   per-pixel offset and slope (per year) of the trend
    stats.json       per-variable std of the anomalies (train years, valid cells),
                     used to normalise the network inputs

The climatology and the trend use only the train years, so the validation
and test anomalies carry no information from those years.  The trend is a
straight line per pixel and variable, fitted on the train anomalies and
extrapolated: the warming that continues after the train period at the
same rate is removed, a faster warming leaves a residual.  ``--no-detrend``
keeps it.

Example::

    python -m healpix_ai.data.prepare --raw $SCRATCH/era5hp --level 7 \
        --years 1979 2025 --train 1979 2010
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from .calendar import PENTADS_PER_YEAR, harmonic_fit, pentad_of_days


def pentad_means(daily: np.ndarray, year: int) -> np.ndarray:
    """[days, V, N] -> [73, V, N]; NaN where every day of the pentad is NaN."""
    p = pentad_of_days(year)[: daily.shape[0]]
    out = np.full((PENTADS_PER_YEAR,) + daily.shape[1:], np.nan, np.float32)
    for k in range(PENTADS_PER_YEAR):
        sel = daily[p == k]
        if len(sel):
            with np.errstate(invalid="ignore"), _quiet():
                out[k] = np.nanmean(sel, axis=0)
    return out


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        return self._w.__exit__(*a)


def prepare(raw: Path, out: Path, level: int, years, train, n_harmonics: int = 3,
            detrend: bool = True, reuse_pentads: bool = False):
    src, dst = raw / f"L{level}", out / f"L{level}"
    dst.mkdir(parents=True, exist_ok=True)
    years = list(range(years[0], years[1] + 1))
    T = PENTADS_PER_YEAR * len(years)

    if reuse_pentads:
        pent = np.load(dst / "pentads.npy", mmap_mode="r")
        times = np.load(dst / "times.npy")
        if pent.shape[0] != T or times[0, 0] != years[0] or times[-1, 0] != years[-1]:
            raise ValueError("pentads.npy does not cover the requested years")
        V, N = pent.shape[1:]
    else:
        missing = [y for y in years if not (src / f"{y}.npy").exists()]
        if missing:
            raise FileNotFoundError(f"daily files missing for years {missing} in {src}")
        first = np.load(src / f"{years[0]}.npy", mmap_mode="r")
        V, N = first.shape[1:]
        pent = np.lib.format.open_memmap(dst / "pentads.npy", "w+", np.float32, (T, V, N))
        times = np.zeros((T, 2), np.int32)
        for i, y in enumerate(years):
            daily = np.load(src / f"{y}.npy", mmap_mode="r")
            pent[i * PENTADS_PER_YEAR:(i + 1) * PENTADS_PER_YEAR] = pentad_means(np.asarray(daily), y)
            times[i * PENTADS_PER_YEAR:(i + 1) * PENTADS_PER_YEAR, 0] = y
            times[i * PENTADS_PER_YEAR:(i + 1) * PENTADS_PER_YEAR, 1] = np.arange(PENTADS_PER_YEAR)
            print(f"pentads {y}", flush=True)
        pent.flush()
        np.save(dst / "times.npy", times)

    tr = (times[:, 0] >= train[0]) & (times[:, 0] <= train[1])
    if not tr.any():
        raise ValueError("no train year in the data")
    clim = np.empty((PENTADS_PER_YEAR, V, N), np.float32)
    for v in range(V):   # one variable at a time: [T_train, N] fits in memory at level 7
        x = np.asarray(pent[tr, v])                            # [T_train, N]
        slots = times[tr, 1]
        raw_cycle = np.stack([_nanmean0(x[slots == k]) for k in range(PENTADS_PER_YEAR)])
        clim[:, v] = harmonic_fit(raw_cycle, n_harmonics)
    np.save(dst / "climatology.npy", clim)

    anom = np.lib.format.open_memmap(dst / "anomalies.npy", "w+", np.float32, (T, V, N))
    std = np.zeros(V)
    tyear = decimal_year(times)
    t_ref = float(tyear[tr].mean())
    trend = np.full((2, V, N), np.nan, np.float32)          # offset, slope per year
    for v in range(V):
        a = np.asarray(pent[:, v]) - clim[times[:, 1], v]
        if detrend:
            off, slope = linear_trend(tyear[tr], a[tr], t_ref)
            trend[0, v], trend[1, v] = off, slope
            a = a - (off[None] + slope[None] * (tyear - t_ref)[:, None])
        anom[:, v] = a
        std[v] = float(np.sqrt(np.nanmean(a[tr] ** 2)))
    anom.flush()
    if detrend:
        np.save(dst / "trend.npy", trend)
    meta_src = raw / "meta.json"
    names = [d["name"] for d in json.loads(meta_src.read_text())["variables"]] if meta_src.exists() \
        else [f"v{i}" for i in range(V)]
    (dst / "stats.json").write_text(json.dumps({
        "variables": names, "anomaly_std": dict(zip(names, std.tolist())),
        "years": [years[0], years[-1]], "train": list(train), "level": level,
        "n_harmonics": n_harmonics, "detrend": bool(detrend),
        "trend_ref_year": t_ref if detrend else None}, indent=1))
    if (src / "static.npy").exists() and src.resolve() != dst.resolve():
        shutil.copy(src / "static.npy", dst / "static.npy")
    if meta_src.exists() and raw.resolve() != out.resolve():
        shutil.copy(meta_src, out / "meta.json")
    print(f"done: T={T} pentads, V={V}, N={N}", flush=True)


def _nanmean0(x):
    with _quiet():
        return np.nanmean(x, axis=0)


def decimal_year(times: np.ndarray) -> np.ndarray:
    """Centre of each pentad in years: year + (pentad + 0.5) / 73."""
    return times[:, 0] + (times[:, 1] + 0.5) / PENTADS_PER_YEAR


def linear_trend(t: np.ndarray, a: np.ndarray, t_ref: float):
    """Per-column least-squares line a ~ offset + slope (t - t_ref), NaN left out.

    t [T], a [T, N] -> offset [N], slope [N] (per year); NaN where a column has
    fewer than 3 valid values.
    """
    ok = np.isfinite(a)
    n = ok.sum(axis=0)
    tc = np.where(ok, (t - t_ref)[:, None], 0.0)
    az = np.where(ok, a, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tm = tc.sum(0) / n
        am = az.sum(0) / n
        dt = np.where(ok, tc - tm, 0.0)
        slope = (dt * (az - am)).sum(0) / (dt ** 2).sum(0)
        off = am - slope * tm
    bad = n < 3
    off[bad] = np.nan
    slope[bad] = np.nan
    return off.astype(np.float32), slope.astype(np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", type=Path, default=None, help="default: same as --raw")
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--years", type=int, nargs=2, required=True)
    p.add_argument("--train", type=int, nargs=2, default=[1979, 2010])
    p.add_argument("--harmonics", type=int, default=3)
    p.add_argument("--no-detrend", action="store_true",
                   help="keep the linear trend (default: remove a per-pixel trend fitted on the train years)")
    p.add_argument("--reuse-pentads", action="store_true",
                   help="reuse pentads.npy / times.npy of an earlier run (climatology and anomalies only)")
    a = p.parse_args(argv)
    prepare(a.raw, a.out or a.raw, a.level, a.years, a.train, a.harmonics,
            detrend=not a.no_detrend, reuse_pentads=a.reuse_pentads)


if __name__ == "__main__":
    sys.exit(main())
