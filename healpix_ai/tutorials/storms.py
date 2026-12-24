"""Tropical storms: the wind of ERA5 as divergence and curl, the observed tracks, and how to follow a storm.

The 10 m wind comes from the 0.7 degree copy of ERA5 of WeatherBench 2.  Its divergence and curl are
computed with spin-1 spherical harmonics.  The observed storms
are those of IBTrACS (NOAA), so the labels are not made from the wind maps.

    python -m healpix_ai.tutorials.storms          # download and prepare everything
"""

from __future__ import annotations

import csv
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import grid
from . import era5

LEVEL = 6                                                       # cells of 100 km
WIND = era5.STORE + "1959-2022-6h-512x256_equiangular_conservative.zarr"
IBTRACS = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
           "v04r01/access/csv/ibtracs.since1980.list.v04r01.csv")
# split: first year, last year, hours between two maps
SPLITS = {"train": (1998, 2009, 12), "valid": (2012, 2013, 6), "test": (2017, 2020, 6)}
KM = 6371.0


# ---- the wind ----------------------------------------------------------------------
class DivergenceCurl:
    """Divergence and curl (s-1) of maps ``[n, N]`` of the eastward and northward wind (m/s), NESTED.

    The spin-1 harmonic transform of the vector field, product by sqrt(l (l + 1)) / Earth radius, then
    back to maps: the same operation as ``HEALPixSHT.uv_to_curl_div`` of healpix-analyse (the tests
    compare them), written with matrix products on all the rings at once to treat thousands of maps.
    With Y the scalar harmonics, the coefficients are

        div_lm  = -sum( dY*/dtheta V_theta + dY*/dphi V_phi / sin(theta) )
        curl_lm = -sum( dY*/dtheta V_phi - dY*/dphi V_theta / sin(theta) )

    where V_theta = -v points south and V_phi = u points east.
    """

    def __init__(self, level: int, lmax: int | None = None, device="cpu"):
        import torch
        from healpix_geo import nested
        n = 12 * 4 ** level
        lmax = lmax or 2 * 2 ** level
        lon, lat = (np.asarray(a) for a in nested.healpix_to_lonlat(grid.cell_ids(level), level, ellipsoid="sphere"))
        z, ring = np.unique(np.round(np.sin(np.radians(lat)), 9), return_inverse=True)            # one z per ring
        order = np.lexsort((lon, ring))
        size = np.bincount(ring)
        start = np.concatenate([[0], np.cumsum(size)[:-1]])
        self.place = ring[order], np.arange(n) - start[ring[order]]                                # cell -> (ring, rank)
        self.order = torch.as_tensor(order, device=device)
        self.place = tuple(torch.as_tensor(p, device=device) for p in self.place)
        phase = np.zeros((len(z), size.max(), lmax + 1), np.complex64)
        phase[self.place[0].cpu(), self.place[1].cpu()] = np.exp(-1j * np.radians(lon[order])[:, None] * np.arange(lmax + 1))
        s = np.sqrt(1 - z ** 2)
        # normalised Legendre functions y[m, l, ring], their derivative, and m y / sin(theta)
        y = np.zeros((lmax + 1, lmax + 1, len(z)))
        y[0, 0] = np.sqrt(1 / (4 * np.pi))
        for m in range(1, lmax + 1):
            y[m, m] = -np.sqrt((2 * m + 1) / (2 * m)) * s * y[m - 1, m - 1]
        d = np.zeros_like(y)
        for m in range(lmax + 1):
            c = [np.sqrt(max(q * q - m * m, 0) / (4 * q * q - 1)) for q in range(lmax + 1)]
            for q in range(m, lmax + 1):
                if q > m:
                    y[m, q] = (z * y[m, q - 1] - (c[q - 1] * y[m, q - 2] if q - 1 > m else 0)) / c[q]
                below = y[m, q - 1] * c[q] * (2 * q + 1) if q > m else 0
                d[m, q] = (q * z * y[m, q] - below) / s
        w = 4 * np.pi / n / (KM * 1e3)

        def table(a):
            return torch.as_tensor(a.astype(np.float32), device=device).to(torch.complex64)
        self.dtheta, self.dphi = table(-w * d), table(-w * y * np.arange(lmax + 1)[:, None, None] / s)
        self.back = table(y.transpose(0, 2, 1) * np.where(np.arange(lmax + 1) > 0, 2, 1)[:, None, None])
        self.phase, self.shape = torch.as_tensor(phase, device=device), phase.shape[:2]

    def __call__(self, u, v):
        import torch
        u, v = (torch.as_tensor(np.asarray(a, np.float32), device=self.order.device) for a in (u, v))
        n = len(u)

        def rings(x):                                                                             # [ring, n, m]
            pad = x.new_zeros(self.shape[0], self.shape[1], n)
            pad[self.place] = x[:, self.order].T
            return torch.bmm(pad.transpose(1, 2).to(torch.complex64), self.phase)
        east, south = (rings(x).permute(2, 0, 1) for x in (u, -v))                                # [m, ring, n]
        out = []
        for lm in (self.dtheta @ south - 1j * (self.dphi @ east), self.dtheta @ east + 1j * (self.dphi @ south)):
            g = (self.back @ lm).permute(1, 2, 0)                                                 # [ring, n, m]
            pad = torch.bmm(g, self.phase.conj().transpose(1, 2)).real                            # [ring, n, rank]
            x = torch.empty_like(u)
            x[:, self.order] = pad[self.place[0], :, self.place[1]].T
            out.append(x.cpu().numpy())
        return tuple(out)


def load_wind(split: str, workers: int = 16):
    """``(hours, x)``: hours since 1970 ``[T]`` and ``[T, 2, 49152]``, divergence and cyclonic curl in 1e-5 s-1.

    The curl is multiplied by the sign of the latitude: cyclones are positive in both hemispheres.
    """
    path = era5.cache_dir() / f"storm_wind_{split}.npy"
    first, last, step = SPLITS[split]
    hours = np.arange(np.datetime64(f"{first}-01-01T00"), np.datetime64(f"{last + 1}-01-01T00"), step).astype(np.int64)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        out = np.lib.format.open_memmap(tmp, "w+", np.float16, (len(hours), 2, 12 * 4 ** LEVEL))
        _, read, meta = era5._open(WIND, 2 * workers)
        ijw = era5.bilinear(read("longitude", "0"), read("latitude", "0"), LEVEL)
        n = meta["10m_u_component_of_wind/.zarray"]["chunks"][0]
        index = (hours - np.datetime64("1959-01-01T00", "h").astype(np.int64)) // 6              # the store is 6-hourly
        sign, transform = np.sign(grid.lonlat(LEVEL)[1]), DivergenceCurl(LEVEL)

        def wind(c):
            k = index[index // n == c] % n
            return [era5.regrid(read(f"10m_{a}_component_of_wind", f"{c}.0.0")[k], ijw) for a in "uv"]
        chunks, t0 = np.unique(index // n), time.time()
        with ThreadPoolExecutor(workers) as pool:
            for b in range(0, len(chunks), 4 * workers):                                         # never all in memory
                c = chunks[b: b + 4 * workers]
                u, v = (np.concatenate(a) for a in zip(*pool.map(wind, c)))
                div, curl = (np.concatenate(a) for a in zip(*(transform(u[i:i + 64], v[i:i + 64]) for i in range(0, len(u), 64))))
                out[np.isin(index // n, c)] = np.stack([div, curl * sign], 1) * 1e5
                print(f"wind {split}: {min(b + len(c), len(chunks))}/{len(chunks)}  {time.time() - t0:.0f} s", flush=True)
        out.flush()
        del out
        tmp.replace(path)
    return hours, np.load(path, mmap_mode="r")


def fake(split: str):
    """A few turning storms on random maps, to test the code without a download: ``(hours, x, tracks)``."""
    rng = np.random.default_rng({"train": 0, "valid": 1, "test": 2}[split])
    n, (lon, lat) = {"train": 12, "valid": 10, "test": 10}[split], grid.lonlat(LEVEL)
    hours = np.datetime64("2017-09-07T00", "h").astype(np.int64) + 6 * np.arange(n)
    x = rng.normal(0, 1, (n, 2, len(lon))).astype(np.float32)
    rows = []
    for s in range(4):
        lo, la, sign = rng.uniform(0, 360), rng.uniform(10, 25), (-1) ** s
        for t in range(n):
            lo, la = (lo + 1.5) % 360, la + 0.3
            x[t, 1] += 30 * np.exp(-(distance([lo], [sign * la], lon, lat)[0] / 200) ** 2)
            rows.append((hours[t], s, lo, sign * la, 40 + 25 * s, True, f"STORM {s}"))
    names = ("hour", "storm", "lon", "lat", "wind", "tropical", "name")
    return hours, x.astype(np.float16), dict(zip(names, (np.array(a) for a in zip(*rows))))


# ---- the observed storms -----------------------------------------------------------
def load_tracks():
    """The points of IBTrACS at 0, 6, 12 and 18 h: a dict of arrays.

    ``storm`` is a number per storm, ``wind`` its strongest wind in knots, ``tropical`` is False for the
    points that are not (yet, or any more) a tropical storm: too weak, or turned into a mid-latitude low.
    """
    path = era5.cache_dir() / "storm_tracks.npz"
    if not path.exists():
        import requests
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(IBTRACS, timeout=600)
        r.raise_for_status()
        rows = csv.reader(r.text.splitlines())
        head = {n: i for i, n in enumerate(next(rows))}
        next(rows)                                                                               # the units
        keep, number = [], {}
        for q in rows:
            t = q[head["ISO_TIME"]]
            if int(t[:4]) < 1997 or t[11:13] not in ("00", "06", "12", "18") or t[14:16] != "00" or q[head["TRACK_TYPE"]] != "main":
                continue
            wind = float(q[head["USA_WIND"]].strip() or 0)
            keep.append((np.datetime64(t[:13].replace(" ", "T"), "h").astype(np.int64), number.setdefault(q[head["SID"]], len(number)),
                         float(q[head["LON"]]) % 360, float(q[head["LAT"]]), wind,
                         wind >= 34 and q[head["NATURE"]] not in ("ET", "DS"), q[head["NAME"]]))
        hour, storm, lon, lat, wind, tropical, name = (np.array(a) for a in zip(*keep))
        np.savez_compressed(path, hour=hour, storm=storm, lon=lon, lat=lat, wind=wind, tropical=tropical, name=name)
    z = np.load(path)
    return {k: z[k] for k in z.files}


def at(tracks, hours):
    """The points of the tracks at each of the ``hours``: a list of index arrays."""
    order = np.argsort(tracks["hour"], kind="stable")
    h = tracks["hour"][order]
    return [order[a:b] for a, b in zip(np.searchsorted(h, hours), np.searchsorted(h, hours, "right"))]


# ---- geometry ----------------------------------------------------------------------
def distance(lon1, lat1, lon2, lat2):
    """Great-circle distances in km, every point of the first set with every point of the second."""
    a, b, c, d = np.radians(lon1)[:, None], np.radians(lat1)[:, None], np.radians(lon2)[None], np.radians(lat2)[None]
    s = np.sin((d - b) / 2) ** 2 + np.cos(b) * np.cos(d) * np.sin((c - a) / 2) ** 2
    return 2 * KM * np.arcsin(np.sqrt(np.clip(s, 0, 1)))


def thin(lon, lat, score, radius: float = 500.0):
    """Keep the best of the detections that are closer than ``radius`` km to each other."""
    order, d, keep = np.argsort(-score), distance(lon, lat, lon, lat), []
    for i in order:
        if all(d[i, j] > radius for j in keep):
            keep.append(i)
    return np.array(keep, dtype=int)


# ---- from detections to tracks -----------------------------------------------------
def link(detections, reach: float = 450.0, gap: int = 1, shortest: int = 4):
    """Join the detections of successive maps into tracks.

    ``detections`` holds one ``(lon, lat, score)`` per map, 6 hours apart.  Each track foresees its next
    place by going on at the same speed; the nearest pairs of forecasts and detections, up to ``reach``
    km, are joined first.  A track survives ``gap`` maps without a detection.  Tracks of less than
    ``shortest`` points are dropped.  Returns one array of track numbers per map, -1 for dropped points.
    """
    live, number, out = [], 0, []
    for t, (lon, lat, _) in enumerate(detections):
        ids = np.full(len(lon), -1)
        if live and len(lon):
            n = np.array([t - q["t"] for q in live])
            plon = np.array([q["lon"] for q in live]) + n * np.array([q["dlon"] for q in live])
            plat = np.clip(np.array([q["lat"] for q in live]) + n * np.array([q["dlat"] for q in live]), -90, 90)
            d = distance(plon, plat, lon, lat)
            while d.size and d.min() < reach:
                i, j = np.unravel_index(d.argmin(), d.shape)
                q = live[i]
                q.update(dlon=((lon[j] - q["lon"] + 180) % 360 - 180) / n[i], dlat=(lat[j] - q["lat"]) / n[i], lon=lon[j], lat=lat[j], t=t)
                ids[j] = q["id"]
                d[i], d[:, j] = np.inf, np.inf
        for j in np.nonzero(ids < 0)[0]:
            live.append({"id": number, "lon": lon[j], "lat": lat[j], "dlon": 0.0, "dlat": 0.0, "t": t})
            ids[j], number = number, number + 1
        live = [q for q in live if t - q["t"] <= gap]
        out.append(ids)
    return longer(out, shortest)


def longer(ids, shortest: int):
    """Drop the tracks of less than ``shortest`` points: their numbers become -1."""
    count = np.bincount(np.concatenate([*ids, [0]]) + 1)
    return [np.where(count[i + 1] >= shortest, i, -1) for i in ids]


# ---- scores ------------------------------------------------------------------------
CLASSES = {"tropical storm (34-63 kt)": (34, 64), "hurricane 1-2 (64-95 kt)": (64, 96), "major hurricane (96 kt +)": (96, 999)}


def score(detections, tracks, hours, ids=None, radius: float = 300.0) -> dict:
    """Compare detections, and the tracks ``ids`` made from them, with the observed storms.

    A detection within ``radius`` km of a storm finds it.  One near an observed point that is not a
    tropical storm (too weak, or transformed) counts neither for nor against.
    """
    found, wind, storm, who, km, alarms = [], [], [], [], [], 0
    for t, (points, (lon, lat, _)) in enumerate(zip(at(tracks, hours), detections)):
        use = np.ones(len(lon), bool) if ids is None else ids[t] >= 0
        lon, lat = lon[use], lat[use]
        good, other = points[tracks["tropical"][points]], points[~tracks["tropical"][points]]
        d = distance(tracks["lon"][good], tracks["lat"][good], lon, lat)
        hit, used = np.full(len(good), -1), np.zeros(len(lon), bool)
        while d.size and d.min() < radius:
            i, j = np.unravel_index(d.argmin(), d.shape)
            hit[i], used[j] = j, True
            km.append(d[i, j])
            d[i], d[:, j] = np.inf, np.inf
        near = distance(tracks["lon"][other], tracks["lat"][other], lon, lat)
        alarms += int((~used & ~((near < radius).any(0) if len(other) else np.zeros(len(lon), bool))).sum())
        found.extend(hit >= 0)
        wind.extend(tracks["wind"][good])
        storm.extend(tracks["storm"][good])
        who.extend([-1 if j < 0 or ids is None else ids[t][use][j] for j in hit])
    found, wind, storm, who = (np.array(a) for a in (found, wind, storm, who))
    hits = int(found.sum())
    out = {"storm_points": len(found), "detected": hits / max(len(found), 1), "false_alarms": alarms / max(alarms + hits, 1),
           "f1": 2 * hits / max(len(found) + hits + alarms, 1), "position_error_km": float(np.median(km)) if km else None,
           "detected_by_class": {n: float(found[(wind >= a) & (wind < b)].mean()) if ((wind >= a) & (wind < b)).any() else None
                                 for n, (a, b) in CLASSES.items()}}
    if ids is not None:
        followed, switches, whole = [], 0, set(storm.tolist())
        for s in whole:
            w = who[storm == s]
            w = w[w >= 0]
            followed.append(np.bincount(w).max() / (storm == s).sum() if len(w) else 0.0)
            switches += int((w[1:] != w[:-1]).sum())
        out |= {"storms": len(whole), "followed": float(np.mean(followed)), "followed_80": float(np.mean(np.array(followed) >= 0.8)),
                "switches_per_storm": switches / max(len(whole), 1), "tracks": len({i for q in ids for i in q if i >= 0})}
    return out


if __name__ == "__main__":
    k = load_tracks()
    print(len(k["hour"]), "points,", int(k["tropical"].sum()), "of tropical storms")
    for name in SPLITS:
        h, w = load_wind(name)
        print(name, w.shape, "std", np.asarray(w[::100], np.float32).std((0, 2)))
