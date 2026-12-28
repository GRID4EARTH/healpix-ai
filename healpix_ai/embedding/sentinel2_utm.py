"""Token shards straight from Sentinel-2 L2A products in UTM: only the drawn images are converted.

    python -m healpix_ai.embedding.sentinel2_utm configs/embed_s2.yaml --scenes scenes.jsonl --part 0 --parts 8

One line of ``scenes.jsonl`` is one level-7 cell at one date::

    {"cell": 11946, "date": "2026-08-11", "products": ["https://.../S2B_..._T29SQC_....zarr", ...]}

The products are EOPF Zarr stores of one pass over the cell; where two tiles overlap the pixels of both
are used.  The reflectances go to HEALPix with ``healpix_resample.PSFResampler``, image by image.
The images of a cell are drawn in the same order at every date, so that the dates share their places.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import EmbedConfig
from .data import write_shard
from .sentinel2 import CLOUD, WATER, majority, open_store, worldcover
from .tokens import _unit, children

NATIVE = {20: ("r10m", 10.0), 19: ("r20m", 20.0)}          # level: group of the product, pixel (m)
PSF = {"Npt": 9, "threshold": 0.1}
SOLVE = {"lam": 0.1, "max_iter": 100, "tol": 1e-8}


def _retry(f, tries: int = 5):
    for k in range(tries):
        try:
            return f()
        except Exception:                                         # flaky network
            if k == tries - 1:
                raise
            time.sleep(2 * 2 ** k)


def tile_epsg(url: str) -> int:
    """UTM zone of a product from the tile in its name; not all the stores give it in their metadata."""
    zone, band = re.search(r"_T(\d{2})([C-X])[A-Z]{2}_", url).groups()
    return (32600 if band >= "N" else 32700) + int(zone)


class Product:
    """Windows of one UTM product; the chunks read are kept in memory."""

    def __init__(self, url: str, storage_options=None):
        import pyproj
        self.g = _retry(lambda: open_store(url, storage_options))
        self.crs = pyproj.CRS.from_epsg(tile_epsg(url))
        self.to_utm = pyproj.Transformer.from_crs(4326, self.crs, always_xy=True)
        self.to_deg = pyproj.Transformer.from_crs(self.crs, 4326, always_xy=True)
        self.arr, self.xy, self.chunks = {}, {}, {}

    def axes(self, group):
        if group not in self.xy:
            g = self.g[group]
            self.xy[group] = tuple(_retry(lambda n=n: np.asarray(g[n][:], np.float64)) for n in ("x", "y"))
        return self.xy[group]

    def array(self, path):
        if path not in self.arr:
            self.arr[path] = self.g[path]
        return self.arr[path]

    def window(self, group, xmin, xmax, ymin, ymax):
        """Row and column slices of the pixels inside a box, or None."""
        x, y = self.axes(group)
        c = np.searchsorted(x, [xmin, xmax])
        r = np.searchsorted(-y, [-ymax, -ymin])
        return None if c[0] == c[1] or r[0] == r[1] else (slice(*r), slice(*c))

    def needed(self, path, win):
        n, m = self.array(path).chunks
        return {(path, i, j) for i in range(win[0].start // n, (win[0].stop - 1) // n + 1)
                for j in range(win[1].start // m, (win[1].stop - 1) // m + 1)}

    def fetch(self, key):
        path, i, j = key
        a = self.array(path)
        n, m = a.chunks
        self.chunks[key] = _retry(lambda: a[i * n:(i + 1) * n, j * m:(j + 1) * m])

    def read(self, path, win):
        n, m = self.array(path).chunks
        r, c = win
        out = np.empty((r.stop - r.start, c.stop - c.start), self.array(path).dtype)
        for _, i, j in self.needed(path, win):
            k = self.chunks[path, i, j]
            r0, r1 = max(r.start, i * n), min(r.stop, i * n + k.shape[0])
            c0, c1 = max(c.start, j * m), min(c.stop, j * m + k.shape[1])
            out[r0 - r.start:r1 - r.start, c0 - c.start:c1 - c.start] = k[r0 - i * n:r1 - i * n, c0 - j * m:c1 - j * m]
        return out

    def scale(self, path):
        a = self.array(path).attrs.asdict()
        a = {**a.get("_eopf_attrs", {}), **a}
        return float(a.get("scale_factor", 1e-4)), float(a.get("add_offset", -0.1))


def lonlat(ids, level):
    _, lon, lat = _unit(ids, level)
    lon = np.degrees(lon)
    return (lon + 180) % 360 - 180, np.degrees(lat)


def sample_scl(products, cell7: int, path="conditions/mask/l2a_classification/r20m"):
    """Scene classification of the level-19 cells of ``cell7``, nearest pixel; 0 where no product has data."""
    lon, lat = lonlat(children([cell7], 7, 19)[0], 19)
    out = np.zeros(lon.size, np.uint8)
    for p in products:
        todo = np.flatnonzero(out == 0)
        if todo.size == 0:
            break
        x, y = p.axes(path)
        e, n = p.to_utm.transform(lon[todo], lat[todo])
        c, r = np.rint((e - x[0]) / (x[1] - x[0])), np.rint((n - y[0]) / (y[1] - y[0]))
        ok = (c >= 0) & (c < x.size) & (r >= 0) & (r < y.size)
        a = _retry(lambda p=p: p.array(path + "/scl")[:])
        out[todo[ok]] = a[r[ok].astype(int), c[ok].astype(int)]
    return out


def draw_images(scl, cell7: int, cfg: EmbedConfig, n: int, max_cloud: float, water_keep: float):
    """The first ``n`` clear images in an order that depends on the cell only."""
    q = 4 ** (19 - cfg.image_level)
    s = scl.reshape(-1, q)
    rng = np.random.default_rng(cell7)
    order, sea = rng.permutation(len(s)), rng.random(len(s)) >= water_keep
    ok = (np.isin(s, CLOUD).mean(1) <= max_cloud) & (s != 0).all(1) & ~(((s == WATER).mean(1) > 0.95) & sea)
    first = cell7 * 4 ** (cfg.image_level - 7)
    return np.sort(order[ok[order]][:n]) + first, int(ok.sum())


def domain(image: int, cfg: EmbedConfig, level: int) -> np.ndarray:
    """Cells read by the tokens of an image: its own tokens and their neighbours."""
    import math

    from healpix_geo import nested
    t = children([image], cfg.image_level, cfg.token_level)[0].astype(np.uint64)
    r = np.unique(np.asarray(nested.kth_neighbourhood(t, cfg.token_level, math.ceil(cfg.overlap))).astype(np.int64))
    return children(r[r >= 0], cfg.token_level, level).ravel()


def windows(products, ids, level, margin: float):
    """Window of every product around a set of cells."""
    group, _ = NATIVE[level]
    lon, lat = lonlat(ids[:: max(ids.size // 4096, 1)], level)
    out = []
    for p in products:
        e, n = p.to_utm.transform(lon, lat)
        w = p.window(f"measurements/reflectance/{group}", e.min() - margin, e.max() + margin, n.min() - margin,
                     n.max() + margin)
        if w is not None:
            out.append((p, w))
    return out


def resample(products_windows, ids, level, channels) -> np.ndarray:
    """Reflectance ``[C, K]`` of the cells ``ids`` from the pixels of the windows."""
    import torch
    from healpix_resample import PSFResampler
    path = f"measurements/reflectance/{NATIVE[level][0]}"
    lon, lat, val = [], [], []
    for p, w in products_windows:
        x, y = p.axes(path)
        dn = np.stack([p.read(f"{path}/{b}", w) for b in channels])
        ok = (dn != 0).all(0)
        if not ok.any():
            continue
        e, n = np.meshgrid(x[w[1]], y[w[0]])
        a, b = p.to_deg.transform(e[ok], n[ok])
        s = np.array([p.scale(f"{path}/{c}") for c in channels])
        lon.append(a), lat.append(b), val.append(dn[:, ok] * s[:, :1] + s[:, 1:])
    out = np.full((len(channels), ids.size), np.nan, np.float32)
    if not lon:
        return out
    op = PSFResampler(np.concatenate(lon), np.concatenate(lat), level, verbose=False, dtype=torch.float64, **PSF)
    r = op.resample(np.concatenate(val, 1), **SOLVE)
    c = np.asarray(r.cell_ids).astype(np.int64)
    v = np.asarray(r.cell_data)
    order = np.argsort(c)
    pos = np.minimum(np.searchsorted(c[order], ids), c.size - 1)
    hit = c[order][pos] == ids
    out[:, hit] = v[:, order[pos[hit]]]
    return out


def reflectances(products, images, cfg: EmbedConfig, *, workers: int = 4, readers: int = 16) -> dict:
    """The maps of ``write_shard``, limited to the cells read by the tokens of ``images``."""
    jobs, need = [], set()
    for grp in cfg.groups:
        lv = grp["level"]
        path, px = NATIVE[lv]
        for im in images:
            ids = domain(int(im), cfg, lv)
            w = windows(products, ids, lv, 60.0 + 6 * px)
            jobs.append((grp["name"], ids, w, lv, grp["channels"]))
            need |= {(p, k) for p, a in w for b in grp["channels"]
                     for k in p.needed(f"measurements/reflectance/{path}/{b}", a)}
    with ThreadPoolExecutor(readers) as ex:
        list(ex.map(lambda t: t[0].fetch(t[1]), need))
    with ThreadPoolExecutor(workers) as ex:
        vals = list(ex.map(lambda j: resample(j[2], j[1], j[3], j[4]), jobs))
    maps = {}
    for grp in cfg.groups:
        k = [i for i, j in enumerate(jobs) if j[0] == grp["name"]]
        ids, first = np.unique(np.concatenate([jobs[i][1] for i in k]), return_index=True)
        maps[grp["name"]] = (np.concatenate([vals[i] for i in k], 1)[:, first], ids)
    return maps


def convert(scene: dict, cfg: EmbedConfig, out, *, n_images=48, max_cloud=0.05, water_keep=0.1, storage_options=None,
            labels=True, workers=4):
    cell7, date = int(scene["cell"]), str(scene["date"])
    name = f"S2_{date.replace('-', '')}_C{cell7}"
    if (Path(out) / name / "meta.json").exists() or (Path(out) / f"{name}.empty").exists():
        return name, "done before"
    t0 = time.time()
    products = [Product(u, storage_options) for u in scene["products"]]
    scl = sample_scl(products, cell7)
    images, n_ok = draw_images(scl, cell7, cfg, n_images, max_cloud, water_keep)
    Path(out).mkdir(parents=True, exist_ok=True)
    if images.size == 0:
        (Path(out) / f"{name}.empty").touch()
        return name, "no clear image"
    t1 = time.time()
    maps = reflectances(products, images, cfg, workers=workers)
    t2 = time.time()
    lab = {}
    if labels:
        rows = images - cell7 * 4 ** (cfg.image_level - 7)
        s = scl.reshape(-1, 4 ** (19 - cfg.image_level))[rows].reshape(len(images), cfg.tokens_per_image, -1)
        lab = {"scl": majority(s, 12), "worldcover": worldcover(images, cfg)}
    write_shard(Path(out) / name, maps, images, date, cfg, labels=lab)
    return name, (f"{images.size} images of {n_ok} clear, {time.time() - t0:.0f} s "
                  f"(classification {t1 - t0:.0f}, reading and conversion {t2 - t1:.0f}, tokens {time.time() - t2:.0f})")


def main(argv=None):
    import torch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--scenes", required=True, help="JSON lines: cell, date, products")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--images", type=int, default=48, help="images per cell and date")
    p.add_argument("--workers", type=int, default=4, help="images converted at the same time")
    p.add_argument("--limit", type=int, help="first scenes only (test)")
    p.add_argument("--no-labels", action="store_true")
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    cfg = EmbedConfig.load(a.config)
    scenes = [json.loads(s) for s in Path(a.scenes).read_text().splitlines() if s.strip()][a.part::a.parts][:a.limit]
    bad = 0
    for s in scenes:
        try:
            print(*convert(s, cfg, cfg.data_root, n_images=a.images, labels=not a.no_labels, workers=a.workers), flush=True)
        except Exception as e:                                    # one bad scene must not stop the others
            bad += 1
            print("FAILED", s["cell"], s["date"], repr(e)[:300], flush=True)
    if bad:
        raise SystemExit(f"{bad} of {len(scenes)} scenes failed: run again to retry them")


if __name__ == "__main__":
    main()
