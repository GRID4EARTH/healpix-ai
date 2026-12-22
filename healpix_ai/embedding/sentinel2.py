"""Example of a data source: Sentinel-2 L2A stores already on HEALPix (one level-7 cell each).

    python -m healpix_ai.embedding.sentinel2 configs/embed_s2.yaml --stores stores.txt --part 0 --parts 8

The stores hold the reflectances converted from UTM with ``healpix_resample.PSFResampler``:
``measurements/reflectance/<level>/<band>``, NESTED, and the scene classification
``conditions/mask/l2a_classification/19/scl``.  Clear images are drawn in every store and written
as shards, with two label maps for the evaluation: ``scl`` and ``worldcover`` (ESA WorldCover 2021).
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
from .tokens import _unit, children

CLOUD = (0, 1, 3, 8, 9, 10)         # no data, defective, cloud shadow, clouds, cirrus
WATER = 6
WORLDCOVER = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
              "ESA_WorldCover_10m_2021_v200_{ns}{la:02d}{ew}{lo:03d}_Map.tif")


def open_store(url: str, storage_options: dict | None = None):
    import fsspec
    import zarr
    fsspec.config.conf.setdefault("https", {"client_kwargs": {"trust_env": True}})
    try:                                                          # the codec of the GRID4EARTH stores
        from hcc.codecs.sentinel2_pyramid import HccSentinel2PyramidCodec
        zarr.registry.register_codec("hcc-sentinel2-pyramid", HccSentinel2PyramidCodec)
    except ImportError:
        pass
    if "://" not in url:
        return zarr.open_group(url, mode="r")
    st = zarr.storage.FsspecStore.from_url(url, storage_options={**(storage_options or {}), "asynchronous": True})
    return zarr.open_group(st, mode="r")


def read(arr, dtype=np.float32, tries: int = 4):
    n = (arr.shards or arr.chunks)[0]
    out = np.empty(arr.shape, dtype)

    def one(i):
        for k in range(tries):
            try:
                out[i:i + n] = arr[i:i + n]
                return
            except Exception:                                     # flaky network
                if k == tries - 1:
                    raise
                time.sleep(3 * 2 ** k)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, range(0, arr.shape[0], n)))
    return out


def majority(x, n_class: int, min_share: float = 0.6):
    """Most frequent class along the last axis, 255 under ``min_share``."""
    cnt = np.stack([(x == c).sum(-1) for c in range(n_class)], -1)
    return np.where(cnt.max(-1) >= min_share * x.shape[-1], cnt.argmax(-1), 255).astype(np.uint8)


def worldcover(image_ids, cfg: EmbedConfig, sub: int = 2):
    """WorldCover class (0-10) of each token, from its cells ``sub`` levels below."""
    import rasterio
    lv = cfg.token_level + sub
    _, lon, lat = _unit(children(image_ids, cfg.image_level, lv), lv)
    lon, lat = np.degrees(lon), np.degrees(lat)
    lon = (lon + 180) % 360 - 180
    v = np.zeros(lon.size, np.uint8)
    key = np.stack([np.floor(lat / 3) * 3, np.floor(lon / 3) * 3], 1).astype(int)
    for la, lo in np.unique(key, axis=0):
        m = np.flatnonzero((key == (la, lo)).all(1))
        url = WORLDCOVER.format(ns="N" if la >= 0 else "S", la=abs(la), ew="E" if lo >= 0 else "W", lo=abs(lo))
        try:
            src = rasterio.open(url)
        except rasterio.errors.RasterioIOError:                   # no file over the open sea
            continue
        with src:
            # one window per image: they are 1.6 km wide
            tr = src.transform
            r = np.clip(np.floor((lat[m] - tr.f) / tr.e).astype(int), 0, src.height - 1)
            c = np.clip(np.floor((lon[m] - tr.c) / tr.a).astype(int), 0, src.width - 1)
            im = m // 4 ** (lv - cfg.image_level)
            for i in np.unique(im):
                s = np.flatnonzero(im == i)
                r0, c0 = r[s].min(), c[s].min()
                a = src.read(1, window=((r0, r[s].max() + 1), (c0, c[s].max() + 1)))
                v[m[s]] = a[r[s] - r0, c[s] - c0]
    code = np.full(256, 254, np.uint8)
    code[[10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]] = np.arange(11)
    return majority(code[v].reshape(len(image_ids), -1, 4 ** sub), 11)


def pick_images(scl, scl_ids, valid_share, cfg: EmbedConfig, n: int, max_cloud: float, water_keep: float, rng):
    """Level ``image_level`` cells that are observed, clear, and not all open water."""
    q = 4 ** (19 - cfg.image_level)
    s = scl.reshape(-1, q)
    ids = scl_ids[::q] // q
    clear = np.isin(s, CLOUD).mean(1) <= max_cloud
    water = (s == WATER).mean(1) > 0.95
    ok = clear & (valid_share >= 0.999) & (~water | (rng.random(len(ids)) < water_keep))
    ids = ids[ok]
    return np.sort(rng.choice(ids, min(n, ids.size), replace=False)), int(ok.sum())


def convert(url, cfg, out, *, n_images=128, max_cloud=0.05, water_keep=0.1, storage_options=None, labels=True):
    name = re.sub(r"\.zarr/?$", "", url.rstrip("/").split("/")[-1])
    if (Path(out) / name / "meta.json").exists() or (Path(out) / f"{name}.empty").exists():
        return name, "done before"
    t0 = time.time()
    g = open_store(url, storage_options)
    date = g.attrs["stac_discovery"]["properties"]["datetime"]
    date = str(date).split("T")[0]
    cell7 = int(re.search(r"_C(\d+)$", name).group(1))
    rng = np.random.default_rng(cell7)                            # the same draw order for every date
    scl = np.nan_to_num(read(g["conditions/mask/l2a_classification/19/scl"])).astype(np.uint8)
    ids19 = children([cell7], 7, 19)[0]
    if scl.size != ids19.size:
        raise ValueError(f"{name}: incomplete level-7 cell")
    maps = {}
    for grp in cfg.groups:
        lv = grp["level"]
        r = g[f"measurements/reflectance/{lv}"]
        first = r["cell_ids"][:1]
        if int(first[0]) != cell7 * 4 ** (lv - 7):
            raise ValueError(f"{name}: cells of level {lv} are not those of cell {cell7}")
        maps[grp["name"]] = (np.stack([read(r[b]) for b in grp["channels"]]), children([cell7], 7, lv)[0])
    v = maps[cfg.groups[0]["name"]][0][0]
    share = np.isfinite(v).reshape(4 ** (cfg.image_level - 7), -1).mean(1)
    images, n_ok = pick_images(scl, ids19, share, cfg, n_images, max_cloud, water_keep, rng)
    Path(out).mkdir(parents=True, exist_ok=True)
    if images.size == 0:
        (Path(out) / f"{name}.empty").touch()
        return name, "no clear image"
    lab = {}
    if labels:
        q = 4 ** (19 - cfg.image_level)
        rows = images - cell7 * 4 ** (cfg.image_level - 7)
        s = scl.reshape(-1, q)[rows].reshape(len(images), cfg.tokens_per_image, -1)
        lab = {"scl": majority(s, 12), "worldcover": worldcover(images, cfg)}
    write_shard(Path(out) / name, maps, images, date, cfg, labels=lab)
    return name, f"{images.size} images of {n_ok} clear, {time.time() - t0:.0f} s"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--stores", required=True, help="text file, one store URL per line")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--images", type=int, default=128, help="images per store")
    p.add_argument("--limit", type=int, help="first stores only (test)")
    p.add_argument("--storage-options", help="JSON for fsspec")
    a = p.parse_args(argv)
    cfg = EmbedConfig.load(a.config)
    so = json.loads(Path(a.storage_options).read_text()) if a.storage_options else None
    urls = [s for s in Path(a.stores).read_text().split() if s][a.part::a.parts][:a.limit]
    bad = 0
    for u in urls:
        try:
            print(*convert(u, cfg, cfg.data_root, n_images=a.images, storage_options=so), flush=True)
        except Exception as e:                                    # one bad store must not stop the others
            bad += 1
            print("FAILED", u, repr(e)[:300], flush=True)
    if bad:
        raise SystemExit(f"{bad} of {len(urls)} stores failed: run again to retry them")


if __name__ == "__main__":
    main()
