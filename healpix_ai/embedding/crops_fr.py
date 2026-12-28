"""Crop labels for the evaluation, from the French parcel register (RPG, open data of IGN and ASP).

    python -m healpix_ai.embedding.crops_fr configs/embed_s2.yaml --data-root data/s2_crops

Adds ``labels_crop.npy`` to every shard of ``data_root``.  ``RPG.LATEST`` was the register of 2025 in
December 2026: the images must be of the same year.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import EmbedConfig
from .sentinel2 import majority
from .tokens import _unit, children

WFS = "https://data.geopf.fr/wfs/ows"
CROPS = ("wheat", "maize", "barley", "rapeseed", "sunflower", "grassland", "vineyard")
GROUP = {1: 0, 2: 1, 3: 2, 5: 3, 6: 4, 18: 5, 19: 5, 21: 6}       # group code of the register: class; others are left out


def parcels(lon0, lat0, lon1, lat1, layer="RPG.LATEST:parcelles_graphiques", page=1000, tries=5) -> list:
    """GeoJSON features of the parcels touching a box."""
    out = []
    while True:
        q = {"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "OUTPUTFORMAT": "application/json",
             "TYPENAMES": layer, "COUNT": page, "STARTINDEX": len(out), "SORTBY": "id" if "2024" in layer else "num_parcel",
             "BBOX": f"{lat0:.6f},{lon0:.6f},{lat1:.6f},{lon1:.6f},urn:ogc:def:crs:EPSG::4326"}
        for k in range(tries):
            try:
                with urllib.request.urlopen(WFS + "?" + urllib.parse.urlencode(q), timeout=60) as r:
                    d = json.load(r)
                break
            except Exception:                                     # flaky network, or too many requests
                if k == tries - 1:
                    raise
                time.sleep(2 * 2 ** k)
        out += d["features"]
        if len(d["features"]) < page:
            return out


def rasterize(features, lon, lat) -> np.ndarray:
    """Class of each point: 0-6, 254 in no parcel or in another crop."""
    import shapely
    from shapely.geometry import shape
    v = np.full(lon.size, 254, np.uint8)
    if features:
        geo = [shape(f["geometry"]) for f in features]
        code = np.array([GROUP.get(int(f["properties"]["code_group"] or 0), 254) for f in features], np.uint8)
        p, g = shapely.STRtree(geo).query(shapely.points(lon, lat), predicate="within")
        v[p] = code[g]
    return v


def label_images(image_ids, cfg: EmbedConfig, sub: int = 2, workers: int = 4) -> np.ndarray:
    lv = cfg.token_level + sub

    def one(i):
        _, lon, lat = _unit(children([i], cfg.image_level, lv), lv)
        lon, lat = (np.degrees(lon) + 180) % 360 - 180, np.degrees(lat)
        return rasterize(parcels(lon.min(), lat.min(), lon.max(), lat.max()), lon, lat)
    with ThreadPoolExecutor(workers) as ex:
        v = np.stack(list(ex.map(one, np.asarray(image_ids).tolist())))
    return majority(v.reshape(len(v), -1, 4 ** sub), len(CROPS))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--data-root", required=True)
    a = p.parse_args(argv)
    cfg, seen = EmbedConfig.load(a.config), {}
    for m in sorted(Path(a.data_root).glob("*/meta.json")):
        f = m.with_name("labels_crop.npy")
        if f.exists():
            continue
        ids = np.load(m.with_name("image_ids.npy"))
        new = [i for i in ids.tolist() if i not in seen]              # the dates of a cell share their places
        if new:
            seen.update(zip(new, label_images(new, cfg)))
        lab = np.stack([seen[i] for i in ids.tolist()])
        np.save(f, lab)
        n = np.bincount(lab[lab != 255], minlength=len(CROPS))
        print(m.parent.name, dict(zip(CROPS, n.tolist())), flush=True)


if __name__ == "__main__":
    main()
