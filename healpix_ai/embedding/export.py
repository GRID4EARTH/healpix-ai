"""Embeddings as HEALPix maps: one vector per cell of the token level.

    python -m healpix_ai.embedding.export runs/embed/embedder.pt data/tokens/scene out/scene
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import TokenDataset
from .model import HealpixEmbedder
from .tokens import children


@torch.no_grad()
def embed_shards(net: HealpixEmbedder, root, *, use_meta: bool = True, batch_size: int = 128, num_workers: int = 0):
    """Yields one dict per shard, sorted by cell id:

    ``token_ids [K]``, ``tokens [K, dim]`` (cells of ``token_level``), ``image_ids [I]``,
    ``images [I, dim]`` (cells of ``image_level``), ``date``.
    """
    import copy
    dev = net.mask_token.device
    cfg = copy.copy(net.cfg)
    cfg.data_root = str(root)
    ds = TokenDataset(cfg, "all")
    for k, shard in enumerate(ds.shards):
        rows = np.flatnonzero(ds.index[:, 0] == k)
        rows = rows[np.argsort(ds.image_ids[rows])]
        img, tok = [], []
        for b in DataLoader(torch.utils.data.Subset(ds, rows), batch_size, num_workers=num_workers):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                i, t = net.embed(b, use_meta)
            img.append(i.float().cpu())
            tok.append(t.float().cpu().flatten(0, 1))
        ids = ds.image_ids[rows]
        yield {"name": shard.name, "date": json.loads((shard / "meta.json").read_text())["date"],
               "image_ids": ids, "images": torch.cat(img).numpy(),
               "token_ids": children(ids, cfg.image_level, cfg.token_level).ravel(),
               "tokens": torch.cat(tok).numpy()}


def to_int8(x) -> np.ndarray:
    """Unit vectors in int8 (norm 127 x scale 1/max): cosine similarities are kept to about 1 %."""
    x = x / np.maximum(np.abs(x).max(-1, keepdims=True), 1e-12)
    return np.round(x * 127).astype(np.int8)


def write_zarr(path, e: dict, cfg, int8: bool = False):
    """Write the embeddings of one shard ``e`` (from :func:`embed_shards`) as a Zarr store."""
    import zarr
    g = zarr.open_group(str(path), mode="w")
    g.attrs.update({"date": e["date"], "embedding": "int8, direction only" if int8 else "float16"})
    for level, ids, x in ((cfg.token_level, e["token_ids"], e["tokens"]), (cfg.image_level, e["image_ids"], e["images"])):
        s = g.create_group(str(level))
        s.attrs["dggs"] = {"name": "healpix", "refinement_level": level, "indexing_scheme": "nested",
                           "ellipsoid": {"name": "WGS84"}, "spatial_dimension": "cells", "coordinate": "cell_ids"}
        for name, a, dims in (("cell_ids", ids.astype(np.uint64), ["cells"]),
                              ("embedding", to_int8(x) if int8 else x.astype(np.float16), ["cells", "feature"])):
            z = s.create_array(name, shape=a.shape, dtype=a.dtype, chunks=(min(65536, len(a)), *a.shape[1:]),
                               dimension_names=dims)
            z[:] = a


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("embedder")
    p.add_argument("shards", help="one shard, or a directory of shards")
    p.add_argument("out")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--no-meta", action="store_true", help="do not give the cell id and the date")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    net = HealpixEmbedder.load(a.embedder, "cuda" if torch.cuda.is_available() else "cpu")
    for e in embed_shards(net, a.shards, use_meta=not a.no_meta, num_workers=a.workers):
        write_zarr(Path(a.out) / f"{e['name']}.zarr", e, net.cfg, a.int8)
        print(e["name"], len(e["token_ids"]), "embeddings", flush=True)


if __name__ == "__main__":
    main()
