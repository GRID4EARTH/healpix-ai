"""Token shards on disk, and the dataset that reads them.

A shard is a directory with one scene, or any set of images sharing a date::

    tokens_<group>.npy   [I, T, C, N, N] float16   (NaN: no data)
    image_ids.npy        [I] int64                 NESTED ids at image_level
    labels_<name>.npy    [I, T] uint8, optional    (255: no label), for evaluation only
    meta.json            date, levels, groups
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .config import EmbedConfig
from .tokens import children, date_features, extract_tokens, token_offsets


def write_shard(path, maps: dict, image_ids, date, cfg: EmbedConfig, *, labels: dict | None = None,
                scale: dict | None = None, mode: str = "gauge", device="cpu") -> Path:
    """Cut the images ``image_ids`` out of HEALPix maps and write them.

    ``maps``: ``{group: (values [C, K], cell_ids [K])}``, channels in the order of the
    config.  ``scale``: ``{group: factor}`` applied before the float16 storage, for units
    whose values leave its range (more than 6e4, or less than 1e-4).
    """
    path = Path(path)
    image_ids = np.asarray(image_ids, dtype=np.int64)
    tokens = children(image_ids, cfg.image_level, cfg.token_level).ravel()
    path.mkdir(parents=True, exist_ok=True)
    (path / "meta.json").unlink(missing_ok=True)          # written last: a shard without it is ignored
    for g in cfg.groups:
        values, ids = maps[g["name"]]
        if len(values) != len(g["channels"]):
            raise ValueError(f"group {g['name']}: {len(values)} channels, {len(g['channels'])} expected.")
        y = extract_tokens(values, ids, g["level"], tokens, cfg.token_level, mode=mode,
                           overlap=cfg.overlap, device=device)
        y = y.reshape(len(image_ids), -1, *y.shape[1:]) * (scale or {}).get(g["name"], 1.0)
        if np.nanmax(np.abs(y), initial=0.0) > 6e4:
            raise ValueError(f"group {g['name']}: values too large for float16, pass a scale.")
        np.save(path / f"tokens_{g['name']}.npy", y.astype(np.float16))
    for name, lab in (labels or {}).items():
        np.save(path / f"labels_{name}.npy", np.asarray(lab, np.uint8).reshape(len(image_ids), -1))
    np.save(path / "image_ids.npy", image_ids)
    (path / "meta.json").write_text(json.dumps({
        "date": str(np.datetime64(date, "D")), "token_level": cfg.token_level, "image_level": cfg.image_level,
        "groups": cfg.groups, "overlap": cfg.overlap, "mode": mode, "scale": scale or {}}))
    return path


class FlatSampler(Sampler):
    """All the images with contrast and a share ``keep`` of the flat ones, drawn again every epoch."""

    def __init__(self, flat, keep: float, seed: int = 0):
        self.flat = torch.as_tensor(np.asarray(flat, bool))
        self.n_flat, self.seed, self.epoch = int(round(float(keep) * int(self.flat.sum()))), seed, 0

    def __len__(self):
        return int((~self.flat).sum()) + self.n_flat

    def __iter__(self):
        g = torch.Generator().manual_seed(1_000_003 * self.seed + self.epoch)
        a, b = torch.nonzero(~self.flat)[:, 0], torch.nonzero(self.flat)[:, 0]
        i = torch.cat([a, b[torch.randperm(len(b), generator=g)[:self.n_flat]]])
        return iter(i[torch.randperm(len(i), generator=g)].tolist())


class PairSampler(Sampler):
    """Every image once per epoch, two dates of the same place side by side.

    The pairs are drawn again every epoch.  An image left without a partner (one date, or an odd
    number of dates) stands next to one of another place; their ids differ, which tells them apart.
    ``base``: a :class:`FlatSampler`, to pair only the images it draws.
    """

    def __init__(self, image_ids, seed: int = 0, base: FlatSampler | None = None):
        self.ids, self.seed, self.base, self.epoch = np.asarray(image_ids), seed, base, 0

    def __len__(self):
        return (len(self.ids) if self.base is None else len(self.base)) // 2 * 2

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        if self.base is None:
            i = rng.permutation(len(self.ids))
        else:
            self.base.epoch = self.epoch
            i = np.fromiter(self.base, np.int64)
        i = i[np.argsort(self.ids[i], kind="stable")]              # dates of a place together, in random order
        _, start, count = np.unique(self.ids[i], return_index=True, return_counts=True)
        rank = np.arange(len(i)) - np.repeat(start, count)
        alone = (rank == np.repeat(count, count) - 1) & (rank % 2 == 0)
        rest = rng.permutation(i[alone])
        pairs = np.concatenate([i[~alone].reshape(-1, 2), rest[:len(rest) // 2 * 2].reshape(-1, 2)])
        return iter(pairs[rng.permutation(len(pairs))].ravel().tolist())


class TokenDataset(Dataset):
    """Images of the shards of ``cfg.data_root``; ``split`` is "train", "val" or "all".

    The split is geographic: whole cells of ``holdout_level``, so an image and its other
    dates are always on the same side.
    """

    def __init__(self, cfg: EmbedConfig, split: str = "train", labels: tuple = ()):
        self.cfg, self.labels = cfg, tuple(labels)
        self.shards, self.index, self.dates, ids = [], [], [], []
        for p in sorted(Path(cfg.data_root).glob("**/meta.json")):
            m = json.loads(p.read_text())
            if (m["token_level"], m["image_level"]) != (cfg.token_level, cfg.image_level) or \
                    m["groups"] != cfg.groups or m.get("overlap", 1) != cfg.overlap:
                raise ValueError(f"{p.parent}: levels, groups or overlap differ from the configuration.")
            im = np.load(p.parent / "image_ids.npy")
            region = im // 4 ** (cfg.image_level - cfg.holdout_level) if cfg.image_level >= cfg.holdout_level else im
            val = region % cfg.holdout_every == 0
            keep = np.flatnonzero({"train": ~val, "val": val, "all": np.ones_like(val)}[split])
            if keep.size == 0:
                continue
            k = len(self.shards)
            self.shards.append(p.parent)
            self.dates.append(date_features(m["date"]))
            self.index.append(np.stack([np.full(keep.size, k), keep], 1))
            ids.append(im[keep])
        if not self.shards:
            raise FileNotFoundError(f"no shard for split {split!r} under {cfg.data_root}")
        self.index = np.concatenate(self.index)
        self.image_ids = np.concatenate(ids)
        self._open = {}

    def __len__(self):
        return len(self.index)

    def _arr(self, k, name):
        if (k, name) not in self._open:
            self._open[k, name] = np.load(self.shards[k] / f"{name}.npy", mmap_mode="r")
        return self._open[k, name]

    def __getitem__(self, i):
        k, j = self.index[i]
        c = self.cfg
        out = {g["name"]: torch.from_numpy(np.array(self._arr(k, "tokens_" + g["name"])[j])) for g in c.groups}
        out["image_id"] = int(self.image_ids[i])
        out["year"], out["doy"] = self.dates[k]
        out["xy"] = torch.from_numpy(token_offsets(self.image_ids[i:i + 1], c.image_level, c.token_level)[0])
        for name in self.labels:
            out["label_" + name] = torch.from_numpy(np.array(self._arr(k, "labels_" + name)[j])).long()
        return out

    def contrast(self, stats: dict, workers: int = 8) -> np.ndarray:
        """Variability inside each image: standard deviation, between tokens, of their central pixel, in units
        of the ``stats`` of each channel, averaged over the channels.  Close to 0 on open sea."""
        from concurrent.futures import ThreadPoolExecutor

        def one(k):
            rows, acc, n = self.index[self.index[:, 0] == k, 1], 0.0, 0
            for g in self.cfg.groups:
                a = np.load(self.shards[k] / f"tokens_{g['name']}.npy", mmap_mode="r")
                m = a.shape[-1] // 2
                x = np.array(a[:, ::max(a.shape[1] // 64, 1), :, m, m], np.float64)[rows]      # [I, t, C]
                ok = np.isfinite(x)
                cnt, x = np.maximum(ok.sum(1), 1), np.where(ok, x, 0.0)
                mean = x.sum(1) / cnt
                var = (np.where(ok, x - mean[:, None], 0.0) ** 2).sum(1) / cnt
                acc, n = acc + (np.sqrt(var) / np.maximum(stats[g["name"]]["std"], 1e-6)).sum(1), n + x.shape[-1]
            return acc / n
        with ThreadPoolExecutor(workers) as ex:
            return np.concatenate(list(ex.map(one, range(len(self.shards)))))

    def statistics(self, n: int = 512, seed: int = 0) -> dict:
        """Mean and standard deviation of every channel, from ``n`` images."""
        pick = np.sort(np.random.default_rng(seed).choice(len(self), min(n, len(self)), replace=False))
        acc = {}
        for i in pick:
            k, j = self.index[i]
            for g in self.cfg.groups:
                x = np.array(self._arr(k, "tokens_" + g["name"])[j], np.float64)
                x = np.moveaxis(x, 1, 0).reshape(x.shape[1], -1)
                ok = np.isfinite(x)
                s = np.stack([ok.sum(1), np.where(ok, x, 0).sum(1), np.where(ok, x, 0).__pow__(2).sum(1)])
                acc[g["name"]] = acc.get(g["name"], 0) + s
        out = {}
        for name, (cnt, s1, s2) in acc.items():
            m = s1 / np.maximum(cnt, 1)
            out[name] = {"mean": m.tolist(),
                         "std": np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - m ** 2, 1e-12)).tolist()}
        return out
