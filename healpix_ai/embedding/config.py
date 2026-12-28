"""Configuration of an embedder: which data, which levels, which model (YAML)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


def patch_width(level: int, token_level: int, overlap: float = 1.0) -> int:
    """Pixels per side of a token: ``overlap`` times the width of its cell."""
    base = 2 ** (level - token_level)
    n = overlap * base
    if overlap < 1 or overlap > 4 or n != int(n) or (int(n) - base) % 2:
        raise ValueError(f"overlap {overlap} at level {level}: the patch would have {n:g} pixels per side; it needs "
                         f"the {base} of its cell plus an even number (overlap 1 to 4).")
    return int(n)


@dataclass
class EmbedConfig:
    """Every setting of the embedder, read from a YAML file by ``EmbedConfig.load``."""

    # --- data -----------------------------------------------------------------
    data_root: str = "data/tokens"         # shards written by healpix_ai.embedding.data.write_shard
    # one entry per native resolution: name, HEALPix level of the map, channel names
    groups: list = field(default_factory=lambda: [
        {"name": "r10", "level": 20, "channels": ["b02", "b03", "b04", "b08"]},
        {"name": "r20", "level": 19, "channels": ["b05", "b06", "b07", "b8a", "b11", "b12"]}])
    token_level: int = 16                  # one embedding per cell of this level
    image_level: int = 12                  # context: the tokens of one cell of this level
    overlap: float = 1.5                   # patch width / cell width; at 1, 4 to 12 % of the ground is not read
    holdout_level: int = 7                 # validation split: whole cells of this level ...
    holdout_every: int = 10                # ... one in this many
    # images without contrast (open sea) teach little: keep this share of them, drawn again every epoch
    flat_keep: float = 1.0
    flat_threshold: float = 0.1            # contrast (see TokenDataset.contrast) under which an image is flat
    # --- cell id and date given to the network ----------------------------------
    use_cell_id: bool = True
    use_date: bool = True
    meta_drop: float = 0.5                 # probability of hiding each of them, per view
    teacher_meta: bool = False             # False: targets come from the image alone
    # --- network ----------------------------------------------------------------
    dim: int = 384
    depth: int = 12
    heads: int = 6
    registers: int = 4
    drop_path: float = 0.1
    # --- self-supervision -------------------------------------------------------
    local_views: int = 4
    prototypes: int = 4096
    head_hidden: int = 1024
    head_bottleneck: int = 256
    mask_prob: float = 0.5                 # share of the global views that are masked
    mask_ratio: list = field(default_factory=lambda: [0.1, 0.5])
    patch_weight: float = 1.0
    koleo_weight: float = 0.1
    recon_weight: float = 0.0              # predict the mean and std of every channel, for hidden and visible tokens
    # two dates of the same place side by side in a batch: from one, predict the other, whose date is given
    cross_weight: float = 0.0
    cross_depth: int = 2                   # blocks of the predictor, used during the training only
    cross_tokens: int = 32                 # tokens predicted per global view
    student_temp: float = 0.1
    teacher_temp: list = field(default_factory=lambda: [0.04, 0.07])
    teacher_temp_epochs: float = 10
    ema: float = 0.994
    # augmentation of the values (no flip, no rotation: patches are north-up)
    aug_gain: float = 0.1                  # common to all channels
    aug_channel_gain: float = 0.03
    aug_offset: float = 0.05               # in standard deviations
    aug_noise: float = 0.05                # in standard deviations
    aug_group_drop: float = 0.1            # hide a whole group (never all of them)
    # --- optimisation -----------------------------------------------------------
    epochs: int = 100
    batch_size: int = 256
    lr: float = 5e-4
    min_lr: float = 1e-6
    warmup_epochs: float = 5
    weight_decay: list = field(default_factory=lambda: [0.04, 0.2])
    grad_clip: float = 3.0
    freeze_last_epochs: float = 1
    num_workers: int = 8
    amp: bool = True
    seed: int = 0
    out_dir: str = "runs/embed"

    def __post_init__(self):
        if not self.image_level < self.token_level:
            raise ValueError("image_level must be coarser (smaller) than token_level.")
        if self.token_level - self.image_level < 2:
            raise ValueError("an image needs at least 16 tokens: token_level - image_level >= 2.")
        if self.cross_weight and self.batch_size % 2:
            raise ValueError("cross_weight needs an even batch_size: a batch is made of pairs.")
        for g in self.groups:
            if g["level"] < self.token_level:
                raise ValueError(f"group {g['name']}: its level must be >= token_level.")
        for g in self.groups:
            patch_width(g["level"], self.token_level, self.overlap)
        if len({g["name"] for g in self.groups}) != len(self.groups):
            raise ValueError("group names must be unique.")

    @property
    def tokens_per_image(self) -> int:
        return 4 ** (self.token_level - self.image_level)

    def group_shapes(self) -> dict:
        """``{name: (channels, pixels per token side)}``."""
        return {g["name"]: (len(g["channels"]), patch_width(g["level"], self.token_level, self.overlap))
                for g in self.groups}

    @classmethod
    def load(cls, path, **override) -> "EmbedConfig":
        d = yaml.safe_load(Path(path).read_text()) or {}
        d.update(override)
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))
