"""Run configuration (YAML), with defaults for every field."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    data_root: str = "data/era5hp"
    level: int = 5
    state_vars: list = field(default_factory=lambda: ["sst"])
    forcing_vars: list = field(default_factory=lambda: [
        "t2m", "u10", "v10", "msl", "sshf", "slhf", "ssr", "str", "siconc"])
    train_years: list = field(default_factory=lambda: [1979, 2010])
    val_years: list = field(default_factory=lambda: [2011, 2017])
    test_years: list = field(default_factory=lambda: [2018, 2025])
    n_hist: int = 2
    # "climatology": forcing anomalies after the start pentad are zero (a true forecast);
    # "prescribed": ERA5 forcing at every step (known atmosphere; t2m and fluxes reveal the SST)
    forcing_mode: str = "climatology"
    # model
    widths: list = field(default_factory=lambda: [32, 64, 96, 128])
    n_prop_blocks: int = 4
    # "healpix-ai": LatentForecaster (gauge conv, learned resampling, window attention);
    # "gauge" | "gcn" | "gat" | "flat": OperatorForecaster, same model with that spatial operator
    operator: str = "healpix-ai"
    prop_attention: bool = True            # alternate ResBlock / HealPixWindowAttention in the propagator
    attn_heads: int = 4
    attn_window_level: int = 3             # windows of 4**3 latent cells: one HEALPix base cell + halo
    small_scale_skip: bool = True          # pred_k = D(z_k) + r^k (x_t - D(E(x_t))), r learned per pixel
    dropout: float = 0.0                   # in the propagator blocks
    latent_weight: float = 0.1             # ||z_{t+k} - E(x_{t+k})||^2 / ||E(x_{t+k})||^2
    recon_weight: float = 0.1              # ||D(E(x_{t+k})) - x_{t+k}||^2 (ocean cells)
    # deterministic training: rollout curriculum [[epoch, K], ...]
    epochs: int = 30
    rollout_schedule: list = field(default_factory=lambda: [[0, 1], [5, 2], [10, 4], [20, 6]])
    val_rollout: int = 0                   # validation horizon (pentads); 0 = longest rollout of the schedule
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    num_workers: int = 4
    amp: bool = True                       # bf16 autocast on CUDA
    grad_checkpoint: bool = False          # recompute rollout steps in backward (memory of long rollouts)
    # diffusion
    diff_widths: list = field(default_factory=lambda: [32, 64, 96, 128])
    diff_epochs: int = 30
    diff_lr: float = 2e-4
    sigma_data: float = 0.5
    sample_steps: int = 18
    # evaluation
    n_leads: int = 73                      # one year of pentads
    eval_stride: int = 3
    lim_eofs: int = 30
    members: int = 0                       # > 0: diffusion ensemble in evaluation
    out_dir: str = "runs/debug"
    seed: int = 0

    @classmethod
    def load(cls, path) -> "Config":
        d = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))

    def rollout_at(self, epoch: int) -> int:
        k = 1
        for e, r in self.rollout_schedule:
            if epoch >= e:
                k = r
        return int(k)
