"""Training: stage 1 the deterministic forecaster, stage 2 the residual diffusion.

    python -m healpix_ai.train configs/debug_L5.yaml --stage forecaster
    python -m healpix_ai.train configs/debug_L5.yaml --stage diffusion

Stage 1 minimises the masked MSE (ocean cells) of a K-pentad latent rollout,
K growing with the epochs (``rollout_schedule``).  Stage 2 freezes the
forecaster and trains the diffusion on the one-step residuals.  Checkpoints
(``forecaster.pt``, ``diffusion.pt``, plus ``*_last.pt`` to resume) and a log
``train_<stage>.jsonl`` go to ``out_dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data.dataset import PentadData, RolloutDataset
from .models.diffusion import ResidualDiffusion
from .models.forecaster import LatentForecaster, latent_consistency, masked_mse


def device_of():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_forecaster(cfg: Config, dev) -> LatentForecaster:
    if cfg.operator != "healpix-ai":
        from .models.operator_forecaster import OperatorForecaster
        return OperatorForecaster(cfg.level, len(cfg.state_vars), len(cfg.forcing_vars), cfg.n_hist,
                                  widths=tuple(cfg.widths), n_prop_blocks=cfg.n_prop_blocks,
                                  operator=cfg.operator, small_scale_skip=cfg.small_scale_skip,
                                  dropout=cfg.dropout, device=dev).to(dev)
    return LatentForecaster(cfg.level, len(cfg.state_vars), len(cfg.forcing_vars), cfg.n_hist,
                            widths=tuple(cfg.widths), n_prop_blocks=cfg.n_prop_blocks,
                            prop_attention=cfg.prop_attention, attn_heads=cfg.attn_heads,
                            attn_window_level=cfg.attn_window_level,
                            small_scale_skip=cfg.small_scale_skip, dropout=cfg.dropout,
                            device=dev).to(dev)


def forecaster_losses(model, b, static, cfg, K):
    """State MSE of a K-step latent rollout, latent consistency, autoencoder reconstruction."""
    h = cfg.n_hist
    target = b["state"][:, h:h + K]
    pred, zs = model(b["state"], b["forcing"], b["season"], static, rollout=K, return_latents=True)
    losses = {"state": masked_mse(pred.float(), target)}
    if cfg.latent_weight or cfg.recon_weight:
        z_true = model.target_latents(b["state"], b["forcing"], b["season"], static, K)
        if cfg.latent_weight:
            losses["latent"] = latent_consistency(zs.float(), z_true.float())
        if cfg.recon_weight:
            B = z_true.shape[0]
            rec = model.decode(z_true.flatten(0, 1)).unflatten(0, (B, K))
            losses["recon"] = masked_mse(rec.float(), target)
    total = losses["state"] + cfg.latent_weight * losses.get("latent", 0.0) \
        + cfg.recon_weight * losses.get("recon", 0.0)
    return total, losses


def build_diffusion(cfg: Config, dev) -> ResidualDiffusion:
    return ResidualDiffusion(cfg.level, len(cfg.state_vars), len(cfg.forcing_vars),
                             widths=tuple(cfg.diff_widths), sigma_data=cfg.sigma_data,
                             device=dev).to(dev)


def static_tensor(data: PentadData, B: int, dev) -> torch.Tensor:
    land = data.static[0] if data.static is not None else np.zeros(data.anom.shape[-1], np.float32)
    return torch.as_tensor(land, device=dev)[None, None].expand(B, 1, -1)


def to_dev(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def autocast(cfg, dev):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp and dev.type == "cuda")


def cosine(opt, step, total, base, warmup=200):
    lr = base * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0)))
    for g in opt.param_groups:
        g["lr"] = lr


def save(path, **obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_forecaster(cfg: Config, data: PentadData, out: Path, dev, resume=True):
    model = build_forecaster(cfg, dev)
    model.grad_checkpoint = cfg.grad_checkpoint
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tr = RolloutDataset(data, cfg.state_vars, cfg.forcing_vars, cfg.train_years, cfg.n_hist, 1, forcing_mode=cfg.forcing_mode)
    # validation at ONE horizon for every epoch, the longest rollout of the curriculum:
    # comparing losses of different rollout lengths would always select the first, 1-step epochs
    k_val = cfg.val_rollout or max(r for _, r in cfg.rollout_schedule)
    va = RolloutDataset(data, cfg.state_vars, cfg.forcing_vars, cfg.val_years, cfg.n_hist, k_val,
                        stride=4, forcing_mode=cfg.forcing_mode)
    start, best, step = 0, float("inf"), 0
    last = out / "forecaster_last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best, step = ck["epoch"] + 1, ck["best"], ck["step"]
        print(f"resumed at epoch {start}", flush=True)
    total = cfg.epochs * max(1, len(tr) // cfg.batch_size)
    log = open(out / "train_forecaster.jsonl", "a")
    for epoch in range(start, cfg.epochs):
        K = cfg.rollout_at(epoch)
        tr.set_rollout(K) if K > tr.rollout else None
        dl = DataLoader(tr, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                        drop_last=True, pin_memory=dev.type == "cuda", persistent_workers=False)
        model.train()
        t0, losses, parts = time.time(), [], {}
        for batch in dl:
            b = to_dev(batch, dev)
            cosine(opt, step, total, cfg.lr)
            with autocast(cfg, dev):
                loss, comp = forecaster_losses(model, b, static_tensor(data, b["state"].shape[0], dev),
                                               cfg, K)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(loss.item())
            for k, v in comp.items():
                parts.setdefault(k, []).append(float(v.detach()))
            step += 1
        val = evaluate_loss(model, va, data, cfg, dev, k_val)
        decay = torch.exp(-torch.nn.functional.softplus(model.gamma.detach())).squeeze()
        rec = dict(epoch=epoch, rollout=K, train=float(np.mean(losses)), val=val, val_rollout=k_val,
                   operator=cfg.operator, params=n_params(model),
                   **{f"train_{k}": float(np.mean(v)) for k, v in parts.items()},
                   decay_min=float(decay.min()), decay_median=float(decay.median()),
                   **({"skip_decay_median": float(model.small_decay().detach().median())}
                      if model.rho is not None else {}),
                   lr=opt.param_groups[0]["lr"], seconds=time.time() - t0)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if val < best:
            best = val
            save(out / "forecaster.pt", model=model.state_dict(), epoch=epoch, val=val)
        save(last, model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, best=best, step=step)
    return model


@torch.no_grad()
def evaluate_loss(model, ds, data, cfg, dev, K):
    model.eval()
    dl = DataLoader(ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    tot, n = 0.0, 0
    for batch in dl:
        b = to_dev(batch, dev)
        with autocast(cfg, dev):
            pred = model(b["state"], b["forcing"], b["season"],
                         static_tensor(data, b["state"].shape[0], dev), rollout=K)
        tot += masked_mse(pred.float(), b["state"][:, cfg.n_hist:cfg.n_hist + K]).item() * len(pred)
        n += len(pred)
    return tot / max(n, 1)


def train_diffusion(cfg: Config, data: PentadData, out: Path, dev, resume=True):
    fc = build_forecaster(cfg, dev)
    fc.load_state_dict(torch.load(out / "forecaster.pt", map_location=dev)["model"])
    fc.eval().requires_grad_(False)
    model = build_diffusion(cfg, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.diff_lr, weight_decay=cfg.weight_decay)
    tr = RolloutDataset(data, cfg.state_vars, cfg.forcing_vars, cfg.train_years, cfg.n_hist, 1, forcing_mode=cfg.forcing_mode)
    start, step = 0, 0
    last = out / "diffusion_last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, step = ck["epoch"] + 1, ck["step"]
    total = cfg.diff_epochs * max(1, len(tr) // cfg.batch_size)
    log = open(out / "train_diffusion.jsonl", "a")
    h = cfg.n_hist
    for epoch in range(start, cfg.diff_epochs):
        dl = DataLoader(tr, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=True)
        model.train()
        t0, losses = time.time(), []
        for batch in dl:
            b = to_dev(batch, dev)
            st = static_tensor(data, b["state"].shape[0], dev)
            with torch.no_grad(), autocast(cfg, dev):
                x_hat = fc(b["state"], b["forcing"], b["season"], st, rollout=1)[:, 0].float()
            r = b["state"][:, h] - x_hat
            ctx = model.context(x_hat, b["state"][:, h - 1], b["forcing"][:, h], st, b["season"][:, h])
            cosine(opt, step, total, cfg.diff_lr)
            with autocast(cfg, dev):
                loss = model.loss(r, ctx)
            opt.zero_grad(set_to_none=True)
            loss.float().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(loss.item())
            step += 1
        rec = dict(epoch=epoch, train=float(np.mean(losses)), seconds=time.time() - t0)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        save(out / "diffusion.pt", model=model.state_dict(), epoch=epoch)
        save(last, model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, step=step)
    return model


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config")
    p.add_argument("--stage", choices=["forecaster", "diffusion"], default="forecaster")
    p.add_argument("--no-resume", action="store_true")
    a = p.parse_args(argv)
    cfg = Config.load(a.config)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")
    dev = device_of()
    data = PentadData(cfg.data_root, cfg.level)
    print(f"device {dev}, level {cfg.level}, N {data.anom.shape[-1]}, T {data.anom.shape[0]}", flush=True)
    if a.stage == "forecaster":
        train_forecaster(cfg, data, out, dev, resume=not a.no_resume)
    else:
        train_diffusion(cfg, data, out, dev, resume=not a.no_resume)


if __name__ == "__main__":
    sys.exit(main())
