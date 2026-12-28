"""Train an embedder on the shards of a configuration.

    python -m healpix_ai.embedding.train configs/embed_s2.yaml

Writes ``embedder.pt`` (the teacher, to use), ``last.pt`` (to resume: resubmit the same command)
and ``train.jsonl`` in ``out_dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import EmbedConfig
from .data import FlatSampler, PairSampler, TokenDataset
from .evaluate import embedding_health
from .ssl import SelfDistillation


def _cos(a, b, t):
    return b + (a - b) * 0.5 * (1 + math.cos(math.pi * min(max(t, 0.0), 1.0)))


def _atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg: EmbedConfig, max_steps: int | None = None, resume: bool = True, log_every: int = 50) -> Path:
    torch.manual_seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")
    ds = TokenDataset(cfg, "train")
    if len(ds) < cfg.batch_size:
        raise ValueError(f"{len(ds)} training images for a batch of {cfg.batch_size}.")
    stats_file = out / "statistics.json"
    if stats_file.exists():
        stats = json.loads(stats_file.read_text())
    else:
        stats = ds.statistics()
        stats_file.write_text(json.dumps(stats))
    sampler = None
    if cfg.flat_keep < 1:
        f = out / "contrast.npy"
        contrast = np.load(f) if f.exists() else ds.contrast(stats)
        if len(contrast) != len(ds):
            raise ValueError(f"{f}: computed for other images, delete it.")
        np.save(f, contrast)
        sampler = FlatSampler(contrast < cfg.flat_threshold, cfg.flat_keep, cfg.seed)
        print(f"{int(sampler.flat.sum())} flat images of {len(ds)}, {sampler.n_flat} drawn per epoch", flush=True)
        if len(sampler) < cfg.batch_size:
            raise ValueError(f"{len(sampler)} images per epoch for a batch of {cfg.batch_size}.")
    if cfg.cross_weight:
        sampler = PairSampler(ds.image_ids, cfg.seed, sampler)
        i = ds.image_ids[np.fromiter(sampler, np.int64)].reshape(-1, 2)
        print(f"{(i[:, 0] == i[:, 1]).mean():.0%} of the images next to another date of their place", flush=True)
    dl = DataLoader(ds, cfg.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=True, num_workers=cfg.num_workers,
                    pin_memory=dev.type == "cuda", persistent_workers=cfg.num_workers > 0)
    model = SelfDistillation(cfg, stats).to(dev)
    named = list(model.student.named_parameters())
    decay = [p for n, p in named if p.ndim > 1 and "lead" not in n and "unknown" not in n]
    keep = {id(p) for p in decay}
    opt = torch.optim.AdamW([{"params": decay, "decay": True},
                             {"params": [p for _, p in named if id(p) not in keep], "decay": False}],
                            lr=cfg.lr, betas=(0.9, 0.95), fused=dev.type == "cuda")
    n = len(dl)
    total, step, epoch0 = cfg.epochs * n, 0, 0
    last = out / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, epoch0 = ck["step"], ck["epoch"] + 1
    print(f"{len(ds)} images, {n} steps per epoch, {sum(p.numel() for p in model.student['net'].parameters()):,} "
          f"parameters, start at epoch {epoch0}", flush=True)
    log = (out / "train.jsonl").open("a")
    done = False
    for epoch in range(epoch0, cfg.epochs):
        model.train()
        if sampler is not None:
            sampler.epoch = epoch
        acc, seen, t0 = {}, 0, time.time()
        for batch in dl:
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            warm = cfg.warmup_epochs * n
            lr = cfg.lr * (step + 1) / warm if step < warm else _cos(cfg.lr, cfg.min_lr, (step - warm) / max(total - warm, 1))
            wd = _cos(cfg.weight_decay[0], cfg.weight_decay[1], step / total)
            for g in opt.param_groups:
                g["lr"], g["weight_decay"] = lr, wd if g["decay"] else 0.0
            a, b = cfg.teacher_temp
            temp = a + (b - a) * min(step / max(cfg.teacher_temp_epochs * n, 1), 1.0)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cfg.amp and dev.type == "cuda"):
                loss, logs = model(batch, temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step < cfg.freeze_last_epochs * n:
                for k in ("image", "token"):
                    model.student[k].last.grad = None
            gn = torch.nn.utils.clip_grad_norm_(model.student.parameters(), cfg.grad_clip)
            if not torch.isfinite(gn):
                raise FloatingPointError(f"non-finite gradient at step {step}: { {k: float(v) for k, v in logs.items()} }")
            opt.step()
            model.update_teacher(_cos(cfg.ema, 1.0, step / total))
            step, seen = step + 1, seen + 1
            for k, v in logs.items():
                acc[k] = acc.get(k, 0) + v
            if seen % log_every == 0:
                print(f"epoch {epoch} {seen}/{n} " + " ".join(f"{k} {float(v) / seen:.3f}" for k, v in acc.items())
                      + f"  {seen * cfg.batch_size / (time.time() - t0):.0f} images/s", flush=True)
            if max_steps and step >= max_steps:
                done = True
                break
        rate = seen * cfg.batch_size / (time.time() - t0)
        rec = {"epoch": epoch, "step": step, "lr": lr, **{k: float(v) / seen for k, v in acc.items()},
               "images_per_s": rate, **embedding_health(model.teacher["net"], batch)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch}, last)
        model.teacher["net"].save(out / "embedder.tmp", epoch=epoch)
        (out / "embedder.tmp").replace(out / "embedder.pt")
        if done:
            break
    return out / "embedder.pt"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--max-steps", type=int, help="stop after this many steps (speed test)")
    p.add_argument("--out-dir")
    p.add_argument("--no-resume", action="store_true")
    a = p.parse_args(argv)
    cfg = EmbedConfig.load(a.config, **({"out_dir": a.out_dir} if a.out_dir else {}))
    train(cfg, a.max_steps, not a.no_resume)


if __name__ == "__main__":
    main()
