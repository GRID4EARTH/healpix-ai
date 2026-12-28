"""Training of the masked model.

    python -m healpix_ai.foundation.train --quick --out runs/foundation       # a few steps on random maps
    python -m healpix_ai.foundation.train --out runs/foundation               # the whole training
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import data, hk27
from .model import Config, MaskedModel, draw_masks, hidden, loss_of
from .references import N_WINDOWS, questions, scored
from .windows import Normaliser, Windows

SHARES = (0.12, 0.25, 0.5)                                          # parts of the tokens that are read


def autocast(dev):
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")


@torch.no_grad()
def answer(net, w, times, hide, batch: int = 96, every: int = 1, know=(True, True)):
    """The model on one question, all the windows of the given times (or one in ``every``): yields ``(output, x)``."""
    keep = torch.nonzero(~hide.flatten())[:, 0].to(w.device)
    pairs = torch.cartesian_prod(torch.as_tensor(times, device=w.device), torch.arange(0, N_WINDOWS, every, device=w.device))
    for p in pairs.split(batch):
        b = w.cut(p[:, 0], p[:, 1])
        with autocast(w.device):
            out = net(b, keep.expand(len(p), -1), *(None if k else torch.zeros(len(p), dtype=torch.bool, device=w.device) for k in know))
        yield out.float(), b["x"]


def validation(net, w, times, every: int = 1) -> dict:
    """Mean squared error of each question, averaged over the fields asked."""
    res, used = {}, net.used
    for name, hide in questions().items():
        m = scored(hide).to(w.device)[..., None] & used
        parts = [(((o - x) ** 2) * m).sum((0, 1, 2, 4)) / len(x) for o, x in answer(net, w, times, hide, every=every)]
        n = m.sum((0, 1, 3))
        res[name] = float((torch.stack(parts).mean(0)[n > 0] / n[n > 0]).mean())
    return res


def train(net, w, wv, steps: int, batch: int = 128, lr: float = 5e-4, checks: int = 20, path=None, seed: int = 0, average: float = 0.999,
          unknown: float = 0.15, every: int = 1):
    """AdamW, cosine learning rate, moving average of the weights; keeps the best validation score."""
    dev = w.device
    g = torch.Generator(dev).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95), fused=dev.type == "cuda")
    smooth = [p.detach().clone() for p in net.parameters()]
    scaler_steps, t0, log, best = max(steps // 20, 1), time.monotonic(), [], math.inf
    times = wv.usable[torch.linspace(0, len(wv.usable) - 1, 8 if steps > 50 else 1).long()]
    for k in range(steps):
        for q in opt.param_groups:
            q["lr"] = lr * min(1, (k + 1) / scaler_steps) * 0.5 * (1 + math.cos(math.pi * k / steps))
        b = w.draw(batch, g)
        keep = draw_masks(b["xy"], SHARES[k % len(SHARES)], g)
        know = [torch.rand(batch, device=dev, generator=g) >= unknown for _ in range(2)]
        with autocast(dev):
            out = net(b, keep, *know)
        loss = loss_of(out.float(), b["x"], hidden(keep), net.used)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(smooth, list(net.parameters()), 1 - min(average, (k + 1) / (k + 10)))
        if (k + 1) % max(steps // checks, 1) == 0 or k + 1 == steps:
            now = [p.detach().clone() for p in net.parameters()]
            with torch.no_grad():
                torch._foreach_copy_(list(net.parameters()), smooth)
                net.eval()
                v = validation(net, wv, times, every)
                mean = sum(v.values()) / len(v)
                if not math.isfinite(mean):
                    raise FloatingPointError(f"the validation score is {mean} at step {k + 1}")
                if mean < best:
                    best = mean
                    if path is not None:
                        net.save(path, step=k + 1, validation=v)
                torch._foreach_copy_(list(net.parameters()), now)
                net.train()
            log.append({"step": k + 1, "loss": loss.item(), "s": time.monotonic() - t0, **v})
            print(f"step {k + 1}/{steps}  loss {loss.item():.4f}  validation {mean:.4f}{' *' if mean == best else ''}  {log[-1]['s']:.0f} s", flush=True)
    return log


def prepare(device, quick: bool = False, splits=("train", "valid")):
    """The windows of the splits, normalised with the training years."""
    if quick:
        d = {s: data.fake(16, k) for k, s in enumerate(splits)}
        norm = Normaliser.fit(data.fake(64, 9))
        return norm, {s: Windows(v, norm, None, device) for s, v in d.items()}
    from ..tutorials.era5 import cache_dir
    path = cache_dir() / "foundation_usual.npz"
    if not path.exists():
        Normaliser.fit(data.load("train")).save(path)
    norm = Normaliser.load(path)
    ground = data.constants()
    return norm, {s: Windows(hk27.load() if s == "hk27" else data.load(s), norm, ground, device) for s in splits}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/foundation")
    p.add_argument("--quick", action="store_true", help="a small model, a few steps, random maps")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, w = prepare(dev, a.quick)
    cfg = Config(dim=32, depth=1, heads=2, decoder_dim=32, decoder_depth=1, decoder_heads=2) if a.quick else Config()
    net = MaskedModel(cfg).to(dev)
    print(f"{sum(q.numel() for q in net.parameters()) / 1e6:.1f} million parameters on {dev}", flush=True)
    log = train(net, w["train"], w["valid"], 4 if a.quick else a.steps, 4 if a.quick else a.batch, checks=2 if a.quick else 20,
                path=out / f"masked_{a.seed}.pt", seed=a.seed, every=48 if a.quick else 1)
    (out / f"masked_{a.seed}.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
