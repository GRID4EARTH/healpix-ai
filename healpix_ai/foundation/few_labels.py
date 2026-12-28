"""Is the masked model useful?  Tropical storms learned from a few labelled maps.

A method receives ``n`` labelled maps and nothing else: it learns on three quarters of them, and the last
quarter chooses when to stop and the threshold.  All the methods see the same numbers: ten fields
at two times.  The scores are those of the ResNet tutorial on single maps, on years that nobody has seen.

    pretrained             the masked model, all its weights adjusted
    pretrained, frozen     the masked model as it is, only a small head is learned
    untrained, frozen      the same with random weights
    from scratch           the same network, all its weights learned from the labels
    ResNet                 the network of the tutorial, on whole maps
    curl maxima            the highest values of the curl of the wind; only two thresholds to choose

    python -m healpix_ai.foundation.few_labels --weights runs/foundation/masked_0.pt --out runs/foundation
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import grid
from ..tutorials import resnet, storms
from ..tutorials.common import fit
from ..tutorials.fast import speed_up
from . import data, windows as win
from .model import MaskedModel
from .references import CENTRAL, N_WINDOWS
from .train import autocast

BUDGETS = (20, 100, 500, 2000)
THRESHOLDS = np.array([0.03, 0.05, 0.08, 0.12, 0.17, 0.23, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])


class StormHead(nn.Module):
    """The masked model reads a whole window; three numbers come out for each of its 16 central cells."""

    def __init__(self, body: MaskedModel, frozen: bool):
        super().__init__()
        self.body, self.frozen, dim = body, frozen, body.cfg.dim
        # the decoder is not used
        for n, p in body.named_parameters():
            p.requires_grad_(not frozen and not n.startswith(("decoder", "to_decoder", "norm_out", "write", "where_out", "unknown")))
        self.mix = nn.Parameter(torch.full((win.N_TIMES * win.N_GROUPS, dim), 1 / (win.N_TIMES * win.N_GROUPS)))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))
        with torch.no_grad():
            self.head[-1].weight.mul_(0.1)
            self.head[-1].bias.copy_(torch.tensor([-6.0, 0.0, 0.0]))                         # storms are rare

    def forward(self, b):                                                                    # -> [B, 3, 16]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            h = self.body.encode(b)[:, 2:]
        h = h.unflatten(1, (win.N_TIMES, win.N_PLACES, win.N_GROUPS))[:, :, :CENTRAL].transpose(1, 2).flatten(2, 3)
        return self.head((h * self.mix).sum(2)).transpose(1, 2)


def whole_maps(w: win.Windows, t) -> torch.Tensor:
    """The same numbers as whole maps ``[B, 60, 49152]``; the upper air is repeated in the cells of level 6."""
    t = torch.as_tensor(t, device=w.device)
    out = []
    for when in (t - 1, t):
        out.append(w.surface[when].float().permute(0, 2, 1, 3).flatten(2))
        out.append(w.upper[when].float().flatten(2).transpose(1, 2).repeat_interleave(win.PIXELS, 2))
    return torch.cat(out, 1)


def detections(out) -> list:
    """``out [T, 3, 3072]`` -> a list of ``(lon, lat, probability)`` per map."""
    lon, lat = grid.lonlat(data.TOKEN_LEVEL)
    out, res = np.asarray(out.float().cpu()), []
    for o in out:
        q = 1 / (1 + np.exp(-o[0].astype(float)))
        i = np.nonzero(q > 0.02)[0]
        la = np.clip(lat[i] + o[2, i] * resnet.SIZE, -89.9, 89.9)
        lo = (lon[i] + o[1, i] * resnet.SIZE / np.cos(np.radians(la))) % 360
        k = storms.thin(lo, la, q[i])
        res.append((lo[k], la[k], q[i][k]))
    return res


def hours_of(w, t) -> np.ndarray:
    return w.time[np.asarray(torch.as_tensor(t).cpu())].astype(np.int64)


class Labels:
    """The labelled maps of one draw."""

    def __init__(self, w: win.Windows, tracks, n: int, draw: int):
        rng = np.random.default_rng((n, draw))
        t = rng.choice(w.usable.cpu().numpy(), n, replace=False)
        self.t, self.w, self.tracks = t, w, tracks
        there, place = resnet.answers(tracks, hours_of(w, t))
        self.there, self.place = (torch.as_tensor(a, device=w.device) for a in (there, place))
        self.learn, self.hold = np.arange(n)[n // 4:], np.arange(n)[: n // 4]
        self.rng = rng
        self.points = int((there == 1).sum())


def learn_windows(net: StormHead, lab: Labels, batch: int = 64):
    """Half of the windows of a batch hold a storm, with weights that undo this choice."""
    w, dev = lab.w, lab.w.device
    there = lab.there[lab.learn].unflatten(1, (N_WINDOWS, CENTRAL))
    yes = torch.nonzero((there == 1).any(2))
    no = torch.nonzero(~(there == 1).any(2))
    share = [len(yes) / (len(yes) + len(no)), len(no) / (len(yes) + len(no))]
    t = torch.as_tensor(lab.t, device=dev)
    learn = torch.as_tensor(lab.learn, device=dev)
    storms_per_window = max(int((there == 1).sum()), 1) / (len(yes) + len(no))

    def pairs_loss(maps, centres, weight):
        with autocast(dev):
            out = net(w.cut(t[maps], centres))
        cells = w.cells[centres, :CENTRAL]
        y, xy = lab.there[maps[:, None], cells], lab.place[maps[:, None], :, cells].transpose(1, 2)
        storm = (y == 1).float()
        e = nn.functional.binary_cross_entropy_with_logits(out[:, 0].float(), storm, reduction="none") * (y >= 0)
        e = e + (out[:, 1:].float() - xy).abs().sum(1) * storm
        return (e.sum(1) * weight).mean() / storms_per_window

    def loss():
        parts = [p[torch.randint(len(p), (batch // 2,), device=dev)] for p in (yes, no) if len(p)]
        weight = torch.cat([torch.full((len(p),), 2 * s, device=dev) for p, s in zip(parts, share if len(yes) else share[1:])])
        p = torch.cat(parts)
        return pairs_loss(learn[p[:, 0]], p[:, 1], weight)

    def valid():
        some = torch.cartesian_prod(torch.as_tensor(lab.hold, device=dev), torch.arange(N_WINDOWS, device=dev))
        if len(some) > 40000:
            some = some[torch.linspace(0, len(some) - 1, 40000, device=dev).long()]
        return sum(pairs_loss(q[:, 0], q[:, 1], torch.ones(len(q), device=dev)) * len(q) for q in some.split(256)) / len(some)
    return loss, valid


def learn_maps(net, lab: Labels, batch: int = 8):
    """The ResNet reads whole maps, as in its tutorial."""
    dev = lab.w.device

    def one(i):
        with autocast(dev):
            out = net(whole_maps(lab.w, lab.t[i]))
        return resnet.loss_of(out.float(), lab.there[i], lab.place[i])

    def valid():
        parts = [lab.hold[k:k + 16] for k in range(0, len(lab.hold), 16)]
        n = [max(int((lab.there[i] == 1).sum()), 1) for i in parts]
        return sum(k * one(i) for k, i in zip(n, parts)) / sum(n)
    return lambda: one(lab.rng.choice(lab.learn, batch)), valid


@torch.no_grad()
def outputs(net, w, t, batch: int = 384) -> torch.Tensor:
    """``[T, 3, 3072]`` for the times ``t``."""
    t = torch.as_tensor(t, device=w.device)
    if not isinstance(net, StormHead):
        return torch.cat([net(whole_maps(w, k)).float() for k in t.split(16)])
    pairs = torch.cartesian_prod(t, torch.arange(N_WINDOWS, device=w.device))
    out = []
    for p in pairs.split(batch):
        with autocast(w.device):
            out.append(net(w.cut(p[:, 0], p[:, 1])).float())
    return torch.cat(out).unflatten(0, (len(t), N_WINDOWS)).transpose(1, 2).flatten(2)       # level 2 centres are in NESTED order


def tune(found, tracks, hours, levels, tropics=(90.0,)):
    return max(((storms.score(resnet.keep(found, a, b), tracks, hours)["f1"], a, b) for a in levels for b in tropics), key=lambda r: r[0])[1:]


def curl_of(split: str, t) -> np.ndarray:
    """``[T, 2, 49152]``, divergence and cyclonic curl in 1e-5 s-1, of the maps ``t`` of a split."""
    d = data.load(split)["surface"]
    f, sign, out = storms.DivergenceCurl(data.LEVEL), np.sign(grid.lonlat(data.LEVEL)[1]), []
    for i in range(0, len(t), 64):
        u, v = (np.stack([d[n][k] for k in t[i:i + 64]]).astype(np.float32) for n in ("u10", "v10"))
        div, curl = f(u, v)
        out.append(np.stack([div, curl * sign], 1) * 1e5)
    return np.concatenate(out)


def network(method: str, weights, dev):
    if method == "ResNet":
        net = resnet.ResNet(data.LEVEL, 2 * (len(data.SURFACE) + len(data.UPPER) * len(data.PRESSURE)), 3, device=dev)
        with torch.no_grad():
            net.head.bias[0] = -6.0
        return speed_up(net), 1e-3
    body = MaskedModel.load(weights, dev).train()
    if not method.startswith("pretrained"):
        body = MaskedModel(body.cfg).to(dev)
    frozen = method.endswith("frozen")
    return StormHead(body, frozen).to(dev), 1e-3 if frozen else 2e-4


METHODS = ("pretrained", "pretrained, frozen", "untrained, frozen", "from scratch", "ResNet")


def run(method, n, draw, w, tests, tracks, weights, steps):
    """One training and its scores on the test years."""
    torch.manual_seed(1000 * n + draw)
    lab = Labels(w, tracks, n, draw)
    net, lr = network(method, weights, w.device)
    loss, valid = learn_maps(net, lab) if method == "ResNet" else learn_windows(net, lab)
    fit(net, loss, steps, lr=lr, name=f"{method}, {n} maps, draw {draw}", valid=valid, checks=10, average=0.99)
    hold = lab.t[lab.hold]
    level, _ = tune(detections(outputs(net, w, hold)), tracks, hours_of(w, hold), THRESHOLDS)
    res = {"method": method, "maps": n, "draw": draw, "storm_points": lab.points, "threshold": float(level)}
    for s, v in tests.items():
        t = v.usable
        res[s] = storms.score(resnet.keep(detections(outputs(net, v, t)), level), tracks, hours_of(v, t))
    return res


def run_curl(n, draw, w, tests, tracks, cache):
    """The curl maxima have nothing to learn: all the labelled maps choose the two thresholds."""
    lab = Labels(w, tracks, n, draw)
    found = resnet.detect_maxima(curl_of("train", lab.t))
    level, tropics = tune(found, tracks, hours_of(w, lab.t), resnet.LEVELS["curl maxima"], (25.0, 30.0, 35.0, 40.0))
    res = {"method": "curl maxima", "maps": n, "draw": draw, "storm_points": lab.points, "threshold": [float(level), float(tropics)]}
    for s, v in tests.items():
        if s not in cache:
            cache[s] = resnet.detect_maxima(curl_of(s, v.usable.cpu().numpy()))
        res[s] = storms.score(resnet.keep(cache[s], level, tropics), tracks, hours_of(v, v.usable))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--out", default="runs/foundation")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    p.add_argument("--methods", nargs="+", default=[*METHODS, "curl maxima"])
    p.add_argument("--tests", nargs="+", default=["test2016", "test2021"])
    a = p.parse_args()
    from .train import prepare
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = prepare(dev, splits=("train", *a.tests))[1]
    tests, tracks = {s: w[s] for s in a.tests}, storms.load_tracks()
    path = Path(a.out) / "few_labels.jsonl"                                                  # a line per run; a rerun goes on
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["method"], r["maps"], r["draw"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    cache, t0 = {}, time.monotonic()
    for n in a.budgets:
        for draw in range(a.draws):
            for m in a.methods:
                if (m, n, draw) in done:
                    continue
                r = run_curl(n, draw, w["train"], tests, tracks, cache) if m == "curl maxima" else run(m, n, draw, w["train"], tests, tracks, a.weights, a.steps)
                with path.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                print(m, n, draw, {s: round(r[s]["f1"], 3) for s in tests}, f"{time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
