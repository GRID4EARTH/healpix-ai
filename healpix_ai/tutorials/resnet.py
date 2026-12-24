"""ResNet: find the tropical storms in the wind, then follow them.

    python -m healpix_ai.tutorials.resnet --out docs/figures
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from healpix_analyse import HealPixConv
from torch import nn

from .. import grid
from ..models.blocks import ConvNormAct, Down, ResBlock
from . import era5, storms
from .common import cli, device, draw_map, fit, location, n_params, trained
from .fast import speed_up
from .toy import Neighbours

COARSE = storms.LEVEL - 2                                          # the answers are given on cells of 410 km
SIZE = float(np.degrees(np.sqrt(4 * np.pi / (12 * 4 ** COARSE))))    # width of such a cell, degrees


class ResNet(nn.Module):
    """Residual blocks, one level coarser between two stages, then ``n_out`` numbers for each coarse cell."""

    def __init__(self, level: int, c_in: int, n_out: int, widths=(24, 48, 96), blocks=(1, 2, 4), device=None):
        super().__init__()
        self.register_buffer("where", location(level, device))
        stages = [ConvNormAct(level, c_in + 3, widths[0], device=device)]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            if i:
                stages.append(Down(level - i + 1, widths[i - 1], w, device=device))
            stages += [ResBlock(level - i, w, device=device) for _ in range(n)]
        self.stages = nn.Sequential(*stages)
        self.head = HealPixConv(level - len(widths) + 1, widths[-1], n_out, kernel_sz=3, device=device)

    def forward(self, x):                                          # [B, c_in, N]
        x = torch.cat([x, self.where.expand(len(x), -1, -1)], 1)
        return self.head(self.stages(x))                           # [B, n_out, N / 4**(len(widths) - 1)]


# ---- the answers to learn ----------------------------------------------------------
def answers(tracks, hours):
    """For each map and coarse cell: is there a storm (1, 0, or -1: do not ask), and its place in the cell."""
    n = 12 * 4 ** COARSE
    lon, lat = grid.lonlat(COARSE)
    there, place = np.zeros((len(hours), n), np.int8), np.zeros((len(hours), 2, n), np.float32)
    for t, points in enumerate(storms.at(tracks, hours)):
        if not len(points):
            continue
        there[t, (storms.distance(lon, lat, tracks["lon"][points], tracks["lat"][points]) < 500).any(1)] = -1
        good = points[tracks["tropical"][points]]
        x, y = tracks["lon"][good], tracks["lat"][good]
        cell = grid.lonlat_to_cell(x, y, COARSE)
        there[t, cell] = 1
        place[t, 0, cell] = ((x - lon[cell] + 180) % 360 - 180) * np.cos(np.radians(y)) / SIZE
        place[t, 1, cell] = (y - lat[cell]) / SIZE
    return there, place


def loss_of(out, there, place):
    """Cross-entropy for "is there a storm", and distance to its place, over the cells that hold one."""
    storm = there == 1
    n = storm.sum().clamp_min(1)
    found = F.binary_cross_entropy_with_logits(out[:, 0], storm.float(), reduction="none")[there >= 0].sum() / n
    d = (out[:, 1:] - place).abs().sum(1)[storm].sum() / n
    return found + d


# ---- from maps to detections -------------------------------------------------------
@torch.no_grad()
def detect(net, x, low: float = 0.03):
    """The storms seen by the network in each map: a list of ``(lon, lat, probability)``."""
    lon, lat = grid.lonlat(COARSE)
    dev, res = next(net.parameters()).device, []
    for b in torch.split(torch.arange(len(x)), 32):
        out = net(torch.as_tensor(np.asarray(x[b[0]: b[-1] + 1], np.float32), device=dev))
        p, place = torch.sigmoid(out[:, 0]).cpu().numpy(), out[:, 1:].cpu().numpy() * SIZE
        for q, d in zip(p, place):
            i = np.nonzero(q > low)[0]
            la = lat[i] + d[1, i]
            lo = (lon[i] + d[0, i] / np.cos(np.radians(la))) % 360
            k = storms.thin(lo, la, q[i])
            res.append((lo[k], la[k], q[i][k]))
    return res


def detect_maxima(x, low: float = 6.0, smooth: int = 0, device="cpu"):
    """The simple method: the highest values of the cyclonic curl, at 500 km at least from each other."""
    lon, lat = grid.lonlat(storms.LEVEL)
    nb, res = Neighbours(storms.LEVEL, device), []
    v = torch.as_tensor(np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
                                  np.sin(np.radians(lat))], 1), dtype=torch.float32, device=device)
    tropics = torch.as_tensor(np.abs(lat) < 50, device=device)
    for b in torch.split(torch.arange(len(x)), 32):
        curl = nb.smooth(torch.as_tensor(np.asarray(x[b[0]: b[-1] + 1, 1], np.float32), device=device), smooth)
        around = curl[:, nb.idx]                                                                  # [B, N, 8]
        top = (curl > low) & (curl >= around.amax(-1)) & tropics
        for m, a, q in zip(top, around, curl):
            i = torch.nonzero(m)[:, 0]
            w = torch.cat([q[i, None], a[i]], 1).clamp_min(0)                                     # centre of mass of the peak
            c = (w[..., None] * v[torch.cat([i[:, None], nb.idx[i]], 1)]).sum(1)
            c = (c / c.norm(dim=1, keepdim=True)).cpu().numpy()
            lo, la, s = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360, np.degrees(np.arcsin(c[:, 2])), q[i].cpu().numpy()
            k = storms.thin(lo, la, s)
            res.append((lo[k], la[k], s[k]))
    return res


def keep(detections, least: float, tropics: float = 90.0):
    return [tuple(a[(d[2] >= least) & (np.abs(d[1]) <= tropics)] for a in d) for d in detections]


def tune(detections, tracks, hours, levels, tropics=(90.0,)):
    """The settings with the best F1 on the validation years, without then with the tracks."""
    single = max(((storms.score(keep(detections, a, b), tracks, hours)["f1"], a, b) for a in levels for b in tropics), key=lambda r: r[0])
    b, best = single[2], None
    for a in levels:
        kept = keep(detections, a, b)
        for reach in (200.0, 300.0, 450.0, 600.0):
            ids = storms.link(kept, reach, shortest=1)
            for shortest in (2, 4, 6, 8, 10, 12, 16):
                f = storms.score(kept, tracks, hours, storms.longer(ids, shortest))["f1"]
                if best is None or f > best[0]:
                    best = f, a, b, reach, shortest
    return {"alone": single[1:], "tracked": best[1:]}


def evaluate(detections, tracks, hours, settings) -> dict:
    a, b = settings["alone"]
    res = {"alone": storms.score(keep(detections, a, b), tracks, hours)}
    a, b, reach, shortest = settings["tracked"]
    kept = keep(detections, a, b)
    ids = storms.link(kept, reach, shortest=shortest)
    return res | {"tracked": storms.score(kept, tracks, hours, ids), "settings": {k: [float(q) for q in v] for k, v in settings.items()}}, (kept, ids)


def data(split, quick):
    if quick:
        return storms.fake(split)
    return (*storms.load_wind(split), storms.load_tracks())


def train(quick=False, weights=None, steps=4000, seed=0, widths=(24, 48, 96), blocks=(1, 2, 4), lr=2e-3, batch=16, channels=(0, 1), checks=10):
    dev = device()
    torch.manual_seed(seed)
    hours, x, tracks = data("train", quick)
    hv, xv, _ = data("valid", quick)
    std = np.asarray(x[::50], np.float32).std((0, 2))[:, None]
    x = torch.as_tensor(np.asarray(x), device=dev)                                                # half precision
    there, place = (torch.as_tensor(a, device=dev) for a in answers(tracks, hours))
    pick = np.arange(0, len(hv), 1 if quick else 7)
    xs, (ts, ps) = torch.as_tensor(np.asarray(xv[pick]), device=dev), (torch.as_tensor(a, device=dev) for a in answers(tracks, hv[pick]))
    net = ResNet(storms.LEVEL, 2, 3, widths, blocks, device=dev)
    net.scale = torch.as_tensor(1 / std, device=dev)
    net.register_forward_pre_hook(lambda m, a: (a[0].float() * m.scale,))
    with torch.no_grad():
        net.head.bias[0] = -6.0                                                                    # storms are rare
    speed_up(net)

    def loss():
        i = torch.randint(len(x), (batch,), device=dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            out = net(x[i])
        return loss_of(out.float(), there[i], place[i])

    def valid():
        n = [(int((t == 1).sum()), a, t, p) for a, t, p in zip(xs.split(32), ts.split(32), ps.split(32))]
        return sum(max(k, 1) * loss_of(net(a), t, p) for k, a, t, p in n) / sum(max(k, 1) for k, *_ in n)
    best = trained(weights, f"resnet_{seed}", net, lambda: fit(net, loss, 2 if quick else steps, lr=lr, name="resnet", valid=valid, checks=checks))
    return net, best


LEVELS = {"ResNet": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]), "curl maxima": np.array([10, 12, 14, 16, 18, 20, 23, 26, 30.0])}


def main(out, quick=False, weights=None):
    net, _ = train(quick, weights)
    dev, res, runs = device(), {"parameters": n_params(net)}, {}
    sides = {}
    for split in ("valid", "test"):
        hours, x, tracks = data(split, quick)
        sides[split] = hours, x, tracks, {"curl maxima": detect_maxima(x, device=dev), "ResNet": detect(net, x)}
    hv, _, tracks, found = sides["valid"]
    settings = {n: tune(d, tracks, hv, LEVELS[n][:: 3 if quick else 1], (25.0, 27.5, 30.0, 32.5, 35.0, 40.0) if n == "curl maxima" else (90.0,))
                for n, d in found.items()}
    hours, x, tracks, found = sides["test"]
    res["maps"] = {"valid": len(hv), "test": len(hours)}
    for n, d in found.items():
        res[n], runs[n] = evaluate(d, tracks, hours, settings[n])
    figure(out / "resnet.png", hours, x, tracks, runs, quick)
    return "resnet", res


def figure(path, hours, x, tracks, runs, quick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    day = int(np.argmin(np.abs(hours - np.datetime64("2017-09-08T00", "h").astype(np.int64))))
    kept, ids = runs["ResNet"]
    fig = plt.figure(figsize=(12, 8), layout="constrained")
    rows = fig.add_gridspec(2, 3, height_ratios=(1.15, 1))
    ax = fig.add_subplot(rows[0, :], projection="mollweide")
    im = draw_map(ax, np.asarray(x[day, 1], np.float32), f"{np.datetime64(int(hours[day]), 'h')} UTC: cyclonic curl", era5.land(6, quick),
                  center=250, cmap="RdBu_r", vmin=-15, vmax=15)
    fig.colorbar(im, ax=ax, shrink=0.7, label="$10^{-5}$ s$^{-1}$")
    seen = storms.at(tracks, hours[day: day + 1])[0]
    seen = seen[tracks["tropical"][seen]]
    for lon, lat, style in ((tracks["lon"][seen], tracks["lat"][seen], {"marker": "o", "s": 150, "facecolor": "none", "edgecolor": "k", "label": "observed"}),
                            (*(a[ids[day] >= 0] for a in kept[day][:2]), {"marker": "+", "s": 90, "color": "C2", "label": "ResNet"})):
        ax.scatter(np.radians((lon - 250 + 180) % 360 - 180), np.radians(lat), zorder=5, linewidths=1.8, **style)
    ax.legend(loc="lower right", fontsize=8)

    ax = fig.add_subplot(rows[1, :2])                                                             # the track of one storm
    name = tracks["storm"][seen][tracks["wind"][seen].argmax()] if len(seen) else tracks["storm"][0]
    mine = np.nonzero(tracks["storm"] == name)[0]
    first, last = tracks["hour"][mine].min(), tracks["hour"][mine].max()
    ax.plot((tracks["lon"][mine] + 180) % 360 - 180, tracks["lat"][mine], "k-", lw=5, alpha=0.25, label=f"{tracks['name'][mine[0]].title()}, observed")
    for (n, (kept, ids)), color in zip(runs.items(), ("C1", "C0")):
        steps = np.nonzero((hours >= first) & (hours <= last))[0]
        who = {}
        for t in steps:
            p = mine[tracks["hour"][mine] == hours[t]]
            if len(p) and len(kept[t][0]):
                d = storms.distance(tracks["lon"][p], tracks["lat"][p], *kept[t][:2])[0]
                if d.min() < 300 and ids[t][d.argmin()] >= 0:
                    who[ids[t][d.argmin()]] = who.get(ids[t][d.argmin()], 0) + 1
        for k, i in enumerate(who):
            xy = np.array([(kept[t][0][j], kept[t][1][j]) for t in steps for j in np.nonzero(ids[t] == i)[0]])
            ax.plot((xy[:, 0] + 180) % 360 - 180, xy[:, 1], ".-", color=color, ms=4, lw=1, label=n if k == 0 else None)
    lo, la = (np.concatenate([tracks[k][mine]]) for k in ("lon", "lat"))
    lo = (lo + 180) % 360 - 180
    ax.set_xlim(lo.min() - 4, lo.max() + 4)
    ax.set_ylim(la.min() - 4, la.max() + 4)
    glon, glat = np.meshgrid(np.linspace(*ax.get_xlim(), 200), np.linspace(*ax.get_ylim(), 120))
    ax.contour(glon, glat, era5.land(6, quick)[grid.lonlat_to_cell(glon.ravel() % 360, glat.ravel(), 6)].reshape(glon.shape), [0.5], colors="0.6", linewidths=0.7)
    ax.set_aspect(1 / np.cos(np.radians(la.mean())))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(rows[1, 2])                                                              # who is found, by strength
    for k, ((n, (kept, ids)), color) in enumerate(zip(runs.items(), ("C1", "C0"))):
        by = storms.score(kept, tracks, hours, ids)["detected_by_class"]
        ax.bar(np.arange(len(by)) + 0.38 * k - 0.19, [100 * (v or 0) for v in by.values()], 0.36, color=color, label=n)
    ax.set_xticks(range(len(by)), [c.replace(" (", "\n(") for c in by], fontsize=8)
    ax.set_ylabel("storm points followed (%)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    cli(__doc__, main)
