"""The figures and the numbers of the documentation page, from the files that the other programs leave.

    python -m healpix_ai.foundation.figures --out runs/foundation --to docs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import grid
from ..tutorials import era5
from .references import N_WINDOWS

TESTS = ("test2016", "test2021")
INK, SOFT = "#191919", "#666666"
COLOUR = {"pretrained": "#257de0", "ResNet": "#f47230", "simple": "#00b894", "from scratch": "#f2a600"}
MARK = {"pretrained": "o", "ResNet": "s", "simple": "^", "from scratch": "D"}


def lines(path: Path) -> list:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def by_budget(rows: list, key: str) -> dict:
    """``{method: {test: {maps: [a score per draw]}}}``."""
    out = {}
    for r in rows:
        for t in TESTS:
            out.setdefault(r["method"], {}).setdefault(t, {}).setdefault(str(r["maps"]), []).append(round(r[t][key], 4))
    return out


def numbers(out: Path) -> dict:
    def mean(table):
        return {s: {q: {m: round(float(np.mean(list(v.values()))), 4) for m, v in ms.items()} for q, ms in t.items()} for s, t in table.items()}
    a, b = (mean(json.loads((out / f"scores_{n}.json").read_text())) for n in ("references", "masked_model"))
    rain, few = lines(out / "rain.jsonl"), lines(out / "few_labels.jsonl")
    return {"reconstruction": {s: {q: {**a[s][q], **b[s][q]} for q in a[s]} for s in a},
            "rain, error": by_budget(rain, "error"), "rain, 10 mm or more": by_budget(rain, "heavy rain"), "storms, F1": by_budget(few, "f1"),
            "week": mean({"test": json.loads((out / "week.json").read_text())["test"]})["test"],
            "without the cell or the date": mean(json.loads((out / "blind.json").read_text()))}


def few_labels(path: Path, res: dict):
    """Three panels: the score against the number of labelled maps, mean of the two test years, a dot per draw."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = (("rain, error", "network, cell by cell", "Rain: error (lower is better)", "cell by cell"),
              ("rain, 10 mm or more", "network, cell by cell", "10 mm or more: hit score (higher is better)", "cell by cell"),
              ("storms, F1", "curl maxima", "Storms: F1 score (higher is better)", "curl maxima"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (key, simple, title, short) in zip(axes, panels):
        for name, method in (("from scratch", "from scratch"), ("simple", simple), ("ResNet", "ResNet"), ("pretrained", "pretrained")):
            d = res[key][method]
            maps = [int(n) for n in d[TESTS[0]]]
            draws = [np.mean([d[t][str(n)] for t in TESTS], 0) for n in maps]
            c = COLOUR[name]
            for n, v in zip(maps, draws):
                ax.plot([n] * len(v), v, MARK[name], ms=4, color=c, alpha=0.4, mew=0)
            label = {"simple": f"simple method ({short})", "from scratch": "same network, not pretrained"}.get(name, name)
            ax.plot(maps, [v.mean() for v in draws], "-", marker=MARK[name], color=c, lw=2, ms=7, mec="w", mew=1, label=label)
        ax.set_xscale("log")
        ax.set_xticks(maps, [str(n) for n in maps])
        ax.minorticks_off()
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("labelled maps", color=INK)
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SOFT, labelcolor=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c2c2c2")
        ax.legend(fontsize=8, frameon=False, labelcolor=INK)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def scene(path: Path, z, west: float = 95, east: float = 160, south: float = -5, north: float = 45):
    """Two questions on one instant: the truth, the model, the best linear reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lo, la = np.meshgrid(np.linspace(west, east, 520), np.linspace(south, north, 400))

    def at(m):
        level = round(np.log(len(m) / 12) / np.log(4))
        return m[grid.lonlat_to_cell(lo.ravel(), la.ravel(), level)].reshape(lo.shape)
    speed = {k: np.hypot(z[f"{k}/u10"], z[f"{k}/v10"]) for k in ("truth", "no wind, model", "no wind, linear")}
    inside = (grid.lonlat(6)[0] > 105) & (grid.lonlat(6)[0] < 125) & (np.abs(grid.lonlat(6)[1] - 18) < 8)
    storm = int(np.argmin(np.where(inside, z["truth/msl"], np.inf)))
    n = len(z["truth/msl"]) // N_WINDOWS                             # the hole is the window whose centre holds the storm
    hole = np.arange(len(z["truth/msl"])) // n == storm // n

    def filled(k):
        return np.where(hole, z[f"{k}/tcwv"], z["truth/tcwv"])
    rows = (("Wind at 10 m", "m/s", dict(cmap="Blues", vmin=0, vmax=20), [speed[k] for k in speed],
             ("ERA5", "masked model, no wind given", "linear, no wind given")),
            ("Water vapour", "kg/m²", dict(cmap="Blues", vmin=10, vmax=70), [z["truth/tcwv"], filled("hole, model"), filled("hole, linear")],
             ("ERA5", "masked model, inside the hole", "linear, inside the hole")))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained", sharex=True, sharey=True)
    land = at(era5.constant("land", 6))
    for line, (what, unit, kw, maps, titles) in zip(axes, rows):
        for ax, m, title in zip(line, maps, titles):
            im = ax.pcolormesh(lo, la, at(m), rasterized=True, **kw)
            ax.contour(lo, la, land, [0.5], colors="0.35", linewidths=0.6)
            if what == "Water vapour":
                ax.contour(lo, la, at(hole.astype(float)), [0.5], colors="#f47230", linewidths=1.8)
            ax.set_title(title, fontsize=10, color=INK, loc="left")
            ax.set_aspect(1 / np.cos(np.radians((south + north) / 2)))
            ax.set_xticks(range(100, 161, 20), [f"{v}°E" for v in range(100, 161, 20)])
            ax.set_yticks(range(0, 41, 20), ["0°", "20°N", "40°N"])
            ax.tick_params(colors=SOFT, labelcolor=INK, labelsize=8)
        fig.colorbar(im, ax=line, shrink=0.85, label=f"{what} ({unit})")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/foundation")
    p.add_argument("--to", default="docs/figures")
    a = p.parse_args()
    out, to = Path(a.out), Path(a.to)
    res = numbers(out)
    (to / "foundation.json").write_text(json.dumps(res, indent=1) + "\n")
    few_labels(to / "foundation_few_labels.png", res)
    scene(to / "foundation_scene.png", np.load(out / "scene.npz"))


if __name__ == "__main__":
    main()
