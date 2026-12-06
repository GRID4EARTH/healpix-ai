"""Pareto figure of the Gauge_Equiv paper: test MSE (2016-2025) versus trainable parameters.

    python pareto_indep.py pareto_indep_agg.txt out.pdf

Input: one line per configuration, `spec params nseeds mean min max ...` (K^2),
aggregated over seeds from runs_indep/*.json on Pangeo.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAR_TEST = 0.740  # K^2, anomaly variance of the test years (R^2 = 1 - MSE / VAR_TEST)

# Fixed categorical order (reference palette, light mode); markers as secondary encoding.
FAMILIES = [
    ("heal:G1", "Gauge $G=1$", "#2a78d6", "o"),
    ("heal:G2", "Gauge $G=2$", "#6250d6", "D"),
    ("heal:G4", "Gauge $G=4$", "#1baf7a", "s"),
    ("flat", "Planar", "#eb6834", "^"),
    ("gcn", "GCN", "#eda100", "v"),
    ("gat", "GAT", "#e87ba4", "P"),
]
REFS = [  # single configurations, drawn as open markers
    ("hai:A", "HEALPix AE (16–128)", "#2a78d6", "*"),
    ("hai:B", "HEALPix AE (8–32)", "#2a78d6", "X"),
    ("hflat:egucfg", "Planar AE (tuned)", "#eb6834", "*"),
    ("hgnn:egucfg", "Oriented GNN", "#008300", "*"),
    ("pix", "Per-pixel", "#555555", "x"),
]


def load(path):
    rows = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        rows[f[0]] = dict(p=int(f[1]), n=int(f[2]), m=float(f[3]), lo=float(f[4]), hi=float(f[5]))
    return rows


def main(src, out):
    R = load(src)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for key, label, col, mk in FAMILIES:
        pts = sorted((r["p"], r["m"], r["lo"], r["hi"]) for k, r in R.items()
                     if k.startswith(key + ":N"))
        if not pts:
            continue
        p, m, lo, hi = zip(*pts)
        ax.plot(p, m, "-", color=col, lw=1.6, marker=mk, ms=6, label=label,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.vlines(p, lo, hi, color=col, lw=1.2, alpha=0.7, zorder=2)
    for key, label, col, mk in REFS:
        if key not in R:
            continue
        r = R[key]
        ax.vlines(r["p"], r["lo"], r["hi"], color=col, lw=1.2, alpha=0.7)
        ax.plot(r["p"], r["m"], mk, color=col, ms=11 if mk == "*" else 8, mfc="white",
                mew=1.4, label=label, zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel(r"Test MSE 2016–2025 (K$^2$)")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + ".png", dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
