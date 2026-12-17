"""Frame figure of the Gauge_Equiv paper: skill on the fluctuations versus the turn of the frame,
and skill by latitude band (eight-seed repeat, group m8) for the phi frame, the frame turned by 90 cos(colatitude) and the planar network.

    python frames_figure.py review_scores.json fig6_frames.pdf
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, PURPLE, ORANGE, GREY = "#2a78d6", "#6250d6", "#eb6834", "#555555"


def main(src, out):
    g = json.load(open(src))
    m = g["groups"]["main"]
    bands = g["bands"].get("m8", g["bands"]["main"])  # eight seeds when the repeat of the frame test is scored

    def pt(k):
        s = m[k]
        return s["r2_fluct"], s["r2_fluct_min"], s["r2_fluct_max"]

    const = [(0, "heal_G1_N16")] + [(a, "heal_G1_N16_rot%d" % a) for a in (15, 30, 45, 90)]
    lat = [(0, "heal_G1_N16")] + [(a, "heal_G1_N16_lat%d" % a) for a in (45, 90, 180)]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for rows, label, col, mk in ((const, r"Constant turn $\beta$", BLUE, "o"),
                                 (lat, r"Turn $\beta=A\cos\theta$", PURPLE, "s")):
        x = [a for a, _ in rows]
        v = [pt(k) for _, k in rows]
        y = [a[0] for a in v]
        ax.plot(x, y, "-", color=col, lw=1.6, marker=mk, ms=6, label=label,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.vlines(x, [a[1] for a in v], [a[2] for a in v], color=col, lw=1.2, alpha=0.7, zorder=2)
    yp = m["flat_N16"]["r2_fluct"]
    ax.axhline(yp, color=GREY, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(182, yp - 0.0012, "Planar network %.3f" % yp, ha="right", va="top", fontsize=8, color=GREY)
    ax.set_xticks([0, 15, 30, 45, 90, 180])
    ax.set_xlim(-6, 186)
    ax.set_xlabel(r"Angle $\beta$ or amplitude $A$ (degrees)")
    ax.set_ylabel(r"$R^2_{\mathrm{f}}$ on 2016–2025")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title("(a) Turning the east–north frame", fontsize=10, loc="left")

    names = [("heal_G1_N16", r"East–north frame", BLUE), ("heal_G1_N16_lat90", r"Turned by $90^\circ\cos\theta$", PURPLE),
             ("flat_N16", "Planar network", ORANGE)]
    order = ["|lat|<10", "10-30", "30-60", ">60"]
    labels = [r"$<10^\circ$", r"$10$–$30^\circ$", r"$30$–$60^\circ$", r"$>60^\circ$"]
    w = 0.26
    for i, (k, lab, col) in enumerate(names):
        xs = [j + (i - 1) * w for j in range(len(order))]
        vals = [bands[k][b] for b in order]
        bx.bar(xs, [v[0] for v in vals], width=w * 0.92, color=col, label=lab, zorder=3)
        bx.vlines(xs, [v[1] for v in vals], [v[2] for v in vals], color="#222222", lw=0.9, zorder=4)
    bx.set_xticks(range(len(order)))
    bx.set_xticklabels(labels)
    bx.set_xlabel("Latitude band")
    bx.set_ylabel(r"Skill $S_0$ pooled over the band")
    bx.axhline(0, color="#222222", lw=0.8)
    bx.legend(fontsize=8, frameon=False, loc="upper right")
    bx.set_title("(b) Skill by latitude band, eight seeds", fontsize=10, loc="left")
    for a in (ax, bx):
        a.grid(True, axis="y", color="#dddddd", lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + ".png", dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
