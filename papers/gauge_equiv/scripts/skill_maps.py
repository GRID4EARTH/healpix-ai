"""Maps of the Gauge_Equiv paper (Fig. 4, independent test 2016-2025): per-cell mean square
test anomaly, skill S0 = 1 - MSE / mean square anomaly of the per-pixel regression and of the
local-frame network (G=1, N=16), and the MSE difference local-frame minus planar at equal
parameters (N=16, 50 k). Scored against the unclipped anomaly on the months scored by
reconstruct.scores, mean over the three seeds of the A100 reruns (runs/*_a100_pred_test.npy).
The band averages printed at the end are those of Table S2 of the supplemental material."""
import os
import sys

import healpy as hp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv0 = list(sys.argv)
sys.argv = [sys.argv[0]]
import reconstruct as E

TAG = "a100"
D = E.load_indep()
m = D["mask"] > 0
inv = D["inv"]
truth = D["raw"]["test"][1:][:, m].astype(np.float64)     # unclipped anomaly, K, scored months


def err(name):
    out = []
    for s in (0, 1, 2):
        f = os.path.join(E.HERE, "runs", "%s_s%d_%s_pred_test.npy" % (name, s, TAG))
        if os.path.exists(f):
            P = np.load(f).astype(np.float32)
            out.append(((inv(P[1:][:, m]).astype(np.float64) - truth) ** 2).mean(0))
    print(name, len(out), "seeds", flush=True)
    return np.mean(out, 0)


var = (truth ** 2).mean(0)  # MSE of the zero-anomaly prediction, reference of S0
e_pix, e_g1, e_flat = err("pix"), err("heal_G1_N16"), err("flat_N16")
npix = m.size


def full(v):
    o = np.full(npix, hp.UNSEEN)
    o[m] = v
    return o


os.makedirs("figs", exist_ok=True)
np.savez_compressed("figs/maps_indep.npz", var=var, e_pix=e_pix, e_g1=e_g1, e_flat=e_flat, mask=m)
fig = plt.figure(figsize=(11, 7.4))
panels = [
    (full(var), "(a) Mean square test anomaly (K$^2$)", "viridis", 0, 2.0, "%.1f"),
    (full(1 - e_pix / var), "(b) $S_0$, per-pixel regression", "RdBu_r", -0.6, 0.6, "%.1f"),
    (full(1 - e_g1 / var), "(c) $S_0$, local-frame $G=1$, $N=16$", "RdBu_r", -0.6, 0.6, "%.1f"),
    (full(e_g1 - e_flat), "(d) MSE local-frame minus planar, $N=16$ (K$^2$)", "RdBu_r", -0.15, 0.15, "%.2f"),
]
for i, (mp, title, cmap, lo, hi, fmt) in enumerate(panels):
    hp.mollview(mp, nest=True, fig=fig.number, sub=(2, 2, i + 1), title=title, cmap=cmap,
                min=lo, max=hi, badcolor="#d9d9d9", cbar=True, format=fmt,
                margins=(0.01, 0.05, 0.01, 0.06))
fig.savefig("figs/fig5_maps_indep.pdf", bbox_inches="tight")
fig.savefig("figs/fig5_maps_indep.png", dpi=110, bbox_inches="tight")
for nm, e in (("pix", e_pix), ("g1", e_g1), ("flat", e_flat)):
    print(nm, "global S0 %.3f" % (1 - e.mean() / var.mean()), flush=True)
lat = 90 - np.degrees(hp.pix2ang(E.NSIDE, np.arange(npix), nest=True)[0])[m]
for band, sel in (("|lat|<10", np.abs(lat) < 10), ("10-30", (np.abs(lat) >= 10) & (np.abs(lat) < 30)),
                  ("30-60", (np.abs(lat) >= 30) & (np.abs(lat) < 60)), (">60", np.abs(lat) >= 60)):
    print("band %s n %d var %.3f S0 pix %.3f g1 %.3f flat %.3f" % (
        band, sel.sum(), var[sel].mean(), 1 - e_pix[sel].mean() / var[sel].mean(),
        1 - e_g1[sel].mean() / var[sel].mean(), 1 - e_flat[sel].mean() / var[sel].mean()), flush=True)
print("MAPS_DONE", flush=True)
