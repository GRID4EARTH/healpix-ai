"""Maps of the Gauge_Equiv paper (independent test 2016-2025): per-cell test variance,
R2 of the per-pixel regression and of the best gauge network, and the MSE difference
gauge minus planar at equal parameters (N=16, 50 k). Uses runs_indep/*_pred_test.npy."""
import os, sys
import numpy as np
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv0 = list(sys.argv)
sys.argv = [sys.argv[0]]
import egu_indep as E

D = E.load_indep()
xs, ys, ms = D["test"]
m = D["mask"] > 0
inv = D["inv"]
T = ys.shape[0]
truth = np.stack([inv(ys[t, 0, m]) for t in range(T)])


def err(name):
    out = []
    for s in (0, 1, 2):
        f = os.path.join("runs_indep", "%s_s%d_pred_test.npy" % (name, s))
        if os.path.exists(f):
            P = np.load(f).astype(np.float32)
            pr = np.stack([inv(P[t, m]) for t in range(T)])
            out.append(((pr - truth) ** 2).mean(0))
    print(name, len(out), flush=True)
    return np.mean(out, 0)


var = (truth ** 2).mean(0)  # MSE of the zero-anomaly prediction, as in the global R2
e_pix, e_g1, e_flat = err("pix"), err("heal_G1_N16"), err("flat_N16")
npix = m.size


def full(v):
    o = np.full(npix, hp.UNSEEN)
    o[m] = v
    return o


os.makedirs("figs", exist_ok=True)
np.savez_compressed("figs/maps_indep.npz", var=var, e_pix=e_pix, e_g1=e_g1, e_flat=e_flat, mask=m)
os.makedirs("figs", exist_ok=True)
fig = plt.figure(figsize=(11, 7.4))
panels = [
    (full(var), "(a) Mean square test anomaly (K$^2$)", "viridis", 0, 2.0, "%.1f"),
    (full(1 - e_pix / var), "(b) $R^2$, per-pixel regression", "RdBu_r", -0.6, 0.6, "%.1f"),
    (full(1 - e_g1 / var), "(c) $R^2$, gauge $G=1$, $N=16$", "RdBu_r", -0.6, 0.6, "%.1f"),
    (full(e_g1 - e_flat), "(d) MSE gauge minus planar, $N=16$ (K$^2$)", "RdBu_r", -0.15, 0.15, "%.2f"),
]
for i, (mp, title, cmap, lo, hi, fmt) in enumerate(panels):
    hp.mollview(mp, nest=True, fig=fig.number, sub=(2, 2, i + 1), title=title, cmap=cmap,
                min=lo, max=hi, badcolor="#d9d9d9", cbar=True, format=fmt,
                margins=(0.01, 0.05, 0.01, 0.06))
fig.savefig("figs/fig5_maps_indep.pdf", bbox_inches="tight")
fig.savefig("figs/fig5_maps_indep.png", dpi=110, bbox_inches="tight")
for nm, e in (("pix", e_pix), ("g1", e_g1), ("flat", e_flat)):
    print(nm, "global R2 %.3f" % (1 - e.mean() / var.mean()), flush=True)
lat = 90 - np.degrees(hp.pix2ang(32, np.arange(npix), nest=True)[0])[m]
for band, sel in (("|lat|<10", np.abs(lat) < 10), ("10-30", (np.abs(lat) >= 10) & (np.abs(lat) < 30)),
                  ("30-60", (np.abs(lat) >= 30) & (np.abs(lat) < 60)), (">60", np.abs(lat) >= 60)):
    print("band %s n %d var %.3f R2 pix %.3f g1 %.3f flat %.3f" % (
        band, sel.sum(), var[sel].mean(), 1 - e_pix[sel].mean() / var[sel].mean(),
        1 - e_g1[sel].mean() / var[sel].mean(), 1 - e_flat[sel].mean() / var[sel].mean()), flush=True)
print("MAPS_DONE", flush=True)
