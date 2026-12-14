"""Check reconstruct.gauge_alpha against healpix_analyse._build_rotation_matrices (G = 1)."""
import healpy as hp
import numpy as np
import torch
from healpix_analyse.convol import _build_rotation_matrices

import reconstruct as E

nside = 32
th, ph = hp.pix2ang(nside, np.arange(12 * nside ** 2), nest=True)
e_th = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], 1)
e_ph = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], 1)
for g, ref in (("cosmo", None), ("projected_ref", [1.0, 0.0, 0.0]), ("pref0_90", [0.0, 0.0, 1.0])):
    gt = "projected_ref" if g.startswith("pref") else g
    R = _build_rotation_matrices(th, ph, 1, gt, "cpu", torch.float64, ref_direction=ref).numpy()[:, 0]
    a0 = R[:, :, 0]                                     # image of the stencil x axis (south at alpha = 0)
    al = np.arctan2((a0 * e_ph).sum(1), (a0 * e_th).sum(1))
    d = np.angle(np.exp(1j * (al - E.gauge_alpha(nside, g))))
    ok = np.isfinite(d)
    print(g, "max |diff| %.2e rad" % np.abs(d[ok]).max(), "nan", (~ok).sum())

# frames built by turning phi (unet_ha._turned_phi): rot<deg>, lat<deg>
import healpix_analyse.convol as C
from unet_ha import SharedGaugeConv, _turned_phi

for g, f in (("rot45", lambda t, p: np.full_like(t, np.pi / 4)), ("rot180", lambda t, p: np.full_like(t, np.pi)),
             ("lat90", lambda t, p: np.pi / 2 * np.cos(t))):
    with _turned_phi(f):
        R = C._build_rotation_matrices(th, ph, 1, "phi", "cpu", torch.float64).numpy()[:, 0]
    a0 = R[:, :, 0]
    al = np.arctan2((a0 * e_ph).sum(1), (a0 * e_th).sum(1))
    d = np.angle(np.exp(1j * (al - E.gauge_alpha(nside, g))))
    print(g, "max |diff| %.2e rad" % np.abs(d).max())
torch.manual_seed(0)
convs = {g: SharedGaugeConv(3, 2, 2, 3, 1, g, "cpu") for g in ("phi", "rot0", "rot45", "rot180", "pref0_90")}
x = torch.randn(1, 2, 12 * 8 ** 2)
y = {}
for g, c in convs.items():
    c.weight.data.copy_(convs["phi"].weight.data)          # same kernel, the frame alone differs
    y[g] = c(x).detach()
rel = lambda a, b: float((y[a] - y[b]).abs().max() / y[b].abs().max())
print("output differences, same kernel: rot0/phi %.1e  rot45/phi %.1e  rot180/pref0_90 %.1e" % (
    rel("rot0", "phi"), rel("rot45", "phi"), rel("rot180", "pref0_90")))
assert rel("rot0", "phi") < 1e-4 and rel("rot180", "pref0_90") < 1e-4 and rel("rot45", "phi") > 0.1