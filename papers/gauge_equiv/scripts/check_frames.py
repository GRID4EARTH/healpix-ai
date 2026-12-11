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
