"""Checks the rotations of the wind vector of reconstruct.py on the mirrored input grids.

The input grids store phi = -longitude (data_prep), so at a grid cell of colatitude theta and
azimuth phi lies the Earth point (theta, longitude = -phi), and u10, v10 are the eastward and
northward components of the wind there. A known wind is built, the solid-body rotation of the
Earth about an arbitrary axis, W(x) = k x x, and stored that way. Then:

* wind_in_frame must return the components of the wind along -j and -i, the images of east and
  north by the turn alpha of the kernel frame (i = e_theta, j = e_phi turned by alpha);
* rotate_fields must return the east and north components of the rotated physics, the wind
  carried by the grid rotation R: G_R(y) = R G(R^T y), with G the wind as a vector on the grid.

* synthetic_target(., "curl") must return minus the relative vorticity of that wind, which is
  2 k.x on the unit sphere (the wind has no divergence), up to the normalization by its standard
  deviation. The axis k is tilted, so that both wind components and both signs matter.

All are compared with MIRROR = True (the fix) and MIRROR = False (the code before the fix).

    python check_wind_mirror.py      (numpy, healpy; torch is not needed)
"""
import sys
import types

import healpy as hp
import numpy as np

if "torch" not in sys.modules:                                 # reconstruct imports torch at top
    try:
        import torch                                            # noqa: F401
    except ImportError:
        _t = types.ModuleType("torch")
        _t.Tensor = type("Tensor", (), {})
        sys.modules["torch"] = _t
sys.argv = sys.argv[:1]
import reconstruct as E                                         # noqa: E402

NSIDE = 32
K = 12 * NSIDE ** 2
pix = np.arange(K)
th, ph = hp.pix2ang(NSIDE, pix, nest=True)
k = np.array([0.3, -0.5, 0.81])
M = np.diag([1.0, -1.0, 1.0])                                   # grid <-> Earth (phi -> -phi)


def basis(th, ph):
    e_th = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], 1)
    e_ph = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], 1)
    x = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    return x, e_th, e_ph


x, e_th, e_ph = basis(th, ph)
xE, eE_th, eE_ph = basis(th, -ph)                               # the Earth point of each cell
W = np.cross(k, xE)
u, v = (W * eE_ph).sum(1), -(W * eE_th).sum(1)                  # east, north on the Earth
G = W @ M                                                       # the wind as a vector on the grid
a = np.zeros((1, 7, K), np.float32)
a[0, 0], a[0, 2] = u, v


def rel(p, q):
    return float(np.sqrt(np.mean((p - q) ** 2) / np.mean(q ** 2)))


assert rel((G * -e_ph).sum(1), u) < 1e-12 and rel((G * -e_th).sum(1), v) < 1e-12

for gauge in ("cosmo", "projected_ref", "rot30", "lat90"):
    al = E.gauge_alpha(NSIDE, gauge)
    c, s = np.cos(al)[:, None], np.sin(al)[:, None]
    i, j = c * e_th + s * e_ph, -s * e_th + c * e_ph
    want_u, want_v = (G * -j).sum(1), (G * -i).sum(1)
    for mirror in (True, False):
        E.MIRROR = mirror
        b = E.wind_in_frame(a.copy(), gauge)
        print("wind_in_frame %-14s MIRROR=%-5s rel. error u %.1e v %.1e" % (
            gauge, mirror, rel(b[0, 0], want_u), rel(b[0, 2], want_v)))

R = E.ROT
src = hp.vec2pix(NSIDE, *(x @ R).T, nest=True)                  # R^T y, as rotate_fields
GR = G[src] @ R.T                                               # R G(R^T y), nearest cell
want_u, want_v = (GR * -e_ph).sum(1), (GR * -e_th).sum(1)
for mirror in (True, False):
    E.MIRROR = mirror
    b = E.rotate_fields(a.copy())
    back = E.rotate_fields(b.copy(), R.T)
    print("rotate_fields MIRROR=%-5s rel. error u %.1e v %.1e (round trip u %.1e)" % (
        mirror, rel(b[0, 0], want_u), rel(b[0, 2], want_v), rel(back[0, 0], u)))

zeta = 2.0 * xE @ k                                             # relative vorticity of k x x
want = -zeta / zeta.std()
for kind, mirror in (("curl", True), ("curl", False), ("shear", True)):
    E.MIRROR = mirror
    y = E.synthetic_target(a.copy(), kind)[0].astype(np.float64)
    print("synthetic_target %-5s MIRROR=%-5s correlation with -vorticity %+.4f rel. error %.1e" % (
        kind, mirror, np.corrcoef(y, want)[0, 1], rel(y, want)))
E.MIRROR = True
