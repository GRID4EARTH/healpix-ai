"""Figures 1 and 2 of the paper: the gauge convolution on HEALPix.

Fig. 1  A 3x3 kernel is defined once in the tangent plane at the North Pole (a), carried to
        every cell by R_tot = R_gauge(alpha) R_z(phi) R_y(theta) (b), and each transported
        stencil point is read by bilinear interpolation of the four nearest cells (c).
Fig. 2  The reference axis e0 (image of the stencil axis i) for the gauge types used in the
        paper (top), and the G = 4 rotations alpha_g = g pi / G of the kernel at one cell
        (bottom).

The geometry follows healpix-analyse (convol._build_rotation_matrices): the stencil axis i is
the x axis at the pole, j the y axis; R_y(theta) then R_z(phi) carry them to the local south
e_theta and east e_phi; the gauge angle alpha turns the stencil about the outward normal, from
e_theta towards e_phi (checked against healpix-analyse by check_frames.py).

    python gauge_figures.py --out ../figs        (numpy, matplotlib, healpy)
"""

import argparse
import os

import healpy as hp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "pdf.fonttype": 42,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})

# An arbitrary kernel with no symmetry, so that its orientation is visible: W[i + 1, j + 1].
W = np.array([[0.9, 0.5, -0.1],
              [0.6, 0.2, -0.5],
              [0.1, -0.4, -1.0]])
NORM = mpl.colors.Normalize(-1, 1)
CMAP = plt.get_cmap("PiYG_r")
C_I, C_J = "#1d4f91", "#d9730d"          # stencil axis i (= e0) and axis j
GRID = "#c9ced6"


# ----------------------------------------------------------------------------- geometry
def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def transport(theta, phi, alpha=0.0):
    """R_gauge(alpha) R_z(phi) R_y(theta) = R_z(phi) R_y(theta) R_z(alpha)."""
    return Rz(phi) @ Ry(theta) @ Rz(alpha)


def stencil_pole(a, k=3):
    """Unit vectors of the k x k stencil at the North Pole, spacing a (rad): v[i, j]."""
    h = k // 2
    ii, jj = np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1), indexing="ij")
    dth, dph = np.hypot(ii, jj) * a, np.arctan2(jj, ii)
    return np.stack([np.sin(dth) * np.cos(dph), np.sin(dth) * np.sin(dph), np.cos(dth)], -1)


def local_frame(theta, phi):
    e_th = np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)], -1)
    e_ph = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], -1)
    return e_th, e_ph


def gauge_alpha(theta, phi, gauge, ref=(1.0, 0.0, 0.0)):
    """Gauge angle from e_theta towards e_phi (as reconstruct.gauge_alpha)."""
    phi = np.mod(phi, 2 * np.pi)
    if gauge == "phi":
        return np.zeros_like(theta)
    if gauge == "cosmo":
        return np.where(theta > np.pi / 2, phi, -phi)
    e_th, e_ph = local_frame(theta, phi)
    r = np.asarray(ref, float)
    return np.arctan2(e_ph @ r, e_th @ r)


def vec(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


# ----------------------------------------------------------------------------- projections
class Ortho:
    """Orthographic view of the globe from (lat0, lon0): x east, y north, d > 0 visible."""

    def __init__(self, lat0, lon0):
        self.c = vec(lat0, lon0)
        lo = np.radians(lon0)
        self.e = np.array([-np.sin(lo), np.cos(lo), 0.0])
        self.n = np.cross(self.c, self.e)

    def __call__(self, v):
        v = np.asarray(v)
        return v @ self.e, v @ self.n, v @ self.c

    def line(self, ax, pts, **kw):
        x, y, d = self(pts)
        x, y = np.where(d > 0, x, np.nan), np.where(d > 0, y, np.nan)
        ax.plot(x, y, **kw)

    def frame(self, ax, step=30):
        ax.add_patch(Circle((0, 0), 1, fc="#f5f7fa", ec="#7d8590", lw=0.8, zorder=0))
        t = np.linspace(0, 2 * np.pi, 361)
        for lat in range(-60, 90, step):
            self.line(ax, np.array([vec(lat, np.degrees(u)) for u in t]), color=GRID, lw=0.5, zorder=1)
        s = np.linspace(-90, 90, 181)
        for lon in range(-180, 180, step):
            self.line(ax, np.array([vec(u, lon) for u in s]), color=GRID, lw=0.5, zorder=1)
        ax.set_xlim(-1.04, 1.04)
        ax.set_ylim(-1.04, 1.04)
        ax.set_aspect("equal")
        ax.axis("off")


def mollweide(lat, lon, lon0=0.0):
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    lam = np.angle(np.exp(1j * (lon - np.radians(lon0))))
    t = lat.copy()
    for _ in range(30):
        den = 2 + 2 * np.cos(2 * t)
        t = t - np.where(den > 1e-9, (2 * t + np.sin(2 * t) - np.pi * np.sin(lat)) / np.where(den > 1e-9, den, 1), 0)
    return 2 * np.sqrt(2) / np.pi * lam * np.cos(t), np.sqrt(2) * np.sin(t)


def moll_frame(ax, lon0, step=30):
    t = np.linspace(-90, 90, 181)
    for lon in np.arange(-180, 181, step):
        x, y = mollweide(t, np.full_like(t, lon0 + lon + 1e-6 if abs(lon) == 180 else lon0 + lon), lon0)
        if abs(lon) == 180:
            x = np.sign(lon) * np.abs(x)
        ax.plot(x, y, color=GRID if abs(lon) < 180 else "#7d8590", lw=0.5 if abs(lon) < 180 else 0.8, zorder=1)
    u = np.linspace(-179.999, 179.999, 361) + lon0
    for lat in range(-60, 61, step):
        x, y = mollweide(np.full_like(u, lat), u, lon0)
        ax.plot(x, y, color=GRID, lw=0.5, zorder=1)
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-1.48, 1.48)
    ax.set_aspect("equal")
    ax.axis("off")


# ----------------------------------------------------------------------------- drawing helpers
def arrow(ax, p0, p1, color, lw=1.2, head=6, z=5):
    ax.annotate("", xy=p1, xytext=p0, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=head, shrinkA=0, shrinkB=0))


def draw_tangent_stencil(ax, alpha=0.0, s=1.0, label=True, cell=0.82):
    """The kernel in a local map view (east right, north up) at gauge angle alpha."""
    ui = np.array([np.sin(alpha), -np.cos(alpha)])        # image of axis i: cos a e_theta + sin a e_phi
    uj = np.array([np.cos(alpha), np.sin(alpha)])         # image of axis j
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            c = s * (i * ui + j * uj)
            sq = cell * s / 2 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            corners = c + sq[:, :1] * ui + sq[:, 1:] * uj
            ax.add_patch(Polygon(corners, fc=CMAP(NORM(W[i + 1, j + 1])), ec="white", lw=1.0, zorder=2))
    arrow(ax, (0, 0), 1.55 * s * ui, C_I, lw=1.4, head=8)
    arrow(ax, (0, 0), 1.55 * s * uj, C_J, lw=1.4, head=8)
    if label:
        ax.text(*(1.85 * s * ui), r"$i$", color=C_I, ha="center", va="center", fontsize=9)
        ax.text(*(1.85 * s * uj), r"$j$", color=C_J, ha="center", va="center", fontsize=9)


def draw_globe_stencil(ax, P, R, a, ms=11):
    v = stencil_pole(a) @ R.T                               # [3, 3, 3] transported stencil
    x, y, d = P(v.reshape(-1, 3))
    if P(R[:, 2])[2] < 0.1:
        return
    X, Y = x.reshape(3, 3), y.reshape(3, 3)
    for k in range(3):
        ax.plot(X[k], Y[k], color="#8a929c", lw=0.4, zorder=3)
        ax.plot(X[:, k], Y[:, k], color="#8a929c", lw=0.4, zorder=3)
    ax.scatter(x, y, s=ms, c=W.reshape(-1), cmap=CMAP, norm=NORM, ec="k", lw=0.3, zorder=4)
    c = P(R[:, 2])[:2]
    for axis, col in ((0, C_I), (1, C_J)):
        tip = np.cos(1.9 * a) * R[:, 2] + np.sin(1.9 * a) * R[:, axis]
        arrow(ax, c, P(tip)[:2], col, lw=1.0, head=5, z=5)


# ----------------------------------------------------------------------------- Figure 1
def figure1(out):
    fig = plt.figure(figsize=(7.1, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.1], wspace=0.08, left=0.01, right=0.99, top=0.84, bottom=0.03)

    # (a) the kernel at the North Pole, drawn as in (c): i down, j to the right
    ax = fig.add_subplot(gs[0])
    ax.set_title("(a) A $3\\times3$ kernel, defined\nonce at the North Pole")
    draw_tangent_stencil(ax, alpha=0.0, s=1.0, label=False, cell=0.9)
    ax.text(0.15, -1.95, r"$i$ (towards lon 0°)", color=C_I, ha="left", va="center", fontsize=7)
    ax.text(1.7, 0.22, r"$j$ (towards" + "\nlon 90°E)", color=C_J, ha="left", va="bottom", fontsize=7)
    ax.set_xlim(-1.75, 2.75)
    ax.set_ylim(-2.35, 1.95)
    ax.set_aspect("equal")
    ax.axis("off")
    cax = ax.inset_axes([0.08, 0.93, 0.5, 0.035])
    cb = fig.colorbar(mpl.cm.ScalarMappable(NORM, CMAP), cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    ax.text(0.62, 0.945, "learned weight $W_{ij}$", transform=ax.transAxes, fontsize=6.5, va="center")

    # (b) transport on the sphere
    ax = fig.add_subplot(gs[1])
    ax.set_title("(b) Carried to every cell by\n" + r"$R_{\rm tot}=R_{\rm gauge}(\alpha)\,R_z(\phi)\,R_y(\theta)$",
                 pad=10)
    P = Ortho(28, -35)
    P.frame(ax)
    a = np.radians(7.5)                                      # stencil enlarged for visibility
    sites = [(52, -85), (52, -10), (15, -65), (15, 0), (-25, -50), (-25, 10)]
    for lat, lon in sites:                                   # meridian path from the pole
        t = np.linspace(90, lat + 9, 60)
        P.line(ax, np.array([vec(u, lon) for u in t]), color="#9aa3ad", lw=0.7, ls=(0, (2, 2)), zorder=2)
    draw_globe_stencil(ax, P, np.eye(3), a, ms=14)
    for lat, lon in sites:
        draw_globe_stencil(ax, P, transport(np.radians(90 - lat), np.radians(lon), 0.0), a)
    x, y, _ = P(vec(90, 0))
    ax.annotate("North Pole", xy=(x - 0.1, y + 0.02), xytext=(x - 0.62, y + 0.17), fontsize=7,
                arrowprops=dict(arrowstyle="-", color="#555", lw=0.6))

    # (c) bilinear interpolation of the stencil points on the HEALPix cells
    ax = fig.add_subplot(gs[2])
    ax.set_title("(c) Each stencil point is read by\nbilinear interpolation of four cells")
    nside = 8
    a = np.sqrt(4 * np.pi / (12 * nside ** 2))
    th0, ph0 = hp.pix2ang(nside, hp.ang2pix(nside, np.radians(90 - 33), np.radians(-30)))
    R = transport(th0, ph0, 0.0)
    c = R[:, 2]
    e_th, e_ph = local_frame(th0, ph0)

    def proj(v):                                             # gnomonic, east right, north up, degrees
        v = np.atleast_2d(v)
        return np.degrees(np.c_[v @ e_ph, -(v @ e_th)] / (v @ c)[:, None])

    pix = hp.query_disc(nside, c, 3.2 * a)
    for p in pix:
        b = proj(hp.boundaries(nside, p, step=8).T)
        ax.add_patch(Polygon(b, closed=True, fc="none", ec="#aab2bc", lw=0.6, zorder=1))
    cen = proj(np.array(hp.pix2vec(nside, pix)).T)
    ax.scatter(cen[:, 0], cen[:, 1], s=7, c="#7d8590", zorder=2)
    st = stencil_pole(a) @ R.T
    xy = proj(st.reshape(-1, 3))
    # The four cells of one stencil point (healpy / healpix-analyse bilinear scheme: two cells on
    # the ring above the point and two on the ring below, weights from the position between them).
    k = 0
    thk, phk = hp.vec2ang(st.reshape(-1, 3)[k])
    nb, w = hp.get_interp_weights(nside, thk, phk)
    nb, w = nb.ravel(), np.ravel(w)
    for p, wq in zip(nb, w):
        b = proj(hp.boundaries(nside, p, step=8).T)
        ax.add_patch(Polygon(b, closed=True, fc="#9ab8de", alpha=0.25 + 0.6 * float(wq), ec="#1d4f91",
                             lw=0.9, zorder=1.5))
    for tr in np.unique(np.round(hp.pix2ang(nside, nb)[0], 12)):     # the two rings
        u = ph0 + np.radians(np.linspace(-20, 20, 81))
        ring = proj(np.stack([np.sin(tr) * np.cos(u), np.sin(tr) * np.sin(u), np.full_like(u, np.cos(tr))], -1))
        ax.plot(ring[:, 0], ring[:, 1], color="#1d4f91", lw=0.6, ls=(0, (3, 2)), zorder=1.6)
    nxy = proj(np.array(hp.pix2vec(nside, nb)).T)
    for q in range(4):
        ax.plot([xy[k, 0], nxy[q, 0]], [xy[k, 1], nxy[q, 1]], color="#1d4f91", lw=0.8, zorder=3)
        ax.text(nxy[q, 0], nxy[q, 1] - 0.09 * np.degrees(a), "%.2f" % w[q], fontsize=6, ha="center",
                va="top", color="#1d4f91", zorder=6)
    ax.scatter(nxy[:, 0], nxy[:, 1], s=10, c="#1d4f91", zorder=5)
    X, Y = xy[:, 0].reshape(3, 3), xy[:, 1].reshape(3, 3)
    for k in range(3):
        ax.plot(X[k], Y[k], color="#8a929c", lw=0.5, zorder=3)
        ax.plot(X[:, k], Y[:, k], color="#8a929c", lw=0.5, zorder=3)
    ax.scatter(xy[:, 0], xy[:, 1], s=34, c=W.reshape(-1), cmap=CMAP, norm=NORM, ec="k", lw=0.5, zorder=4)
    d = np.degrees(a)
    arrow(ax, (0, 0), (0, -1.75 * d), C_I, lw=1.3, head=7)
    arrow(ax, (0, 0), (1.75 * d, 0), C_J, lw=1.3, head=7)
    ax.text(0.25 * d, -1.95 * d, r"$i$ (south)", color=C_I, fontsize=7, va="top")
    ax.text(1.85 * d, 0.15 * d, r"$j$ (east)", color=C_J, fontsize=7)
    ax.text(0, 2.75 * d, "shaded: the 4 cells read for one point\n"
            "(2 per neighbouring ring); numbers = weights",
            fontsize=6.5, ha="center", color="#444")
    ax.set_xlim(-2.9 * d, 2.9 * d)
    ax.set_ylim(-2.6 * d, 3.3 * d)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- Figure 2
GAUGES = [("phi (used in the paper)", "phi", None, r"$i$ along the local south, $j$ along the local east"),
          ("phi turned by 180°", "projected_ref", (0.0, 0.0, 1.0), r"$i$ towards the North Pole: a constant rotation"),
          ("cosmo", "cosmo", None, r"angle to the south $\mp\phi$: discontinuous at the equator"),
          ("projected_ref", "projected_ref", (1.0, 0.0, 0.0), r"$i$ towards (0°, 0°): singular there and at (180°, 0°)")]


def figure2(out, lon0=90.0, nside=3):
    fig = plt.figure(figsize=(7.1, 5.0))
    top = fig.add_gridspec(2, 2, left=0.01, right=0.99, top=0.95, bottom=0.37, hspace=0.30, wspace=0.04)
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    e_th, e_ph = local_frame(th, ph)
    v = np.stack(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))), -1)
    x, y = mollweide(90 - np.degrees(th), np.degrees(ph), lon0)
    for n, (name, g, ref, txt) in enumerate(GAUGES):
        ax = fig.add_subplot(top[n // 2, n % 2])
        ax.set_title("(%s) %s" % ("abcd"[n], name), loc="left")
        moll_frame(ax, lon0)
        al = gauge_alpha(th, ph, g, (1.0, 0.0, 0.0) if ref is None else ref)
        ui = np.cos(al)[:, None] * e_th + np.sin(al)[:, None] * e_ph
        uj = -np.sin(al)[:, None] * e_th + np.cos(al)[:, None] * e_ph
        for u, col, L, hw in ((ui, C_I, 0.17, 3.2), (uj, C_J, 0.09, 0.0)):
            p2 = v + 2e-3 * u
            p2 /= np.linalg.norm(p2, axis=1, keepdims=True)
            x2, y2 = mollweide(np.degrees(np.arcsin(p2[:, 2])), np.degrees(np.arctan2(p2[:, 1], p2[:, 0])), lon0)
            dx, dy = x2 - x, y2 - y
            nrm = np.hypot(dx, dy)
            ok = (nrm > 0) & (nrm < 0.1)
            ax.quiver(x[ok], y[ok], (dx / nrm * L)[ok], (dy / nrm * L)[ok], color=col, angles="xy",
                      scale_units="xy", scale=1, width=0.0045, headwidth=hw, headlength=hw * 1.2,
                      headaxislength=hw * 1.1, pivot="tail", zorder=4)
        if g == "cosmo":
            u = np.linspace(-179.9, 179.9, 200) + lon0
            ax.plot(*mollweide(np.zeros_like(u), u, lon0), color="#b3261e", lw=1.3, ls=(0, (4, 2)), zorder=3)
        if ref is not None and ref[2] == 0:
            for lo in (0, 180):
                ax.plot(*mollweide(0, lo, lon0), marker="*", ms=9, mfc="#b3261e", mec="white", mew=0.5, zorder=5)
        ax.text(0, -1.6, txt, ha="center", va="top", fontsize=6.8, color="#333")

    bot = fig.add_gridspec(1, 5, left=0.02, right=0.98, top=0.235, bottom=0.0, wspace=0.15,
                           width_ratios=[1, 1, 1, 1, 1.25])
    for g in range(4):
        ax = fig.add_subplot(bot[g])
        draw_tangent_stencil(ax, alpha=g * np.pi / 4, s=0.9)
        ax.set_title(r"$\alpha_%d=%d°$" % (g, 45 * g), fontsize=8)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.0, 2.0)
        ax.set_aspect("equal")
        ax.axis("off")
    ax = fig.add_subplot(bot[4])
    ax.axis("off")
    ax.text(0.0, 0.55, "(e) $G=4$ gauges at one cell\n(east right, north up):\nthe same kernel laid along\n"
            r"$\alpha_g=g\pi/G$; the $G$ responses" + "\nare stacked as channels",
            transform=ax.transAxes, fontsize=7.2, va="center")
    fig.text(0.5, 0.285, "Arrow: stencil axis $i$ (reference direction $e_0$); tick: axis $j$; "
             "at the centres of the nside %d cells" % nside, ha="center", fontsize=7, color="#333")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="figs")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    figure1(os.path.join(a.out, "fig1_gauge_transport"))
    figure2(os.path.join(a.out, "fig2_gauge_types"))
