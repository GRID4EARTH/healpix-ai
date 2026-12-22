"""Gauge_Equiv runner: reconstruct the monthly SST anomaly from the wind of the same month.

Data: <set>_heal_<nside>.npy (set = train, valid, test; ERA5 monthly means on HEALPix,
channels u10, u10^2, v10, v10^2, ..., SST last), train 1940-01..2005-01, valid
2006-01..2015-01, test 2016-01..2025-01.
* per (calendar month, channel, cell) quadratic trend in the year, fitted on the train
  years and removed;
* anamorphosis = empirical CDF of the train anomalies of each channel, applied to all
  sets; back-transform = its inverse;
* X = u10, u10^2, v10, v10^2 anomalies, cos and sin of the month, ocean mask; Y = SST;
* Adam (lr 2e-3, 1e-3 for gcn/gat), weight decay 1e-3, batch 8, gradient clipping 1,
  100 epochs, epoch with the lowest validation MSE kept, scores on the test years;
* score = MSE in K^2 on ocean cells, averaged per calendar month then over the 12 months.

* scores also written for the unclipped anomaly in K over the same 108 months (see scores()).

Controls: --nside, --iso-squares, --rotate, --rotate-roundtrip, --target curl|lap,
--train-years, --wind-frame cosmo|projected_ref|pref<lon>_<lat>, --trend quad|lin|none|global.
Model specs: heal:G<g>:N<n>[:k5|:maxpool|:l1|:cosmo|:projected_ref|:pref<lon>_<lat>|:rot<deg>|
:lat<deg>], flat:N<n>[:L<levels>], gcn:N<n>, gcns:N<n> (GCN with a separate weight for the cell),
gat:N<n>, mlp:N<n> and mlpc:N<n> (per-pixel MLP, without / with the cell coordinates), pix.
rot<deg>: the phi frame turned by a constant angle; lat<deg>: turned by <deg> * cos(colatitude),
lon<deg>: turned by <deg> * sin(colatitude) * cos(grid longitude), smooth and without singularity,
stp<deg>: turned by +<deg> north of the equator and -<deg> south of it (latitude only, discontinuous),
a frame that varies smoothly with latitude and is not aligned with the local east.

    python reconstruct.py --seeds 0 1 2 --runs heal:G1:N16 flat:N16 gcn:N16 gat:N16 pix
"""

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import curve_fit
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "runs")
Nconvert = 1000000


def idx_amp(x):
    return (Nconvert * (np.clip(x, -5.99999, 5.999999) + 6) / 12).astype("int64")


TREND = "quad"
NSIDE = 32          # --nside: input files <set>_heal_<nside>.npy
ISO = False         # --iso-squares: the RMS channels u~10, v~10 both replaced by their arithmetic mean
                    # (nearly, not exactly, rotation invariant; the exact invariant is u~10^2 + v~10^2)
ROTATE = False      # --rotate: the physics is rotated on the sphere (north pole -> lon 90, lat 0)
ROUNDTRIP = False   # --rotate-roundtrip: rotated and rotated back (resampling cost, no misalignment)
WIND_FRAME = ""     # --wind-frame: (u10, v10) expressed in the frame of that gauge type (needs ISO)
PHYSWIND = False    # --rotate-physwind: with --rotate, (u10, v10) keep their components along the east and
                    # north of the physics (plain remap), i.e. the wind in the frame aligned with the rotated physics
TARGET = "sst"      # --target: sst | curl (vorticity of the wind, up to its sign) | shear (the target of the
                    # runs tagged curl, before December 2026) | lap (Laplacian of u~10 + v~10)

# The input grids are a mirror image of the Earth: data_prep stores phi = -longitude (it reads the
# ERA5 column at 2 pi - phi), so the geographic east is -e_phi there, while north is still -e_theta.
# u10 is therefore the component of the wind along -e_phi. Every rotation of the wind vector below
# takes this into account (MIRROR); before the fix of December 2026 it assumed u10 along +e_phi,
# which turned the wind by the opposite angle (runs tagged rot and isowf; reruns rot2 and isowf2).
MIRROR = True

# rotation of the physics: R = rotation about the x axis by -90 deg, (0,0,1) -> (0,1,0)
ROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _frames(nside, pix):
    """unit vector, local east and local north of HEALPix (nest) cells"""
    import healpy as hp
    th, ph = hp.pix2ang(nside, pix, nest=True)
    n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    e = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], 1)
    nn = np.stack([-np.cos(th) * np.cos(ph), -np.cos(th) * np.sin(ph), np.sin(th)], 1)
    return n, e, nn


def gauge_alpha(nside, gauge):
    """Angle alpha of the kernel frame of healpix-analyse relative to the phi frame, per cell (nest).
    Same formulas as healpix_analyse.convol._build_rotation_matrices (G = 1): the frame is the
    (south, east) frame rotated by alpha about the outward normal."""
    import healpy as hp
    th, ph = hp.pix2ang(nside, np.arange(12 * nside ** 2), nest=True)
    if gauge == "phi":
        return np.zeros_like(th)
    if gauge == "cosmo":
        return np.where(th > np.pi / 2, ph, -ph)
    if gauge.startswith("rot"):
        return np.full_like(th, np.radians(float(gauge[3:])))
    if gauge.startswith("lat"):
        return np.radians(float(gauge[3:])) * np.cos(th)
    if gauge.startswith("lon"):
        return np.radians(float(gauge[3:])) * np.sin(th) * np.cos(ph)
    if gauge.startswith("stp"):
        return np.where(th <= np.pi / 2, 1.0, -1.0) * np.radians(float(gauge[3:]))
    lon, lat = 0.0, 0.0                                   # projected_ref default: r = (1, 0, 0)
    if gauge.startswith("pref"):
        lon, lat = (float(v) for v in gauge[4:].split("_"))
    assert gauge == "projected_ref" or gauge.startswith("pref"), gauge
    lo, la = np.radians(lon), np.radians(lat)
    r = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    e_th = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], 1)
    e_ph = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], 1)
    return np.arctan2(e_ph @ r, e_th @ r)


def wind_in_frame(a, gauge):
    """(u10, v10) (east, north) -> components along the rotated east and north of the kernel frame.
    The kernel frame is the (e_theta, e_phi) frame turned by alpha about the outward normal; with
    the mirrored grids (MIRROR) east = -e_phi, so the turn seen from (east, north) is -alpha."""
    K = a.shape[2]
    al = gauge_alpha(int(round((K / 12) ** 0.5)), gauge)
    if MIRROR:
        al = -al
    c, s = np.cos(al).astype(np.float32), np.sin(al).astype(np.float32)
    u, v = a[:, 0].copy(), a[:, 2].copy()
    a[:, 0] = c * u + s * v
    a[:, 2] = c * v - s * u
    return a


def rotate_fields(a, R=None):
    """[T, C, K] fields of the physics -> the same physics rotated by ROT, sampled on the grid.
    Nearest-cell remap; channels 0 and 2 (u10, v10) are a vector, rotated with the frame;
    the other channels are scalars (needs ISO for channels 1 and 3). With the mirrored grids
    (MIRROR) the vector is -u10 e_phi + v10 north, hence the sign of the cross terms."""
    import healpy as hp
    K = a.shape[2]
    nside = int(round((K / 12) ** 0.5))
    pix = np.arange(K)
    n, e, nn = _frames(nside, pix)
    R = ROT if R is None else R
    q = n @ R                                     # R^T n: where each grid cell sits in the physics
    src = hp.vec2pix(nside, q[:, 0], q[:, 1], q[:, 2], nest=True)
    _, es, ns = _frames(nside, src)
    es_r, ns_r = es @ R.T, ns @ R.T               # physics east / north carried to the grid
    cuu, cvu = (es_r * e).sum(1), (ns_r * e).sum(1)
    cun, cvn = (es_r * nn).sum(1), (ns_r * nn).sum(1)
    if MIRROR:                                    # east = -e_phi on both grids
        cvu, cun = -cvu, -cun
    out = a[:, :, src].copy()
    u, v = a[:, 0][:, src], a[:, 2][:, src]
    if PHYSWIND:                                  # components along the east and north of the physics
        return out
    out[:, 0] = cuu * u + cvu * v
    out[:, 2] = cun * u + cvn * v
    return out


def synthetic_target(a, kind):
    """target computed from the wind of the same month (physics frame), NaN on land.
    curl: B mode of the spin-1 field (v_theta, v_phi) = (-v10, -u10), the wind as a vector of the
    mirrored grid (MIRROR: east = -e_phi), which is minus its relative vorticity; shear: the same
    with v_phi = +u10, as in the runs tagged curl made before December 2026, an oriented first
    derivative that differs from the vorticity by the sign of the d(v10)/d(longitude) term (minus
    the shearing deformation up to a curvature term); lap: Laplacian of u~10 + v~10, the sum of
    the monthly RMS channels 1 and 3 (not invariant under a rotation of the wind)."""
    import healpy as hp
    K = a.shape[2]
    nside = int(round((K / 12) ** 0.5))
    lmax = 3 * nside - 1
    ell = np.arange(lmax + 1)
    land = ~np.isfinite(a[:, -1])
    y = np.zeros(a.shape[0:1] + a.shape[2:], np.float64)
    for t in range(a.shape[0]):
        if kind in ("curl", "shear"):
            vth = hp.reorder(-a[t, 2].astype(np.float64), n2r=True)
            sg = -1.0 if (kind == "curl" and MIRROR) else 1.0
            vph = hp.reorder(sg * a[t, 0].astype(np.float64), n2r=True)
            alm_e, alm_b = hp.map2alm_spin([vth, vph], 1, lmax=lmax)
            fl = -np.sqrt(ell * (ell + 1.0))
            m = hp.alm2map(hp.almxfl(alm_b, fl), nside, lmax=lmax)
        else:
            s2 = hp.reorder((a[t, 1] + a[t, 3]).astype(np.float64), n2r=True)
            alm = hp.map2alm(s2, lmax=lmax, iter=3)
            m = hp.alm2map(hp.almxfl(alm, -ell * (ell + 1.0)), nside, lmax=lmax)
        y[t] = hp.reorder(m, r2n=True)
    y = (y / np.std(y)).astype(np.float32)
    y[land] = np.nan
    return y


def load_indep():
    """Train-only fits; valid and test sets scored independently (see the module docstring)."""
    start = {"train": 0, "valid": (2006 - 1940) * 12, "test": (2016 - 1940) * 12}
    S = {s: np.load(os.path.join(HERE, "%s_heal_%d.npy" % (s, NSIDE))).astype(np.float32) for s in start}
    for s, a in S.items():
        if ISO:
            a[:, 1] = a[:, 3] = 0.5 * (a[:, 1] + a[:, 3])
        if TARGET != "sst":
            a[:, -1] = synthetic_target(a, TARGET)
        if WIND_FRAME:
            assert ISO, "--wind-frame needs --iso-squares (monthly RMS u~, v~ do not rotate without <uv>)"
            S[s] = a = wind_in_frame(a, WIND_FRAME)
        if ROTATE:
            assert ISO, "--rotate needs --iso-squares (monthly RMS u~, v~ do not rotate without <uv>)"
            S[s] = rotate_fields(a)
        if ROUNDTRIP:
            assert ISO, "--rotate-roundtrip needs --iso-squares"
            S[s] = rotate_fields(rotate_fields(a), ROT.T)
    C = S["train"].shape[1]
    ocean_mask = np.ones(S["train"].shape[2], bool)
    for a in S.values():
        ocean_mask &= np.isfinite(a[:, -1]).all(0)
    ocean_mask = ocean_mask.astype(np.float32)
    m = ocean_mask > 0
    model = lambda x, A, B, C_: 289.0 + C_ + A * np.exp(1e-4 * B * x)
    tr = S["train"][:65 * 12].astype(np.float64)
    prm, _ = curve_fit(model, np.arange(65 * 12), np.mean(tr[:, -1][:, m], 1), p0=[0.0, 2.0, 1.0])
    one = lambda yr: np.ones_like(yr, dtype=float)
    REG = {"quad": lambda yr: [yr.astype(float), yr ** 2 / 100.0, one(yr)],      # per (month, cell)
           "lin": lambda yr: [yr.astype(float), one(yr)],
           "none": lambda yr: [one(yr)],                                          # monthly climatology only
           "global": lambda yr: [one(yr)]}[TREND]                                 # + global trend, below
    nreg = len(REG(np.arange(2)))
    xx = np.vstack(REG(np.arange(65)))
    sm = tr.reshape(65, 12, C, -1)
    coef = np.einsum("ij,jklm->iklm", np.linalg.pinv(xx @ xx.T),
                     np.einsum("ijkm,li->ljkm", np.nan_to_num(sm), xx))      # [3, 12, C, K]
    anom = {}
    for s, a in S.items():
        t = np.arange(a.shape[0]) + start[s]
        yr, mo = t // 12, t % 12
        reg = np.stack(REG(yr))                                                          # [3, T]
        fit = np.zeros(a.shape, np.float32)
        for i in range(nreg):
            fit += reg[i][:, None, None] * coef[i][mo]
        anom[s] = (a - fit).astype(np.float32)
        del fit
    if TREND == "global":      # one quadratic trend per channel, fitted on the train global mean
        tt = lambda s: (np.arange(anom[s].shape[0]) + start[s]) / 12.0
        A = lambda t: np.stack([np.ones_like(t), t, t ** 2 / 100.0], 1)
        for k in range(C):
            ok = np.isfinite(anom["train"][:, k]).all(0) & (m if k == C - 1 else True)
            g = anom["train"][:65 * 12, k][:, ok].astype(np.float64).mean(1)
            c = np.linalg.lstsq(A(tt("train")[:65 * 12]), g, rcond=None)[0]
            for s in anom:
                anom[s][:, k] -= (A(tt(s)) @ c).astype(np.float32)[:, None]
    del S, tr, sm
    srt, ppf = [], []
    for k in range(C):
        v = anom["train"][:, k][:, m] if k == C - 1 else anom["train"][:, k]
        v = np.sort(v[np.isfinite(v)].ravel())
        srt.append(v)
        ppf.append(norm.ppf((np.arange(v.size) + 0.5) / v.size))
    q = np.linspace(0, srt[-1].size - 1, 20001).astype(np.int64)     # light inverse table: fast scoring
    pq, sq = ppf[-1][q], srt[-1][q]
    inv = lambda z: np.interp(z, pq, sq)
    out = dict(mask=ocean_mask, inv=inv, var={}, clip=(float(sq[0]), float(sq[-1])),
               raw={s: anom[s][:, -1].copy() for s in ("valid", "test")})    # unclipped anomaly, K
    for s, a in anom.items():
        g = np.stack([np.interp(a[:, k], srt[k], ppf[k]).astype(np.float32) for k in range(C)], 1)
        g[~np.isfinite(a)] = 0.0
        t = np.arange(a.shape[0]) + start[s]
        T = a.shape[0]
        ch = [g[:, k] for k in range(4)]
        ch += [np.broadcast_to(np.cos(t / 12 * 2 * np.pi)[:, None], (T, g.shape[2])),
               np.broadcast_to(np.sin(t / 12 * 2 * np.pi)[:, None], (T, g.shape[2])),
               np.broadcast_to(ocean_mask, (T, g.shape[2]))]
        out[s] = (np.stack(ch, 1).astype(np.float32), g[:, -1:].astype(np.float32), start[s])
        out["var"][s] = float(np.var(a[:, -1][:, m]))
    return out


def mse_pred(P, Tr, inv, mask, t0m=0):
    """run_logger mse_pred_val: per calendar month mean of the ocean MSE in K^2, then mean."""
    m = mask > 0
    acc, cnt = np.zeros(12), np.zeros(12)
    for t0 in range(1, P.shape[0]):
        d = inv(P[t0, m]) - inv(Tr[t0, m])
        acc[(t0 + t0m) % 12] += np.mean(d ** 2)
        cnt[(t0 + t0m) % 12] += 1
    return float(np.mean(acc / cnt))


def scores(P, raw, inv, mask, clip):
    """Scores of a prediction P [T, K] (anamorphosed) against the UNCLIPPED anomaly raw [T, K] in K,
    on the ocean cells and the months 1..T-1 scored by mse_pred (the same sample everywhere).
    mse: mean squared error; r2: 1 - mse / variance of the truth about its mean; ss0: skill
    against a zero anomaly; bias2 + fluct = mse, the squared time-mean error per cell and the
    variance in time of the error per cell (the error once the test-period mean is removed);
    r2_fluct: fluct against the variance in time of the truth; clip_frac, clip_var_frac: share
    of the truth values outside the train extremes and of the truth power they carry."""
    m = mask > 0
    y = raw[1:][:, m].astype(np.float64)
    e = inv(P[1:][:, m]).astype(np.float64) - y
    mse = float(np.mean(e ** 2))
    bias2 = float(np.mean(e.mean(0) ** 2))
    fluct = float(np.mean(e.var(0)))
    yc = np.clip(y, clip[0], clip[1])
    return dict(mse=mse, var=float(y.var()), r2=float(1 - mse / y.var()), ss0=float(1 - mse / np.mean(y ** 2)),
                bias2=bias2, fluct=fluct, var_fluct=float(np.mean(y.var(0))),
                r2_fluct=float(1 - fluct / np.mean(y.var(0))), mse_clipped_target=float(np.mean((e + y - yc) ** 2)),
                clip_frac=float(np.mean(y != yc)), clip_var_frac=float(np.mean((y - yc) ** 2) / np.mean(y ** 2)),
                months=int(y.shape[0]), cells=int(y.shape[1]))


def build(spec, device):
    f = spec.split(":")
    fam = f[0]
    from recon_models import make_model
    G = next((int(v[1:]) for v in f[1:] if v.startswith("G")), 1)
    N = next((int(v[1:]) for v in f[1:] if v.startswith("N")), 8)
    a = SimpleNamespace(impl="ha", kernel=3, gauge_type="phi", down_mode="smooth", weight_norm="l2",
                        graph_impl="fused", levels=0)
    for v in f[1:]:
        if v.startswith("k"):
            a.kernel = int(v[1:])
        elif v in ("smooth", "maxpool"):
            a.down_mode = v
        elif v in ("l1", "l2"):
            a.weight_norm = v
        elif v in ("phi", "cosmo", "projected_ref", "two_ref") or v[:3] in ("rot", "lat", "lon", "stp") or v.startswith("pref"):
            a.gauge_type = v
        elif v[0] == "L" and v[1:].isdigit():
            a.levels = int(v[1:])
    return make_model(fam, N, G, a, device, 12 * NSIDE ** 2)


def run(spec, seed, D, a, device):
    name = spec.replace(":", "_") + "_s%d" % seed + (("_" + a.tag) if a.tag else "")
    path = os.path.join(OUT, name + ".json")
    pred = os.path.join(OUT, name + "_pred_test.npy")
    if os.path.exists(path):
        saved = os.path.exists(pred)
        if saved or not a.need_predictions:
            print("SKIP %s: record present%s" % (
                name, "" if saved else ", test predictions not on disk (see --need-predictions)"), flush=True)
            return
    xt, yt, mt = D["train"]
    xv, yv, mv = D["valid"]
    mask, inv = D["mask"], D["inv"]
    indep = "test" in D
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(spec, device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lr = a.lr if a.lr else (1e-3 if spec.split(":")[0] in ("gcn", "gcns", "gat") else 2e-3)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=a.weight_decay)
    X = torch.as_tensor(xt, device=device); Y = torch.as_tensor(yt, device=device)
    Xv = torch.as_tensor(xv, device=device); Yv = torch.as_tensor(yv, device=device)
    M = torch.as_tensor(mask, device=device)

    def loss_fn(p, y):
        return (((p - y) ** 2) * M).sum() / (M.sum() * p.shape[0] * p.shape[1])

    def predict(x):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(x[i:i + 16]) for i in range(0, x.shape[0], 16)])

    t0 = time.time()
    hist = {"train": [], "valid": [], "valid_K2": []}
    best, best_ep, best_state = float("inf"), -1, None
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(X.shape[0], device=device)
        tl, nb = 0.0, 0
        for i in range(0, X.shape[0], a.batch):
            idx = perm[i:i + a.batch]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), Y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            tl += loss.item(); nb += 1
        pv = predict(Xv)
        hist["train"].append(tl / nb)
        hist["valid"].append(loss_fn(pv, Yv).item())
        if indep or ep % 10 == 9 or ep == a.epochs - 1:
            hist["valid_K2"].append((ep, mse_pred(pv[:, 0].cpu().numpy(), yv[:, 0], inv, mask, mv)))
            if indep and hist["valid_K2"][-1][1] < best:
                best, best_ep = hist["valid_K2"][-1][1], ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep % 10 == 9 or ep == a.epochs - 1:
                print("%s ep %d train %.4f valid %.4f valid_K2 %.4f %.0fs" % (
                    name, ep, tl / nb, hist["valid"][-1], hist["valid_K2"][-1][1], time.time() - t0), flush=True)
    if indep:
        model.load_state_dict(best_state)       # model selection on the validation years
    P = predict(Xv)[:, 0].cpu().numpy()
    Ptr = predict(X)[:, 0].cpu().numpy()
    res = dict(spec=spec, seed=seed, tag=a.tag, params=int(n_par), lr=lr,
               weight_decay=a.weight_decay, batch=a.batch, epochs=a.epochs,
               mse_pred_val=mse_pred(P, yv[:, 0], inv, mask, mv),
               mse_pred_train=mse_pred(Ptr, yt[:, 0], inv, mask, mt), var_val_K2=D["var"]["valid"],
               best_valid_K2=min(v for _, v in hist["valid_K2"]), best_epoch=best_ep, history=hist,
               seconds=time.time() - t0, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    if indep:
        xs, ys, ms = D["test"]
        Ps = predict(torch.as_tensor(xs, device=device))[:, 0].cpu().numpy()
        res.update(mse_pred_test=mse_pred(Ps, ys[:, 0], inv, mask, ms), var_test_K2=D["var"]["test"])
        res["r2_test"] = 1 - res["mse_pred_test"] / res["var_test_K2"]
        res["scores_test"] = scores(Ps, D["raw"]["test"], inv, mask, D["clip"])
        res["trend"] = TREND
        os.makedirs(OUT, exist_ok=True)
        np.save(pred, Ps.astype(np.float16))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print("DONE %s params %d mse_pred_val %.4f (train %.4f, var %.3f) test %s %.0fs" % (
        name, n_par, res["mse_pred_val"], res["mse_pred_train"], res["var_val_K2"],
        "%.4f (R2 %.3f, best ep %d)" % (res["mse_pred_test"], res["r2_test"], best_ep) if indep else "-",
        res["seconds"]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0, help="0: 2e-3, 1e-3 for gcn/gat")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--tag", default="")
    p.add_argument("--trend", choices=["quad", "lin", "none", "global"], default="quad",
                   help="trend removed per (month, cell): quadratic, linear, none (climatology), or "
                        "climatology plus one global quadratic trend per channel")
    p.add_argument("--nside", type=int, default=32, help="inputs <set>_heal_<nside>.npy")
    p.add_argument("--iso-squares", action="store_true", help="RMS channels u~10, v~10 -> their arithmetic mean")
    p.add_argument("--rotate", action="store_true", help="rotate the physics (pole -> lon 90, lat 0)")
    p.add_argument("--rotate-roundtrip", action="store_true", help="rotate and rotate back: remap cost only")
    p.add_argument("--target", choices=["sst", "curl", "shear", "lap"], default="sst")
    p.add_argument("--rotate-physwind", action="store_true", help="with --rotate: wind left in the frame of the physics")
    p.add_argument("--wind-frame", default="", help="cosmo | projected_ref | pref<lon>_<lat>: wind in that kernel frame")
    p.add_argument("--train-years", type=int, default=0, help="train on the last N years only")
    p.add_argument("--need-predictions", action="store_true",
                   default=os.environ.get("NEED_PREDICTIONS", "0") == "1",
                   help="train again, and replace the record of, the runs whose test predictions are not on "
                        "disk; NEED_PREDICTIONS=1 does the same for the chains and the sbatch files")
    a = p.parse_args()
    global OUT, TREND, NSIDE, ISO, ROTATE, TARGET, ROUNDTRIP, WIND_FRAME, PHYSWIND
    PHYSWIND = a.rotate_physwind
    OUT = os.path.join(HERE, "runs" + ("" if a.trend == "quad" else "_" + a.trend))
    TREND, NSIDE, ISO, ROTATE, TARGET = a.trend, a.nside, a.iso_squares, a.rotate, a.target
    ROUNDTRIP, WIND_FRAME = a.rotate_roundtrip, a.wind_frame
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = load_indep()
    if a.train_years:
        xt, yt, st = D["train"]
        n = 12 * a.train_years
        D["train"] = (xt[-n:], yt[-n:], st + xt.shape[0] - n)
    print({s: D[s][0].shape for s in ("train", "valid", "test") if s in D}, "ocean", int(D["mask"].sum()),
          "var K2", D["var"], flush=True)
    for seed in a.seeds:
        for spec in a.runs:
            try:
                run(spec, seed, D, a, device)
            except Exception as e:
                print("FAILED %s s%d: %r" % (spec, seed, e), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
