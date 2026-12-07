"""EGU task under the EGU26 protocol (healpix-ai/Notebooks/unet_healpix.ipynb), to check
that our models give the EGU numbers when trained and scored exactly like there.

Protocol copied from the notebook:
* data: train_heal_32.npy[:65*12] (1940-01 .. 2004-12), 9 channels, last = SST;
* exponential fit of the global ocean-mean SST; for each (calendar month, channel, pixel)
  a least-squares fit over the 65 years on (global curve at month 6 of the year, year, 1),
  fitted on ALL 65 years (validation included); anomaly = field - fit;
* Gaussian anamorphosis of every channel (rank over all months and pixels);
* X = anamorphosed u10, u10^2, v10, v10^2, cos, sin (month), ocean mask; Y = anamorphosed SST;
* split 80/20 by whole years: train 1940-1991, valid 1992-2004, no test;
* Adam lr, weight decay 1e-3, batch 8, grad clip 1.0, constant lr, 100 epochs, LAST epoch;
* score = mse_pred_val of run_logger: back-transform pred and truth with convert_tab, MSE on
  ocean per month (t0 >= 1), averaged per calendar month, then over the 12 months (K^2).

    python egu_align.py --runs hai:16-32-64-128:k3:g1:maxpool:l1 heal:G1:N32 flat:N32 pix --seeds 42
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
OUT = os.path.join(HERE, "runs_align")
Nconvert = 1000000


def idx_amp(x):
    return (Nconvert * (np.clip(x, -5.99999, 5.999999) + 6) / 12).astype("int64")


def load_egu():
    f = np.load(os.path.join(HERE, "train_heal_32.npy"))[:65 * 12].astype(np.float64)
    ocean_mask = np.isfinite(f[0, -1]).astype(np.float32)
    s = np.where(np.isfinite(f), f, np.nan)
    model = lambda x, A, B, C: 289.0 + C + A * np.exp(1e-4 * B * x)
    allv = np.nanmean(s[:, -1], 1)
    x = np.arange(65 * 12)
    prm, _ = curve_fit(model, x, allv, p0=[0.0, 2.0, 1.0])
    yfit = model(x, *prm)
    xx = np.vstack([yfit[np.arange(65) * 12 + 6], np.arange(65)[None, :], np.ones([1, 65])])
    mat = np.linalg.pinv(xx @ xx.T)
    sm = s.reshape(65, 12, s.shape[1], s.shape[2])
    sm = np.einsum("ij,jklm->iklm", mat, np.einsum("ijkm,li->ljkm", sm, xx))
    sm = np.einsum("ij,jklm->iklm", xx.T, sm).reshape(s.shape)
    anom = s - sm
    sn = anom.copy()
    for k in range(s.shape[1]):
        idx = np.where(np.isfinite(sn[:, k]))
        nval = idx[0].shape[0]
        o = np.argsort(sn[idx[0], k, idx[1]])
        sn[idx[0][o], k, idx[1][o]] = norm.ppf((np.arange(nval) + 0.5) / nval)
    # back-transform table of the SST channel (cell 12 of the notebook)
    l_idx = idx_amp(sn[idx[0], -1, idx[1]].ravel())
    conv = np.bincount(l_idx, anom[idx[0], -1, idx[1]], minlength=Nconvert)
    convh = np.bincount(l_idx, minlength=Nconvert)
    conv[convh > 0] /= convh[convh > 0]
    tab = np.zeros(Nconvert)
    last = 0
    conv[0] = np.nanmin(anom[:, -1])
    for k in range(Nconvert):
        if convh[k]:
            last = k
        tab[k] = conv[last]
    sn[np.isnan(sn)] = 0.0
    T = sn.shape[0]
    t = np.arange(T)
    ch = [sn[:, k] for k in range(4)]
    ch += [np.cos(t / 12 * 2 * np.pi)[:, None] + 0 * sn[:, 0], np.sin(t / 12 * 2 * np.pi)[:, None] + 0 * sn[:, 0],
           np.broadcast_to(ocean_mask, sn[:, 0].shape).copy()]
    X = np.stack(ch, 1).astype(np.float32)
    Y = sn[:, -1:].astype(np.float32)
    nt = int(0.8 * Y.shape[0] / 12) * 12
    inv = lambda z: tab[idx_amp(z)]
    return dict(train=(X[:nt], Y[:nt], 0), valid=(X[nt:], Y[nt:], nt), mask=ocean_mask, inv=inv,
                var=dict(valid=float(np.nanvar(anom[nt:, -1][:, ocean_mask > 0]))))


TREND = "quad"
NSIDE = 32          # --nside: input files <set>_heal_<nside>.npy
ISO = False         # --iso-squares: u10^2 and v10^2 channels replaced by their mean (rotation invariant)
ROTATE = False      # --rotate: the physics is rotated on the sphere (north pole -> lon 90, lat 0)
ROUNDTRIP = False   # --rotate-roundtrip: rotated and rotated back (resampling cost, no misalignment)
TARGET = "sst"      # --target: sst | curl (curl of the wind) | lap (Laplacian of the wind speed^2)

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


def rotate_fields(a, R=None):
    """[T, C, K] fields of the physics -> the same physics rotated by ROT, sampled on the grid.
    Nearest-cell remap; channels 0 and 2 (u10, v10) are a vector, rotated with the frame;
    the other channels are scalars (needs ISO for channels 1 and 3)."""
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
    out = a[:, :, src].copy()
    u, v = a[:, 0][:, src], a[:, 2][:, src]
    out[:, 0] = cuu * u + cvu * v
    out[:, 2] = cun * u + cvn * v
    return out


def synthetic_target(a, kind):
    """target computed from the wind of the same month (physics frame), NaN on land.
    curl: curl of (u10, v10) (B mode of the spin-1 field); lap: Laplacian of u10^2 + v10^2."""
    import healpy as hp
    K = a.shape[2]
    nside = int(round((K / 12) ** 0.5))
    lmax = 3 * nside - 1
    ell = np.arange(lmax + 1)
    land = ~np.isfinite(a[:, -1])
    y = np.zeros(a.shape[0:1] + a.shape[2:], np.float64)
    for t in range(a.shape[0]):
        if kind == "curl":
            vth = hp.reorder(-a[t, 2].astype(np.float64), n2r=True)
            vph = hp.reorder(a[t, 0].astype(np.float64), n2r=True)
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
    """Same preprocessing as load_egu, but every fit uses the train months only, and an
    independent test set is scored: the three files of CNN_ecmwf-HEAL.ipynb (nside 32),
    train 1940-01..2005-01, valid 2006-01..2015-01, test 2016-01..2025-01.
    * exponential fit of the global SST on train months, extrapolated to valid / test;
    * per (calendar month, channel, pixel) regression on (year, year^2, 1) (--trend quad, default;
      --trend exp = EGU regressors, whose extrapolation gives a test variance of 3.9 K^2) fitted
      on the 65 complete train years 1940-2004, applied to every month;
    * anamorphosis = empirical CDF of the TRAIN anomalies of each channel (interpolated,
      clipped at the train extremes), applied to all sets; back-transform = its inverse."""
    start = {"train": 0, "valid": (2006 - 1940) * 12, "test": (2016 - 1940) * 12}
    S = {s: np.load(os.path.join(HERE, "%s_heal_%d.npy" % (s, NSIDE))).astype(np.float32) for s in start}
    for s, a in S.items():
        if ISO:
            a[:, 1] = a[:, 3] = 0.5 * (a[:, 1] + a[:, 3])
        if TARGET != "sst":
            a[:, -1] = synthetic_target(a, TARGET)
        if ROTATE:
            assert ISO, "--rotate needs --iso-squares (monthly u^2, v^2 do not rotate without <uv>)"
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
    if TREND == "exp":     # EGU regressors: global exponential curve at month 6, year, 1 (extrapolates badly)
        REG = lambda yr: [model(yr * 12 + 6, *prm), yr, np.ones_like(yr, dtype=float)]
    else:                  # quadratic in time per (month, pixel): unbiased on the test years
        REG = lambda yr: [yr.astype(float), yr ** 2 / 100.0, np.ones_like(yr, dtype=float)]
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
        for i in range(3):
            fit += reg[i][:, None, None] * coef[i][mo]
        anom[s] = (a - fit).astype(np.float32)
        del fit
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
    out = dict(mask=ocean_mask, inv=inv, var={})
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


class FlatWrap(torch.nn.Module):
    """EGU FlatAutoEncoder seen from the sphere: HEALPix nest -> lat-lon grid -> U-Net -> HEALPix nest."""

    def __init__(self, inner, to_grid, to_nest):
        super().__init__()
        self.inner, self.to_grid, self.to_nest = inner, to_grid, to_nest

    def forward(self, x):
        y = self.inner(self.to_grid(x))
        return self.to_nest(y[0] if isinstance(y, (tuple, list)) else y)


def build(spec, device):
    f = spec.split(":")
    fam = f[0]
    if fam == "hai":
        sys.path.insert(0, os.environ.get("EGU_HEALPIX_AI", os.path.join(HERE, "..", "egu2026")))
        from healpix_ai.autoencoder_healpix import HealPixAutoEncoder
        feats = [int(v) for v in f[1].split("-")]
        return HealPixAutoEncoder(nside=NSIDE, in_channels=7, out_channels=1, feature_channels=feats,
                                  down_mode=f[4], weight_norm=f[5], kernel_sz=int(f[2][1:]),
                                  n_gauges=int(f[3][1:]), latent_dim=-1, gauge_type="phi", device=device)
    if fam == "hgnn":  # EGU HealPixGNNAutoEncoder, e.g. hgnn:16-32-64-128-256:gcn:max
        sys.path.insert(0, os.environ.get("EGU_HEALPIX_AI", os.path.join(HERE, "..", "egu2026")))
        from healpix_ai.autoencoder_healpix_gnn import HealPixGNNAutoEncoder
        feats = [int(v) for v in f[1].split("-")]
        return HealPixGNNAutoEncoder(nside=32, in_channels=7, out_channels=1, feature_channels=feats,
                                     down_mode="smooth", weight_norm="l1", latent_dim=-1, n_gauges=1,
                                     gnn_operator=f[2], aggregation=f[3], use_second_order=True,
                                     orientation_mode=("none" if "noori" in f else "discrete"), n_orientation_bins=8,
                                     use_edge_distance=True, nest=True, device=device)
    if fam == "hflat":
        sys.path.insert(0, os.environ.get("EGU_HEALPIX_AI", os.path.join(HERE, "..", "egu2026")))
        from healpix_ai.autoencoder_flat import FlatAutoEncoder
        try:
            from healpix_analyse.Healpix2grid import HealpixNestToRingGrid, RingGridToHealpixNest
        except ImportError:  # older healpix-analyse (ha_hai): local copy, as in egu_recon
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
            from Healpix2grid import HealpixNestToRingGrid, RingGridToHealpixNest
        feats = [int(v) for v in f[1].split("-")]
        inner = FlatAutoEncoder(nside=32, in_channels=7, out_channels=1, feature_channels=feats,
                                down_mode=f[3], kernel_sz=int(f[2][1:]), lat_pad_mode="replicate",
                                latent_dim=-1, device=device)
        return FlatWrap(inner, HealpixNestToRingGrid(32, W=256, flip_lon=True),
                        RingGridToHealpixNest(32, W=256, flip_lon=True)).to(device)
    from egu_recon import make_model
    G = next((int(v[1:]) for v in f[1:] if v.startswith("G")), 1)
    N = next((int(v[1:]) for v in f[1:] if v.startswith("N")), 8)
    a = SimpleNamespace(impl="ha", kernel=3, gauge_type="phi", down_mode="smooth", weight_norm="l2",
                        graph_impl="fused")
    for v in f[1:]:
        if v.startswith("k"):
            a.kernel = int(v[1:])
        elif v in ("smooth", "maxpool"):
            a.down_mode = v
        elif v in ("l1", "l2"):
            a.weight_norm = v
        elif v in ("phi", "cosmo", "projected_ref", "two_ref") or v.startswith("pref"):
            a.gauge_type = v
    return make_model(fam, N, G, a, device, 12 * NSIDE ** 2)


def run(spec, seed, D, a, device):
    name = spec.replace(":", "_") + "_s%d" % seed + (("_" + a.tag) if a.tag else "")
    path = os.path.join(OUT, name + ".json")
    if os.path.exists(path):
        return
    xt, yt, mt = D["train"]
    xv, yv, mv = D["valid"]
    mask, inv = D["mask"], D["inv"]
    indep = "test" in D
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(spec, device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lr = a.lr if a.lr else (1e-3 if spec.split(":")[0] in ("gcn", "gat") else 2e-3)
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
    res = dict(spec=spec, seed=seed, tag=a.tag, protocol=a.protocol, params=int(n_par), lr=lr,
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
        os.makedirs(OUT, exist_ok=True)
        np.save(os.path.join(OUT, name + "_pred_test.npy"), Ps.astype(np.float16))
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
    p.add_argument("--lr", type=float, default=0.0, help="0: 2e-3, 1e-3 for gcn/gat (as at EGU)")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--tag", default="")
    p.add_argument("--protocol", choices=["egu", "indep"], default="egu",
                   help="egu: notebook protocol; indep: train-only fits, best epoch on valid, test 2016-2025")
    p.add_argument("--trend", choices=["quad", "exp"], default="quad", help="indep only")
    p.add_argument("--nside", type=int, default=32, help="indep only: inputs <set>_heal_<nside>.npy")
    p.add_argument("--iso-squares", action="store_true", help="u10^2, v10^2 -> their mean")
    p.add_argument("--rotate", action="store_true", help="rotate the physics (pole -> lon 90, lat 0)")
    p.add_argument("--rotate-roundtrip", action="store_true", help="rotate and rotate back: remap cost only")
    p.add_argument("--target", choices=["sst", "curl", "lap"], default="sst")
    p.add_argument("--train-years", type=int, default=0, help="train on the last N years only")
    a = p.parse_args()
    if a.protocol == "indep":
        global OUT, TREND, NSIDE, ISO, ROTATE, TARGET, ROUNDTRIP
        OUT = os.path.join(HERE, "runs_indep" + ("" if a.trend == "quad" else "_" + a.trend))
        TREND, NSIDE, ISO, ROTATE, TARGET = a.trend, a.nside, a.iso_squares, a.rotate, a.target
        ROUNDTRIP = a.rotate_roundtrip
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = load_egu() if a.protocol == "egu" else load_indep()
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
