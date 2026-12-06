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
    return (X[:nt], Y[:nt]), (X[nt:], Y[nt:]), ocean_mask, tab, float(np.nanvar(anom[nt:, -1][:, ocean_mask > 0]))


def mse_pred(P, Tr, tab, mask):
    """run_logger mse_pred_val: per calendar month mean of the ocean MSE in K^2, then mean."""
    m = mask > 0
    acc, cnt = np.zeros(12), np.zeros(12)
    for t0 in range(1, P.shape[0]):
        d = tab[idx_amp(P[t0, m])] - tab[idx_amp(Tr[t0, m])]
        acc[t0 % 12] += np.mean(d ** 2)
        cnt[t0 % 12] += 1
    return float(np.mean(acc / cnt))


def build(spec, device):
    f = spec.split(":")
    fam = f[0]
    if fam == "hai":
        sys.path.insert(0, os.environ.get("EGU_HEALPIX_AI", os.path.join(HERE, "..", "egu2026")))
        from healpix_ai.autoencoder_healpix import HealPixAutoEncoder
        feats = [int(v) for v in f[1].split("-")]
        return HealPixAutoEncoder(nside=32, in_channels=7, out_channels=1, feature_channels=feats,
                                  down_mode=f[4], weight_norm=f[5], kernel_sz=int(f[2][1:]),
                                  n_gauges=int(f[3][1:]), latent_dim=-1, gauge_type="phi", device=device)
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
    return make_model(fam, N, G, a, device, 12 * 32 ** 2)


def run(spec, seed, D, a, device):
    name = spec.replace(":", "_") + "_s%d" % seed + (("_" + a.tag) if a.tag else "")
    path = os.path.join(OUT, name + ".json")
    if os.path.exists(path):
        return
    (xt, yt), (xv, yv), mask, tab, var_val = D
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
        if ep % 10 == 9 or ep == a.epochs - 1:
            hist["valid_K2"].append((ep, mse_pred(pv[:, 0].cpu().numpy(), yv[:, 0], tab, mask)))
            print("%s ep %d train %.4f valid %.4f valid_K2 %.4f %.0fs" % (
                name, ep, tl / nb, hist["valid"][-1], hist["valid_K2"][-1][1], time.time() - t0), flush=True)
    P = predict(Xv)[:, 0].cpu().numpy()
    Ptr = predict(X)[:, 0].cpu().numpy()
    res = dict(spec=spec, seed=seed, tag=a.tag, params=int(n_par), lr=lr, weight_decay=a.weight_decay,
               batch=a.batch, epochs=a.epochs, mse_pred_val=mse_pred(P, yv[:, 0], tab, mask),
               mse_pred_train=mse_pred(Ptr, yt[:, 0], tab, mask), var_val_K2=var_val,
               best_valid_K2=min(v for _, v in hist["valid_K2"]), history=hist,
               seconds=time.time() - t0, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print("DONE %s params %d mse_pred_val %.4f (train %.4f, var %.3f) %.0fs" % (
        name, n_par, res["mse_pred_val"], res["mse_pred_train"], var_val, res["seconds"]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0, help="0: 2e-3, 1e-3 for gcn/gat (as at EGU)")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = load_egu()
    print("train", D[0][0].shape, "valid", D[1][0].shape, "ocean", int(D[2].sum()), "var_val %.4f K2" % D[4],
          flush=True)
    for seed in a.seeds:
        for spec in a.runs:
            try:
                run(spec, seed, D, a, device)
            except Exception as e:
                print("FAILED %s s%d: %r" % (spec, seed, e), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
