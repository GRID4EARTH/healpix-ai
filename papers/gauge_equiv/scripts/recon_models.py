"""Model factory of reconstruct.py: make_model(family, N, G, options, device, n_cells).

Families: heal (gauge-equivariant HEALPix U-Net, healpix-analyse layers via unet_ha),
gcn, gat (HEALPix graph U-Nets), flat (latitude-longitude U-Net, HEALPix in and out),
pix (per-pixel linear regression).  The flat U-Net comes from the Healpix_UNET modules
in ../src, wrapped so that the network output is a plain U-Net output.
"""

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
OUT = os.path.join(HERE, "runs_recon")
VARS = [0, 1, 2, 3]            # u10, u10^2, v10, v10^2 in the 9-channel maps (alphabetical zarr order)
SST = 8
MAX_N = {("heal", 4): 64}       # 4 gauges x 128 channels does not fit at batch 16


def load_data():
    """The arrays of CNN_ecmwf-HEAL.ipynb (nside 32) with its preprocessing."""
    maps = {s: np.load(os.path.join(HERE, "%s_heal_32.npy" % s)).astype(np.float64)
            for s in ("train", "valid", "test")}
    dem = np.load(os.path.join(HERE, "dem_32.npy"))
    start = {"train": 0, "valid": (2006 - 1940) * 12, "test": (2016 - 1940) * 12}   # months since 1940-01
    m = {}
    for s, a in maps.items():
        t = np.arange(a.shape[0]) + start[s]
        m[s] = np.stack([np.cos(2 * np.pi * t / 12), np.sin(2 * np.pi * t / 12), t / 12, (t / 12) ** 2,
                         np.ones_like(t, dtype=float)])
    # SST anomaly: per-pixel least squares on (cos, sin, t, t^2, 1) of the train months
    tr = maps["train"][:, SST]
    ok = np.isfinite(tr)
    trz = np.where(ok, tr, 0.0)
    coef = np.linalg.pinv(m["train"] @ m["train"].T) @ (m["train"] @ trz)
    for s, a in maps.items():
        a[:, SST] -= np.einsum("ik,ij->jk", coef, m[s])
    # normalise the wind channels with the train median / std (notebook cell 27)
    for k in VARS:
        med, sd = np.nanmedian(maps["train"][:, k]), np.nanstd(maps["train"][:, k])
        for a in maps.values():
            a[:, k] = (a[:, k] - med) / sd
    ldem = np.tanh(dem / 1000.0)
    ocean = (dem < 0) & np.isfinite(maps["train"][:, SST]).all(0)
    out = {}
    for s, a in maps.items():
        n, K = a.shape[0], a.shape[2]
        x = np.zeros((n, 7, K), np.float32)
        x[:, 0:4] = np.nan_to_num(a[:, VARS])
        x[:, 4] = m[s][0][:, None]
        x[:, 5] = m[s][1][:, None]
        x[:, 6] = ldem
        y = np.nan_to_num(a[:, SST:SST + 1]).astype(np.float32)
        out[s] = (x, y)
    return out, ocean


class Recon(torch.nn.Module):
    """Plain U-Net output from the E1 classes: remove their persistence term."""

    def __init__(self, inner, flat=False, nside=32, device=None):
        super().__init__()
        self.inner = inner
        self.flat = flat
        if flat:
            from Healpix2grid import HealpixNestToRingGrid, RingGridToHealpixNest
            self.to_grid = HealpixNestToRingGrid(nside, W=8 * nside, flip_lon=True).to(device)
            self.to_nest = (inner.to_nest if hasattr(inner, "to_nest")
                            else RingGridToHealpixNest(nside, W=8 * nside, flip_lon=True).to(device))

    def forward(self, x):
        y = self.to_nest(self.inner(self.to_grid(x))) if self.flat else self.inner(x)
        return y[:, :1] - x[:, 5:6]


class PixelLinear(torch.nn.Module):
    """Per-pixel linear regression on the 6 inputs of that pixel (no spatial context)."""

    def __init__(self, K, device):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(6, K, device=device))
        self.b = torch.nn.Parameter(torch.zeros(K, device=device))

    def forward(self, x):
        return ((x[:, :6] * self.w).sum(1) + self.b)[:, None]


class PixelMLP(torch.nn.Module):
    """Per-pixel MLP, 7 -> N -> N -> N -> 1 with ReLU: non-linear, no spatial context and no
    normalisation layer (nothing mixes the cells).  coords: the unit vector of the cell is
    added to the inputs, which lets the map depend on the place as the per-pixel regression does."""

    def __init__(self, N, K, coords, device):
        super().__init__()
        cin = 7
        self.coords = coords
        if coords:
            import healpy as hp
            nside = int(round((K / 12) ** 0.5))
            v = np.stack(hp.pix2vec(nside, np.arange(K), nest=True)).astype(np.float32)
            self.register_buffer("xyz", torch.as_tensor(v))
            cin += 3
        c = torch.nn.Conv1d
        self.net = torch.nn.Sequential(c(cin, N, 1), torch.nn.ReLU(), c(N, N, 1), torch.nn.ReLU(),
                                       c(N, N, 1), torch.nn.ReLU(), c(N, 1, 1))
        self.to(device)

    def forward(self, x):
        if self.coords:
            x = torch.cat([x, self.xyz[None].expand(x.shape[0], -1, -1)], 1)
        return self.net(x)


def make_model(fam, N, G, a, device, K):
    nside = int(round((K / 12) ** 0.5))
    if fam == "pix":
        return PixelLinear(K, device)
    if fam in ("mlp", "mlpc"):
        return PixelMLP(N, K, fam == "mlpc", device)
    if a.impl == "ha" and fam in ("heal", "gcn", "gcns", "gat"):
        from unet_ha import UNetHA
        return UNetHA(fam, 7, 1, N, level=int(round(math.log2(nside))), n_levels=5, kernel_sz=a.kernel, n_gauges=G,
                      gauge_type=a.gauge_type, down_mode=a.down_mode, weight_norm=a.weight_norm,
                      graph_impl=a.graph_impl, device=device)
    feats = [N] * (getattr(a, "levels", 0) or int(round(math.log2(nside))))
    common = dict(in_channels=7, out_channels=1, feature_channels=feats, vars_per_t=6, time_steps=1,
                  residual_clip=1e4, tau=10.0, gate_scale=1.0, device=device)
    base = np.arange(12 * nside ** 2)
    if fam == "heal":
        from UNetSST_HealpixGeo import UNetSST_HealpixGeo
        return Recon(UNetSST_HealpixGeo(base_cell_ids=base, nside=nside, down_mode=a.down_mode,
                                        kernel_sz=a.kernel, n_gauges=G, weight_norm=a.weight_norm, **common))
    if fam == "gcn":
        from UNetSST_HealpixGCN import UNetSST_HealpixGCN
        return Recon(UNetSST_HealpixGCN(base_cell_ids=base, nside=nside, down_mode=a.down_mode,
                                        weight_norm=a.weight_norm, **common))
    if fam == "gat":
        from UNetSST_HealpixGAT import UNetSST_HealpixGAT
        return Recon(UNetSST_HealpixGAT(base_cell_ids=base, nside=nside, down_mode=a.down_mode,
                                        gat_heads=4, groups=4, **common))
    if fam == "flat":
        from UNetSST_FlatRect import UNetSST_FlatRect
        return Recon(UNetSST_FlatRect(nside=nside, kernel_size=a.kernel, **common), flat=True,
                     nside=nside, device=device)
    raise ValueError(fam)


def ocean_mse(pred, y, ocean):
    return (pred - y)[..., ocean].pow(2).mean()


@torch.no_grad()
def evaluate(model, x, y, ocean, bs):
    model.eval()
    p = torch.cat([model(x[i:i + bs]) for i in range(0, x.shape[0], bs)])
    return ocean_mse(p, y, ocean).item(), p


def run_one(fam, N, G, seed, T, ocean, a, device):
    tag = ("_" + a.tag) if a.tag else ""
    name = "%s%s_N%d_s%d%s" % (fam, "" if fam != "heal" else "G%d" % G, N, seed, tag)
    path = os.path.join(OUT, name + ".json")
    if (os.path.exists(path) and not a.bench) or N > MAX_N.get((fam, G), 10 ** 9):
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    np.random.seed(seed)
    (xt, yt), (xv, yv), (xs, ys) = T
    model = make_model(fam, N, G, a, device, xt.shape[-1])
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    Ntr = xt.shape[0]
    spe = math.ceil(Ntr / a.batch)
    steps, warm = a.epochs * spe, 3 * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))
    best, best_state, best_ep, hist = float("inf"), None, -1, {"train": [], "valid": []}
    t0 = time.time()
    ep_times = []
    ck = os.path.join(OUT, name + ".ckpt.pt")
    ep0 = 0
    if os.path.exists(ck) and not a.bench:
        c = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        best, best_ep, best_state, hist, ep_times = c["best"], c["best_ep"], c["best_state"], c["hist"], c["ep_times"]
        ep0 = c["ep"] + 1
        torch.set_rng_state(c["rng"].cpu())
        if torch.cuda.is_available() and c.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(c["cuda_rng"].cpu())
        print("%s resumed from checkpoint at epoch %d" % (name, ep0), flush=True)
    for ep in range(ep0, a.epochs):
        te = time.time()
        model.train()
        perm = torch.randperm(Ntr, device=device)
        tl, nb = 0.0, 0
        for i in range(0, Ntr, a.batch):
            idx = perm[i:i + a.batch]
            loss = ocean_mse(model(xt[idx]), yt[idx], ocean)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
            nb += 1
        vl, _ = evaluate(model, xv, yv, ocean, a.batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ep_times.append(time.time() - te)
        hist["train"].append(tl / nb)
        hist["valid"].append(vl)
        if vl < best:
            best, best_ep, best_state = vl, ep, copy.deepcopy(model.state_dict())
        if ep % 25 == 0 or ep == a.epochs - 1:
            print("%s ep %d train %.4f valid %.4f (best %.4f @%d) %.0fs" % (
                name, ep, tl / nb, vl, best, best_ep, time.time() - t0), flush=True)
        if not a.bench and ep % 5 == 4 and ep < a.epochs - 1:
            os.makedirs(OUT, exist_ok=True)
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            best=best, best_ep=best_ep, best_state=best_state, hist=hist,
                            ep_times=ep_times, ep=ep, rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None),
                       ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0
    sec_ep = float(np.median(ep_times[1:])) if len(ep_times) > 1 else ep_times[0]
    if a.bench:
        rec = dict(impl=a.impl + ("+fused" if a.graph_impl == "fused" and fam in ("gcn", "gat") else ""), family=fam, G=G, N=N, params=int(n_par), sec_per_epoch=sec_ep,
                   peak_mem_mib=peak, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
        print("BENCH", json.dumps(rec), flush=True)
        with open(os.path.join(HERE, "bench.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return
    model.load_state_dict(best_state)
    test_mse, pred = evaluate(model, xs, ys, ocean, a.batch)
    clim = ys[..., ocean].pow(2).mean().item()          # zero-anomaly reference
    res = dict(family=fam, G=G if fam == "heal" else None, N=N, seed=seed, tag=a.tag,
               kernel=a.kernel, down_mode=a.down_mode, weight_norm=a.weight_norm,
               params=int(n_par), epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay,
               batch=a.batch, best_epoch=best_ep, valid_mse=best, test_mse=test_mse,
               test_rmse=math.sqrt(test_mse), test_r2=1 - test_mse / clim, clim_mse=clim,
               seconds=time.time() - t0, sec_per_epoch=sec_ep, peak_mem_mib=peak, impl=a.impl,
               gauge_type=a.gauge_type, graph_impl=a.graph_impl, history=hist, torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    if os.path.exists(ck):
        os.remove(ck)
    np.save(os.path.join(OUT, name + "_pred_test.npy"), pred.cpu().numpy().astype(np.float16))
    print("DONE %s params %d valid %.4f test %.4f (rmse %.3f K, R2 %.3f) %.0fs" % (
        name, n_par, best, test_mse, math.sqrt(test_mse), res["test_r2"], res["seconds"]), flush=True)
