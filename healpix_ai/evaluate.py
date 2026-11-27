"""Scores of the network against persistence, damped persistence and a LIM.

    python -m healpix_ai.evaluate runs/debug/config.yaml [--years 2018 2025] [--members 8]

For each start pentad t of the test years (every ``eval_stride``) and each
lead k = 1..n_leads, every method forecasts the SST anomaly of pentad t + k;
the scores are accumulated on the fly (no [lead, time, cell] array is kept):
RMSE (K, ocean cells), mean spatial anomaly correlation (ACC) and the time
correlation of the Nino 3.4 index.  With ``--members`` the diffusion
ensemble (re-encoded rollout) is scored by its mean RMSE, its spread and the
CRPS.  Results: ``<out_dir>/scores_<years>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import grid
from .baselines import LIM
from .config import Config
from .data.dataset import PentadData, apply_forcing_mode
from .data.calendar import seasonal_features
from .metrics import acc


class Acc:
    """Running per-lead scores of one method."""

    def __init__(self, n_leads, cells_nino):
        self.se = np.zeros(n_leads)
        self.n = np.zeros(n_leads)
        self.acc = [[] for _ in range(n_leads)]
        self.nino = [[] for _ in range(n_leads)]
        self.cells = cells_nino

    def add(self, k, f, o):
        m = np.isfinite(f) & np.isfinite(o)
        self.se[k] += np.sum((f[m] - o[m]) ** 2)
        self.n[k] += m.sum()
        self.acc[k].append(float(acc(f, o)))
        self.nino[k].append((np.nanmean(f[self.cells]), np.nanmean(o[self.cells])))

    def result(self):
        nino = []
        for pairs in self.nino:
            a = np.array(pairs)
            ok = np.isfinite(a).all(axis=1) if a.size else np.zeros(0, bool)
            nino.append(float(np.corrcoef(a[ok, 0], a[ok, 1])[0, 1]) if ok.sum() > 2 else float("nan"))
        return {"rmse": (np.sqrt(self.se / np.maximum(self.n, 1))).tolist(),
                "acc": [float(np.nanmean(a)) if a else float("nan") for a in self.acc],
                "nino34_corr": nino}


def evaluate(cfg: Config, years, members: int = 0, max_starts: int | None = None):
    data = PentadData(cfg.data_root, cfg.level)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    has_net = (out / "forecaster.pt").exists()
    if has_net:   # the networks need healpix-analyse; the references do not
        from .train import build_diffusion, build_forecaster, device_of, static_tensor
        dev = device_of()
    si = data.index(cfg.state_vars)[0]          # scored variable: the first state (SST)
    fi = data.index(cfg.forcing_vars)
    std = float(data.std[si])
    anom = np.asarray(data.anom[:, si])          # [T, N] K
    sel = np.flatnonzero(data.years_mask(*years))
    train = data.years_mask(*cfg.train_years)
    h, L = cfg.n_hist, cfg.n_leads
    starts = np.arange(max(sel.min(), h - 1), sel.max() - 0, cfg.eval_stride)
    starts = starts[starts + 1 <= sel.max()]
    if max_starts:
        starts = starts[:max_starts]
    cells = grid.nino34_cells(cfg.level)

    # baselines
    a_tr = anom[train]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nansum(a_tr[:-1] * a_tr[1:], 0) / np.nansum(a_tr[:-1] ** 2, 0)
    r = np.clip(np.nan_to_num(r), 0, 1)
    lim = LIM(cfg.lim_eofs).fit(anom, train)
    props = [lim.propagator(k) for k in range(1, L + 1)]
    methods = {m: Acc(L, cells) for m in ["persistence", "damped_persistence", "lim"]}

    net = None
    if has_net:
        net = build_forecaster(cfg, dev)
        net.load_state_dict(torch.load(out / "forecaster.pt", map_location=dev)["model"])
        net.eval()
        methods["network"] = Acc(L, cells)
    diff = None
    if members and (out / "diffusion.pt").exists() and net is not None:
        diff = build_diffusion(cfg, dev)
        diff.load_state_dict(torch.load(out / "diffusion.pt", map_location=dev)["model"])
        diff.eval()
        methods["ensemble_mean"] = Acc(L, cells)
        spread = np.zeros(L)
        crps = np.zeros(L)
        ncount = np.zeros(L)

    season = seasonal_features(data.times[:, 1])
    st1 = static_tensor(data, 1, dev) if net is not None else None
    T = anom.shape[0]
    for t in starts:
        leads = [k for k in range(1, L + 1) if t + k < T]
        x0 = anom[t]
        pc0 = np.nan_to_num(x0[lim.cells] - lim.mean) @ lim.eofs.T
        for k in leads:
            o = anom[t + k]
            methods["persistence"].add(k - 1, x0, o)
            methods["damped_persistence"].add(k - 1, x0 * r ** k, o)
            f = np.full_like(x0, np.nan)
            f[lim.cells] = (pc0 @ props[k - 1].T) @ lim.eofs + lim.mean
            methods["lim"].add(k - 1, f, o)
        if net is None:
            continue
        K = len(leads)
        win = slice(t - h + 1, t + K + 1)
        state = torch.as_tensor(np.asarray(data.anom[win][:, data.index(cfg.state_vars)])
                                / data.std[data.index(cfg.state_vars), None], device=dev)[None]
        forc = apply_forcing_mode(np.asarray(data.anom[win][:, fi]) / data.std[fi, None], h,
                                  cfg.forcing_mode)
        forc = torch.as_tensor(np.nan_to_num(forc), device=dev)[None]
        seas = torch.as_tensor(season[win], device=dev)[None]
        with torch.no_grad():
            pred = net(state.float(), forc.float(), seas, st1, rollout=K)[0, :, 0].cpu().numpy() * std
        for k in leads:
            methods["network"].add(k - 1, pred[k - 1], anom[t + k])
        if diff is not None:
            ens = []
            for m in range(members):
                g = torch.Generator(device=dev).manual_seed(1000 * int(t) + m)

                def residual_fn(x_hat, k, c, g=g):
                    ctx = diff.context(x_hat, c["hist"][:, -1], c["forcing"], c["static"], c["season"])
                    return diff.sample(ctx, n_steps=cfg.sample_steps, generator=g)

                with torch.no_grad():
                    p = net(state.float(), forc.float(), seas, st1, rollout=K, mode="reencode",
                            residual_fn=residual_fn)
                ens.append(p[0, :, 0].cpu().numpy() * std)
            ens = np.stack(ens)                                  # [M, K, N]
            for k in leads:
                o = anom[t + k]
                e = ens[:, k - 1]
                methods["ensemble_mean"].add(k - 1, e.mean(0), o)
                ok = np.isfinite(o) & np.isfinite(e).all(0)
                spread[k - 1] += np.mean(e[:, ok].var(0, ddof=1)) if members > 1 else 0.0
                # CRPS of the ensemble (energy form), mean over ocean cells
                t1 = np.mean(np.abs(e[:, ok] - o[ok]), axis=0)
                t2 = np.mean(np.abs(e[:, None, ok] - e[None, :, ok]), axis=(0, 1))
                crps[k - 1] += float(np.mean(t1 - 0.5 * t2))
                ncount[k - 1] += 1

    res = {"years": list(years), "level": cfg.level, "n_starts": int(len(starts)),
           "forcing_mode": cfg.forcing_mode, "detrend": bool(data.stats.get("detrend", False)),
           "lead_pentads": list(range(1, L + 1)), "lim_explained_variance": float(lim.explained),
           "lim_unstable": lim.unstable, "operator": cfg.operator, "widths": list(cfg.widths),
           "params": (sum(p.numel() for p in net.parameters() if p.requires_grad)
                      if net is not None else None),
           "methods": {m: a.result() for m, a in methods.items()}}
    if diff is not None:
        res["ensemble"] = {"members": members,
                           "spread": np.sqrt(spread / np.maximum(ncount, 1)).tolist(),
                           "crps": (crps / np.maximum(ncount, 1)).tolist()}
    path = out / f"scores_{years[0]}_{years[1]}.json"
    path.write_text(json.dumps(res, indent=1))
    return res, path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config")
    p.add_argument("--years", type=int, nargs=2, default=None)
    p.add_argument("--members", type=int, default=None)
    p.add_argument("--max-starts", type=int, default=None)
    a = p.parse_args(argv)
    cfg = Config.load(a.config)
    res, path = evaluate(cfg, a.years or cfg.test_years,
                         cfg.members if a.members is None else a.members, a.max_starts)
    for m, s in res["methods"].items():
        k = [0, 5, 17, 35, 72]
        k = [i for i in k if i < len(s["rmse"])]
        print(f"{m:20s} RMSE(K) at leads {[i + 1 for i in k]}: "
              + " ".join(f"{s['rmse'][i]:.3f}" for i in k)
              + "  Nino3.4 r: " + " ".join(f"{s['nino34_corr'][i]:.2f}" for i in k))
    print(path)


if __name__ == "__main__":
    sys.exit(main())
