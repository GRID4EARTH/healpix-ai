"""E1: parameter-efficiency sweep of the Healpix_UNET families (Pareto fronts).

Run from scripts/, with data_path set in ../data_prep/CNN_ecmwf-HEAL.ipynb (README, "Data"):

    python e1_pareto.py --families heal heal4 gcn gat flat --N 4 8 16 32 64 128 --seeds 0 1 2

Protocol (identical for every family):
- data: the cells of CNN_ecmwf-HEAL.ipynb that build x/y_train, x/y_valid, x/y_test,
  executed as they are, with nside = 32 (train 1940-2005, valid 2006-2015, test 2016-2025);
- model: the U-Net of the family with N channels at every level (log2(nside) levels);
- training: Adam, lr with linear warm-up (3 epochs) then cosine decay, batch 16,
  loss = common_loss; the weights of the epoch with the lowest VALID loss are kept;
- scores on TEST only: temporal_loss, RMSE per lead on ocean cells (dem < 0), and the
  same RMSE for persistence (the SST of the last input month repeated over the 12 leads).
One JSON per run in runs_e1/ (skipped if present: the sweep resumes).
"""

import argparse
import copy
import json
import math
import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
OUT = os.path.join(HERE, "runs_e1")
NOTEBOOK = os.path.join(HERE, "..", "data_prep", "CNN_ecmwf-HEAL.ipynb")
SKIP_CELLS = {6, 7, 8}          # convolution demos of the notebook
MAX_N = {"heal4": 64, "heal": 128, "flat": 128}           # 4 gauges x 128 channels does not fit in 96 GB at batch 16
TAU = 10.0                      # lead weighting exp(-k/TAU) of the notebooks' temporal_loss


def common_loss(pred, y):
    """The notebooks' temporal_loss, on HEALPix cells, identical for every family."""
    k = torch.arange(pred.shape[1], device=pred.device, dtype=torch.float32)
    w = torch.exp(-k / TAU).view(1, -1, 1)
    return (w * (pred - y).pow(2)).mean()


class FlatOnHealpix(torch.nn.Module):
    """Planar U-Net seen from HEALPix: HEALPix -> lat/lon grid -> U-Net -> HEALPix."""

    def __init__(self, inner, nside, device):
        super().__init__()
        from Healpix2grid import HealpixNestToRingGrid, RingGridToHealpixNest
        self.inner = inner
        self.to_grid = HealpixNestToRingGrid(nside, W=8 * nside, flip_lon=True).to(device)
        self.to_nest = (inner.to_nest if hasattr(inner, "to_nest")
                        else RingGridToHealpixNest(nside, W=8 * nside, flip_lon=True).to(device))

    def forward(self, x):
        return self.to_nest(self.inner(self.to_grid(x)))


def strip_magics(src):
    return "\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("!", "%")))


def build_data(nside, last_cell=30, notebook=NOTEBOOK):
    with open(notebook, encoding="utf-8") as f:
        nb = json.load(f)
    ns = {"__name__": "e1data"}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code" or i in SKIP_CELLS or i > last_cell:
            continue
        src = "".join(c["source"])
        if src.strip().startswith("nside"):
            src = "nside=%d" % nside
        exec(compile(strip_magics(src), "nb_cell_%d" % i, "exec"), ns)
    need = ["x_train", "y_train", "x_valid", "y_valid", "x_test", "y_test", "test_map",
            "tab", "nchan", "ntime_step", "dem", "nside"]
    missing = [k for k in need if k not in ns]
    if missing:
        raise RuntimeError("notebook cells did not define %s" % missing)
    if ns["nside"] != nside:
        raise RuntimeError("nside is %s, expected %d" % (ns["nside"], nside))
    out = {k: (np.asarray(ns[k], dtype=np.float32) if k.startswith(("x_", "y_")) else ns[k])
           for k in need}
    ns.clear()                  # drop the notebook intermediates (zarr, float64 maps)
    import gc
    gc.collect()
    return out


def make_model(family, N, d, device):
    nside = d["nside"]
    L = int(round(math.log2(nside)))
    feats = [N] * L
    common = dict(in_channels=d["x_train"].shape[1], out_channels=12, feature_channels=feats,
                  vars_per_t=(d["nchan"] + 2 * d["ntime_step"] - 1) // d["ntime_step"],
                  time_steps=d["ntime_step"], residual_clip=4.0, tau=10.0, gate_scale=1.0,
                  device=device)
    base = np.arange(12 * nside ** 2)
    if family in ("heal", "heal4"):
        from UNetSST_HealpixGeo import UNetSST_HealpixGeo
        return UNetSST_HealpixGeo(base_cell_ids=base, nside=nside, down_mode="smooth",
                                  kernel_sz=3, n_gauges=4 if family == "heal4" else 1,
                                  weight_norm="l2", **common)
    if family == "gcn":
        from UNetSST_HealpixGCN import UNetSST_HealpixGCN
        return UNetSST_HealpixGCN(base_cell_ids=base, nside=nside, down_mode="smooth",
                                  weight_norm="l2", **common)
    if family == "gat":
        from UNetSST_HealpixGAT import UNetSST_HealpixGAT
        return UNetSST_HealpixGAT(base_cell_ids=base, nside=nside, down_mode="smooth",
                                  gat_heads=4, groups=4, **common)
    if family == "flat":
        from UNetSST_FlatRect import UNetSST_FlatRect
        return FlatOnHealpix(UNetSST_FlatRect(nside=nside, kernel_size=3, **common), nside, device)
    raise ValueError(family)


@torch.no_grad()
def predict(model, x, bs):
    model.eval()
    return torch.cat([model(x[i:i + bs]) for i in range(0, x.shape[0], bs)])


@torch.no_grad()
def mean_loss(model, x, y, bs):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, x.shape[0], bs):
        tot += common_loss(model(x[i:i + bs]), y[i:i + bs]).item() * len(x[i:i + bs])
        n += len(x[i:i + bs])
    return tot / max(n, 1)


def lead_rmse(pred, y, ocean):
    d = (pred - y)[..., ocean]
    return np.sqrt(np.nanmean(d ** 2, axis=(0, 2))).tolist()


def run_one(family, N, seed, d, T, args, device):
    name = "%s_N%d_s%d" % (family, N, seed)
    path = os.path.join(OUT, name + ".json")
    if os.path.exists(path):
        print("skip", name, flush=True)
        return
    if N > MAX_N.get(family, 10 ** 9):
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(family, N, d, device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    xt, yt, xv, yv, xs, ys = T
    Ntr = xt.shape[0]
    steps = args.epochs * math.ceil(Ntr / args.batch)
    warm = 3 * math.ceil(Ntr / args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))
    best, best_state, best_ep, hist = float("inf"), None, -1, {"train": [], "valid": []}
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(Ntr, device=device)
        tl, nb = 0.0, 0
        for i in range(0, Ntr, args.batch):
            idx = perm[i:i + args.batch]
            loss = common_loss(model(xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
            nb += 1
        vl = mean_loss(model, xv, yv, args.batch)
        hist["train"].append(tl / nb)
        hist["valid"].append(vl)
        if vl < best:
            best, best_ep, best_state = vl, ep, copy.deepcopy(model.state_dict())
        if ep % 10 == 0 or ep == args.epochs - 1:
            print("%s ep %d train %.4f valid %.4f (best %.4f @%d) %.0fs" % (
                name, ep, tl / nb, vl, best, best_ep, time.time() - t0), flush=True)
        if args.time_only:
            break
    model.load_state_dict(best_state)
    test_loss = mean_loss(model, xs, ys, args.batch)
    pred = predict(model, xs, args.batch).float().cpu().numpy()
    y = ys.float().cpu().numpy()
    ocean = d["dem"] < 0
    pers = np.repeat(d["pers_test"][:, None], 12, axis=1)
    res = dict(family=family, N=N, seed=seed, nside=d["nside"], params=int(n_par),
               epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay, batch=args.batch,
               best_epoch=best_ep, valid_loss=best, test_loss=test_loss,
               test_rmse_lead=lead_rmse(pred, y, ocean),
               persistence_rmse_lead=lead_rmse(pers, y, ocean),
               seconds=time.time() - t0, history=hist,
               torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    if args.time_only:
        print("TIME", name, "params", n_par, "one epoch %.1fs" % res["seconds"], flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    tmp = path + ".tmp"
    json.dump(res, open(tmp, "w"))
    os.replace(tmp, path)
    np.save(os.path.join(OUT, name + "_pred_test.npy"), pred.astype(np.float32))
    print("DONE %s params %d valid %.4f test %.4f rmse(l1,l6,l12) %.3f %.3f %.3f pers %.3f %.3f %.3f" % (
        name, n_par, best, test_loss, *[res["test_rmse_lead"][k] for k in (0, 5, 11)],
        *[res["persistence_rmse_lead"][k] for k in (0, 5, 11)]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--families", nargs="+", default=["heal", "heal4", "gcn", "gat", "flat"])
    p.add_argument("--N", nargs="+", type=int, default=[4, 8, 16, 32, 64, 128])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--nside", type=int, default=32)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--time-only", action="store_true", help="one epoch per config, print its time")
    p.add_argument("--notebook", default=NOTEBOOK, help="notebook whose data cells build the arrays")
    args = p.parse_args()
    args.notebook = os.path.abspath(args.notebook)      # before the change of directory
    os.chdir(HERE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = build_data(args.nside, notebook=args.notebook)
    # persistence: SST (last variable) of the last input month of each test sample
    lag = d["tab"][-1]
    d["pers_test"] = np.stack([d["test_map"][k + lag, -1] for k in range(d["x_test"].shape[0])])
    T = [torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
         for a in (d["x_train"], d["y_train"], d["x_valid"], d["y_valid"], d["x_test"], d["y_test"])]
    print("data", [tuple(t.shape) for t in T], "device", device, flush=True)
    for seed in args.seeds:
        for N in args.N:
            for fam in args.families:
                try:
                    run_one(fam, N, seed, d, T, args, device)
                except Exception as e:   # one failed config must not stop the sweep
                    print("FAILED %s N%d s%d: %r" % (fam, N, seed, e), flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
