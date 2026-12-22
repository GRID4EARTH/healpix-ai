"""Where the test SST anomaly leaves the range of the training anomalies.

The first runs (parameter scan, ablations) are scored against the anomaly clipped at the
global extremes of the training anomalies (section 4b of the paper). This script finds the
test values outside that range for the trend removals of the paper, says where and when they
are (latitude, coast, sea ice, year), how far outside, and how much of the MSE of the
local-frame and planar networks (N=16, A100 reruns) they carry.

    python clip_check.py   -> clip_check.json
"""
import json
import os

import healpy as hp
import numpy as np

import reconstruct as E

RUNS = {"quad": "runs", "lin": "runs_lin", "global": "runs_global"}
MODELS = ("heal_G1_N16", "flat_N16")


def check(trend):
    E.TREND = trend
    D = E.load_indep()
    m = D["mask"] > 0
    nside = E.NSIDE
    y = D["raw"]["test"][1:][:, m].astype(np.float64)          # [108, K] scored months, K
    lo, hi = D["clip"]
    bad = (y < lo) | (y > hi)
    pix = np.arange(m.size)[m]
    th, ph = hp.pix2ang(nside, pix, nest=True)
    lat = 90 - np.degrees(th)
    lon = (180 - np.degrees(ph)) % 360 - 180                   # the input grids store phi = -longitude
    nb = hp.get_all_neighbours(nside, pix, nest=True)            # [8, K], -1 if none
    coast = np.array([(~m[n[n >= 0]]).any() for n in nb.T])
    sst_tr = np.load(os.path.join(E.HERE, "train_heal_%d.npy" % nside))[:, -1][:, m]
    ice = np.nanmin(sst_tr, 0) < 271.65                         # reaches the freezing point in training
    t, k = np.nonzero(bad)
    month = t + 1                                               # row 0 of the test set is January 2016
    year = 2016 + month // 12
    excess = np.where(y[t, k] > hi, y[t, k] - hi, y[t, k] - lo)
    res = dict(trend=trend, clip=[lo, hi], n_values=int(y.size), n_out=int(bad.sum()),
               frac_out=float(bad.mean()), n_above=int((y > hi).sum()), n_below=int((y < lo).sum()),
               n_cells=int(len(set(k.tolist()))),
               excess_K=dict(zip(("min", "median", "p90", "max"),
                                 map(float, np.percentile(np.abs(excess), [0, 50, 90, 100])))) if t.size else {},
               lat_bands={b: int(((np.abs(lat[k]) >= a) & (np.abs(lat[k]) < c)).sum())
                          for b, a, c in (("|lat|<10", 0, 10), ("10-30", 10, 30), ("30-60", 30, 60), (">60", 60, 91))},
               coastal=int(coast[k].sum()), sea_ice=int(ice[k].sum()),
               years={int(v): int((year == v).sum()) for v in np.unique(year)})
    cells = {}
    for kk in k:
        cells[int(kk)] = cells.get(int(kk), 0) + 1
    res["top_cells"] = [dict(lat=round(float(lat[c]), 1), lon=round(float(lon[c]), 1), n=n,
                             coast=bool(coast[c]), ice=bool(ice[c]),
                             max_anom=round(float(np.abs(y[:, c]).max()), 2))
                        for c, n in sorted(cells.items(), key=lambda x: -x[1])[:15]]
    yc = np.clip(y, lo, hi)
    res["mse"] = {}
    for name in MODELS:
        errs = []
        for s in (0, 1, 2):
            f = os.path.join(E.HERE, RUNS[trend], "%s_s%d_a100_pred_test.npy" % (name, s))
            if os.path.exists(f):
                P = np.load(f).astype(np.float32)
                errs.append(D["inv"](P[1:][:, m]).astype(np.float64) - y)
        if not errs:
            continue
        e = np.stack(errs)
        res["mse"][name] = dict(unclipped=float((e ** 2).mean()),
                                clipped_target=float(((e + y - yc) ** 2).mean()),
                                share_from_out_values=float((e[:, bad] ** 2).sum() / (e ** 2).sum()))
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    out = [check(tr) for tr in ("quad", "lin", "global")]
    json.dump(out, open(os.path.join(E.HERE, "clip_check.json"), "w"), indent=1)
    print("CLIP_DONE", flush=True)
