"""Paired block bootstrap over the test years of the saved test predictions.

For each run runs/<name>_pred_test.npy (anamorphosed prediction of the test months, saved by
reconstruct.py) the error map in K^2 is rebuilt as in reconstruct.mse_pred (inverse anamorphosis,
ocean cells, the first test month not scored). The 108 scored months, February 2016 to January
2025, form nine blocks of twelve consecutive months, each containing every calendar month once;
a resample draws nine blocks with replacement, so the score (mean over the months) keeps the
per-calendar-month weighting of the paper.

Output (bootstrap.json and printed table), for the pairs given on the command line:
* test MSE of each model (mean over its seeds) and its 95 % bootstrap interval;
* paired difference A - B, its 95 % interval and the fraction of resamples where A < B;
* the nine yearly differences A - B;
* R^2 pooled over each latitude band (band MSE over band mean squared truth, as in
  skill_maps.py and the latitude-band table), with intervals.

    python bootstrap.py --tag a100 --pairs heal_G1_N16:flat_N16 heal_G1_N32:flat_N32
"""

import argparse
import glob
import json
import os

import numpy as np

import reconstruct as E

BANDS = [("|lat|<10", 0, 10), ("10-30", 10, 30), ("30-60", 30, 60), (">60", 60, 90)]


def month_errors(D, name):
    """[108, K_ocean] squared error in K^2 for the seeds of <name>, mean over seeds; truth [108, K]."""
    xs, ys, ms = D["test"]
    m = D["mask"] > 0
    inv = D["inv"]
    T = inv(ys[1:, 0][:, m])
    files = sorted(glob.glob(os.path.join(E.OUT, name.replace("SEED", "s*") + "_pred_test.npy")))
    assert files, name
    err = np.mean([(inv(np.load(f).astype(np.float32)[1:][:, m]) - T) ** 2 for f in files], 0)
    return err, T, len(files)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="a100")
    p.add_argument("--pairs", nargs="+", required=True, help="A:B, run names without seed and tag")
    p.add_argument("--n", type=int, default=10000)
    a = p.parse_args()
    E.NSIDE = 32
    D = E.load_indep()
    import healpy as hp
    m = D["mask"] > 0
    lat = 90 - np.degrees(hp.pix2ang(32, np.arange(m.size), nest=True)[0])[m]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 9, size=(a.n, 9))
    rows = (idx[:, :, None] * 12 + np.arange(12)).reshape(a.n, -1)        # [n, 108] resampled months

    cache, out = {}, {"tag": a.tag, "n_resamples": a.n, "models": {}, "pairs": {}}

    def get(n):
        if n not in cache:
            e, T, ns = month_errors(D, "%s_SEED_%s" % (n, a.tag))
            mse_t = e.mean(1)                                    # [108] ocean-mean error per month
            y2 = T ** 2
            boot = mse_t[rows].mean(1)
            band, band_ci = {}, {}
            for b, lo, hi in BANDS:
                c = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
                r2 = lambda r: float(1 - e[r][:, c].mean() / y2[r][:, c].mean())
                band[b] = r2(np.arange(108))
                bb = [r2(rows[i]) for i in range(0, a.n, 20)]    # 500 resamples for the bands
                band_ci[b] = [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]
            cache[n] = dict(mse_t=mse_t, boot=boot, e=e, y2=y2)
            out["models"][n] = dict(seeds=ns, mse=float(mse_t.mean()),
                                    ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                    band_r2=band, band_r2_ci95=band_ci)
        return cache[n]

    for pr in a.pairs:
        A, B = pr.split(":")
        ga, gb = get(A), get(B)
        d = ga["mse_t"] - gb["mse_t"]
        bd = d[rows].mean(1)
        yearly = d.reshape(9, 12).mean(1)
        band_d = {}
        for b, lo, hi in BANDS:
            c = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
            f = lambda g, r: 1 - g["e"][r][:, c].mean() / g["y2"][r][:, c].mean()
            dd = [f(ga, rows[i]) - f(gb, rows[i]) for i in range(0, a.n, 20)]
            band_d[b] = [float(f(ga, np.arange(108)) - f(gb, np.arange(108))),
                         float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
        out["pairs"][pr] = dict(diff=float(d.mean()), ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                                frac_A_better=float(np.mean(bd < 0)), yearly=[float(v) for v in yearly],
                                years_A_better=int(np.sum(yearly < 0)), band_r2_diff=band_d)
    for n, v in out["models"].items():
        print("%-14s seeds %d  MSE %.4f [%.4f, %.4f]  band R2 %s" % (
            n, v["seeds"], v["mse"], *v["ci95"],
            " ".join("%s %.2f [%.2f,%.2f]" % (b, v["band_r2"][b], *v["band_r2_ci95"][b]) for b, _, _ in BANDS)))
    for pr, v in out["pairs"].items():
        print("%-28s diff %.4f [%.4f, %.4f]  P(A<B) %.3f  years A better %d/9  yearly %s" % (
            pr, v["diff"], *v["ci95"], v["frac_A_better"], v["years_A_better"],
            " ".join("%.3f" % y for y in v["yearly"])))
        print("    band dR2 " + " ".join("%s %.3f [%.3f,%.3f]" % (b, *v["band_r2_diff"][b]) for b, _, _ in BANDS))
    json.dump(out, open(os.path.join(E.HERE, "bootstrap_%s.json" % a.tag), "w"), indent=1)


if __name__ == "__main__":
    main()
