"""Scores of the revision (December 2026) for every run whose test prediction was saved.

For each group of runs (directory, tag, data options) the unclipped test anomaly is rebuilt with
reconstruct.load_indep and the options that change the target (nside, trend, synthetic target,
rotation); the options that change only the inputs (iso squares, wind frame, train years) do
not matter here. Per run, reconstruct.scores gives the MSE on the unclipped anomaly, R^2, the
split MSE = bias^2 + fluct and the R^2 of the fluctuations. As a check, the MSE on the clipped
target is compared with mse_pred_test of the run JSON (same months, same cells).

A paired block bootstrap over the nine test years (blocks of twelve months, as bootstrap.py)
then gives, for the pairs below, the difference of MSE and of R^2 of the fluctuations with
95 % intervals, and the R^2 by latitude band (band MSE over band mean square truth).

    python review_scores.py [--n 2000]        -> review_scores.json
"""

import argparse
import collections
import glob
import json
import os

import healpy as hp
import numpy as np

import reconstruct as E

E1 = os.path.join(os.environ.get("SCRATCH", ""), "healpix-ai/e1/Healpix_UNET/Notebooks/runs_indep")
GROUPS = [   # (label, directory, tag, options that change the target)
    ("main", "runs", "a100", {}), ("trend_lin", "runs_lin", "a100", {"TREND": "lin"}),
    ("trend_none", "runs_none", "a100", {"TREND": "none"}), ("trend_global", "runs_global", "a100", {"TREND": "global"}),
    ("ep300", "runs", "ep300", {}), ("iso", "runs", "iso", {}), ("isowf", "runs", "isowf", {}),
    ("curl", "runs", "curl", {"TARGET": "shear"}), ("lap", "runs", "lap", {"TARGET": "lap"}),
    ("n64", "runs", "n64", {"NSIDE": 64}),
    ("e1_curl", E1, "curl", {"TARGET": "shear"}), ("e1_lap", E1, "lap", {"TARGET": "lap"}),
    ("e1_iso", E1, "iso", {}), ("e1_n64", E1, "n64", {"NSIDE": 64}),
    ("e1_rot", E1, "rot", {"ISO": True, "ROTATE": True}), ("e1_rt", E1, "rt", {"ISO": True, "ROUNDTRIP": True}),
    ("e1_y10", E1, "y10", {}), ("e1_y20", E1, "y20", {}), ("e1_y40", E1, "y40", {}),
    # after the fix of the wind rotation on the mirrored grids (reconstruct.MIRROR), ge_wind_fix_cpu.sbatch
    ("rot2", "runs", "rot2", {"ISO": True, "ROTATE": True}), ("isowf2", "runs", "isowf2", {}),
    # true curl of the wind, and rotated physics with the wind left in the frame of the physics
    ("curl2", "runs", "curl2", {"TARGET": "curl"}), ("rot3", "runs", "rot3", {"ISO": True, "ROTATE": True}),
    # replicate of rot2 and isowf2 on three T4 GPUs (ge_wind_fix.sh)
    ("rot2_t4", "runs_t4", "rot2", {"ISO": True, "ROTATE": True}), ("isowf2_t4", "runs_t4", "isowf2", {}),
    # eight seeds on cpus (ge_review6.sbatch). A tuple of tags pools them in one group, the models
    # of every tag but the first being named <model>@<tag>, so that they can be paired.
    ("c8", "runs", ("isoc", "isowfc"), {}), ("rotc", "runs", ("rot2", "rot3"), {"ISO": True, "ROTATE": True}),
    # main protocol (separate u~, v~) with eight seeds on cpus (ge_review7.sbatch)
    ("m8", "runs", "main8", {}),
]
PAIRS = {"main": ["heal_G1_N16:flat_N16", "heal_G1_N32:flat_N32", "heal_G1_N16:gcn_N32", "heal_G1_N16:gat_N32",
                  "heal_G1_N16:heal_G1_N16_rot45", "heal_G1_N16:heal_G1_N16_lat90", "heal_G1_N16_lat90:flat_N16",
                  "heal_G1_N16:heal_G2_N16", "heal_G1_N16:heal_G4_N8", "gcns_N16:gcn_N16", "heal_G1_N16:mlpc_N64"],
         "trend_lin": ["heal_G1_N16:flat_N16"], "trend_none": ["heal_G1_N16:flat_N16"],
         "trend_global": ["heal_G1_N16:flat_N16", "heal_G1_N16:gcns_N16", "heal_G1_N16:gat_N16",
                          "heal_G1_N16:heal_G1_N16_lat90", "heal_G1_N16_lat90:flat_N16", "heal_G1_N16:mlpc_N64"], "n64": ["heal_G1_N16:flat_N16", "heal_G1_N16:flat_N16_L5"],
         "iso": ["heal_G1_N16:flat_N16"] + [a % l for l in ("lat45", "lat90", "lat180") for a in ("heal_G1_N16:heal_G1_N16_%s", "heal_G1_N16_%s:flat_N16")],
         "c8": ["heal_G1_N16:flat_N16"] + [a % (l, l) for l in ("lat45", "lat90", "lat180", "lon90", "lon45", "stp90", "rot90") for a in (
             "heal_G1_N16:heal_G1_N16_%s%.0s", "heal_G1_N16:heal_G1_N16_%s@isowfc%.0s", "heal_G1_N16_%s@isowfc:heal_G1_N16_%s",
             "heal_G1_N16_%s@isowfc:flat_N16%.0s")] + [
             # direct contrasts, wind in the kernel frame: turn with longitude against turn with latitude
             "heal_G1_N16_lon%d@isowfc:heal_G1_N16_lat%d@isowfc" % ab for ab in ((45, 45), (90, 90), (45, 180), (90, 180))],
         "rotc": ["heal_G1_N16:flat_N16", "heal_G1_N16_pref90_0@rot3:heal_G1_N16", "heal_G1_N16_pref90_0:heal_G1_N16",
                  "heal_G1_N16@rot3:heal_G1_N16", "heal_G1_N16_pref90_0@rot3:heal_G1_N16_pref90_0",
                  "heal_G1_N16_pref90_0@rot3:flat_N16"],
         "m8": ["heal_G1_N16:flat_N16", "heal_G1_N16:heal_G1_N16_lat90", "heal_G1_N16_lat90:flat_N16"],
         "rot2": ["heal_G1_N16:flat_N16", "heal_G1_N16_pref90_0:heal_G1_N16", "heal_G1_N16_pref90_0:flat_N16"]}
EXTRA = {"c8": 4}                # trailing pairs added after the first scoring (see boot_pairs)
HIER = ("c8", "rotc", "m8")   # groups whose intervals also resample the seeds (hierarchical bootstrap)
BANDS = [("|lat|<10", 0, 10), ("10-30", 10, 30), ("30-60", 30, 60), (">60", 60, 90)]
DEFAULT = dict(TREND="quad", NSIDE=32, ISO=False, ROTATE=False, ROUNDTRIP=False, WIND_FRAME="", TARGET="sst")


def load(opts):
    for k, v in {**DEFAULT, **opts}.items():
        setattr(E, k, v)
    return E.load_indep()


def boot_pairs(D, preds, pairs, n, rng, hier=False, extra=0):
    """Paired block bootstrap: dMSE and dR2_fluct with 95 % intervals, band R^2 per model.
    The last `extra` pairs were added after the first scoring: the state of the generator is put
    back after them, so that the groups scored next draw the same resamples as before."""
    m = D["mask"] > 0
    y = D["raw"]["test"][1:][:, m].astype(np.float64)                     # [108, K]
    lat = 90 - np.degrees(hp.pix2ang(E.NSIDE, np.arange(m.size), nest=True)[0])[m]
    err = {k: np.stack([D["inv"](p[1:][:, m]).astype(np.float64) - y for p in v]) for k, v in preds.items()}
    rows = (rng.integers(0, 9, size=(n, 9))[:, :, None] * 12 + np.arange(12)).reshape(n, -1)
    rows = np.vstack([np.arange(108)[None], rows])                       # row 0: the sample itself

    def stats(e, r):                                                     # e [S, 108, K]
        es, yr = e[:, r], y[r]
        mse = (es ** 2).mean((1, 2))
        fl = mse - (es.mean(1) ** 2).mean(1)
        return mse, 1 - fl / yr.var(0).mean()                              # per seed, [S] each

    out, band = {}, {}
    state = None
    for ip, pr in enumerate(pairs):
        if extra and ip == len(pairs) - extra:
            state = rng.bit_generator.state
        a, b = pr.split(":")
        if a not in err or b not in err:
            continue
        sa, sb = (np.array([stats(err[k], r) for r in rows]) for k in (a, b))   # [R, 2, S]
        d_mse, d_r2f = sa[:, 0].mean(1) - sb[:, 0].mean(1), sa[:, 1].mean(1) - sb[:, 1].mean(1)
        if hier:   # seeds of each model resampled with replacement together with the years
            ma, mb = (err[a] ** 2).mean(2), (err[b] ** 2).mean(2)            # [S, 108] monthly MSE of each seed
            h, h2 = [], []
            for i, r in enumerate(rows[1:], 1):                              # same draws as before: a, then b
                ia, ib = rng.integers(0, len(ma), len(ma)), rng.integers(0, len(mb), len(mb))
                h.append(ma[ia][:, r].mean() - mb[ib][:, r].mean())
                h2.append(sa[i, 1, ia].mean() - sb[i, 1, ib].mean())     # R^2 of the fluctuations, seeds resampled
        out[pr] = dict(d_mse=float(d_mse[0]), d_mse_ci=[float(np.percentile(d_mse[1:], q)) for q in (2.5, 97.5)],
                       d_r2_fluct=float(d_r2f[0]), d_r2_fluct_ci=[float(np.percentile(d_r2f[1:], q)) for q in (2.5, 97.5)],
                       frac_a_better=float(np.mean(d_mse[1:] < 0)),
                       **({"d_mse_ci_hier": [float(np.percentile(h, q)) for q in (2.5, 97.5)],
                           "d_r2_fluct_ci_hier": [float(np.percentile(h2, q)) for q in (2.5, 97.5)]} if hier else {}),
                       years_a_better=int(np.sum(((err[a] ** 2).mean((0, 2)) - (err[b] ** 2).mean((0, 2))).reshape(9, 12).mean(1) < 0)))
        for k in (a, b):
            if k in band:
                continue
            band[k] = {}
            for name, lo, hi in BANDS:
                c = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
                f = lambda r: 1 - (err[k][:, r][:, :, c] ** 2).mean() / (y[r][:, c] ** 2).mean()
                v = [f(r) for r in rows[::10]]
                band[k][name] = [float(f(rows[0])), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5))]
        for name, lo, hi in BANDS:
            c = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
            f = lambda k, r: 1 - (err[k][:, r][:, :, c] ** 2).mean() / (y[r][:, c] ** 2).mean()
            dv = [f(a, r) - f(b, r) for r in rows[::10]]
            out[pr].setdefault("band_d_r2", {})[name] = [float(dv[0]), float(np.percentile(dv[1:], 2.5)),
                                                         float(np.percentile(dv[1:], 97.5))]
        out[pr]["cells_per_band"] = {name: int(((np.abs(lat) >= lo) & (np.abs(lat) < hi)).sum()) for name, lo, hi in BANDS}
    if state is not None:
        rng.bit_generator.state = state
    return out, band


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--only", nargs="*", default=None, help="score these groups only and merge them into review_scores.json")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    out = os.path.join(E.HERE, "review_scores.json")
    res = {"groups": {}, "bootstrap": {}, "bands": {}, "check_max_abs_diff_clipped_vs_json": 0.0}
    if a.only and os.path.exists(out):
        res = json.load(open(out))
    for label, d, tag, opts in GROUPS:
        if a.only and label not in a.only:
            continue
        d = d if os.path.isabs(d) else os.path.join(E.HERE, d)
        tags = (tag,) if isinstance(tag, str) else tag
        files = [(f, t) for t in tags for f in sorted(glob.glob(os.path.join(d, "*_%s_pred_test.npy" % t)))]
        if not files:
            print("no runs for", label)
            continue
        D = load(opts)
        by, preds = collections.defaultdict(list), collections.defaultdict(list)
        for f, t in files:
            name = os.path.basename(f)[:-len("_%s_pred_test.npy" % t)]
            model = name[:name.rindex("_s")] + ("" if t == tags[0] else "@" + t)
            P = np.load(f).astype(np.float32)
            sc = E.scores(P, D["raw"]["test"], D["inv"], D["mask"], D["clip"])
            js = f.replace("_pred_test.npy", ".json")
            if os.path.exists(js):
                j = json.load(open(js))
                sc["json_mse_pred_test"] = j["mse_pred_test"]
                sc["params"] = j["params"]
                dd = abs(sc["mse_clipped_target"] - j["mse_pred_test"])
                res["check_max_abs_diff_clipped_vs_json"] = max(res["check_max_abs_diff_clipped_vs_json"], dd)
            by[model].append(sc)
            preds[model].append(P)
        g = {}
        for model, rows in sorted(by.items()):
            v = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            for k in ("mse", "r2", "r2_fluct"):
                v[k + "_min"], v[k + "_max"] = (float(f([r[k] for r in rows])) for f in (np.min, np.max))
            v["seeds"] = len(rows)
            v["mse_seeds"] = [float(r["mse"]) for r in rows]
            g[model] = v
            print("%-12s %-22s n%d mse %.4f [%.4f-%.4f] (json %.4f) sem %.4f r2 %.3f bias2 %.4f fluct %.4f r2_fluct %.3f" % (
                label, model, len(rows), v["mse"], v["mse_min"], v["mse_max"], v.get("json_mse_pred_test", np.nan),
                np.std(v["mse_seeds"], ddof=1) / len(rows) ** 0.5 if len(rows) > 1 else np.nan,
                v["r2"], v["bias2"], v["fluct"], v["r2_fluct"]), flush=True)
        res["groups"][label] = g
        if label in PAIRS:
            b, band = boot_pairs(D, preds, PAIRS[label], a.n, rng, hier=label in HIER, extra=EXTRA.get(label, 0))
            res["bootstrap"][label], res["bands"][label] = b, band
            for pr, v in b.items():
                if "d_mse_ci_hier" in v:
                    print("  hier %-12s %-32s dMSE %.4f [%.4f, %.4f] dR2f %.4f [%.4f, %.4f]" % (
                        label, pr, v["d_mse"], *v["d_mse_ci_hier"], v["d_r2_fluct"], *v["d_r2_fluct_ci_hier"]), flush=True)
                print("  boot %-12s %-32s dMSE %.4f [%.4f, %.4f] dR2f %.3f [%.3f, %.3f] years %d/9 bands %s" % (
                    label, pr, v["d_mse"], *v["d_mse_ci"], v["d_r2_fluct"], *v["d_r2_fluct_ci"], v["years_a_better"],
                    " ".join("%s %.3f [%.3f,%.3f]" % (k, *w) for k, w in v["band_d_r2"].items())), flush=True)
    print("check: max |MSE on clipped target - JSON mse_pred_test| = %.2e" % res["check_max_abs_diff_clipped_vs_json"])
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
