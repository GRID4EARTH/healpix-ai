"""Scores on the unclipped anomaly for runs whose test prediction was saved.

For each runs/<name>_pred_test.npy (anamorphosed prediction of the test months, saved by
reconstruct.py) the scores of reconstruct.scores are computed against the unclipped SST anomaly
in K, on the 108 scored months and the ocean cells: MSE, R^2 about the mean of the truth, skill
against a zero anomaly, the split of the MSE into the squared time-mean error per cell and the
variance in time of the error, and the share of the truth clipped by the anamorphosis.

    python rescore.py --tag a100            (writes rescore_a100.json and prints one line per model)
"""

import argparse
import collections
import glob
import json
import os

import numpy as np

import reconstruct as E


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="a100")
    p.add_argument("--iso-squares", action="store_true")
    p.add_argument("--wind-frame", default="")
    a = p.parse_args()
    E.NSIDE, E.ISO, E.WIND_FRAME = 32, a.iso_squares, a.wind_frame
    D = E.load_indep()
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(E.OUT, "*_%s_pred_test.npy" % a.tag))):
        name = os.path.basename(f)[:-len("_pred_test.npy")]
        model = name[:name.rindex("_s")]
        by[model].append(E.scores(np.load(f).astype(np.float32), D["raw"]["test"], D["inv"], D["mask"], D["clip"]))
    out = {}
    for model, rows in by.items():
        out[model] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out[model]["seeds"] = len(rows)
        v = out[model]
        print("%-28s n %d  mse %.4f (clipped target %.4f)  R2 %.3f  SS0 %.3f  bias2 %.4f  fluct %.4f  "
              "R2_fluct %.3f  clipped %.2f %% of values, %.2f %% of power" % (
                  model, len(rows), v["mse"], v["mse_clipped_target"], v["r2"], v["ss0"], v["bias2"], v["fluct"],
                  v["r2_fluct"], 100 * v["clip_frac"], 100 * v["clip_var_frac"]))
    json.dump(out, open(os.path.join(E.HERE, "rescore_%s.json" % a.tag), "w"), indent=1)


if __name__ == "__main__":
    main()
