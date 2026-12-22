"""How far the arithmetic mean of the monthly RMS wind components is from a rotation invariant.

The frame controls (--iso-squares) replace u~10 and v~10 (channels 1 and 3) by their arithmetic
mean m1 = (u~ + v~) / 2. The invariant under a rotation of the wind is the quadratic mean
m2 = sqrt((u~^2 + v~^2) / 2), and 1 - m1 / m2 = 1 - sqrt(1 - (u~ - v~)^2 / (2 (u~^2 + v~^2))).
Prints the distribution of this relative gap over the ocean cells and the months of each set.

    python rms_mean_check.py      (numpy; reads <set>_heal_32.npy next to the script)
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for s in ("train", "valid", "test"):
    a = np.load(os.path.join(HERE, "%s_heal_32.npy" % s)).astype(np.float64)
    ocean = np.isfinite(a[:, -1]).all(0)
    u, v = a[:, 1][:, ocean], a[:, 3][:, ocean]
    gap = 1.0 - 0.5 * (u + v) / np.sqrt(0.5 * (u ** 2 + v ** 2))
    r = np.maximum(u, v) / np.minimum(u, v)
    print("%-5s months %d ocean cells %d  gap median %.4f mean %.4f p95 %.4f p99 %.4f max %.4f  ratio median %.2f p95 %.2f" % (
        s, a.shape[0], ocean.sum(), np.median(gap), gap.mean(), *np.percentile(gap, [95, 99]), gap.max(),
        np.median(r), np.percentile(r, 95)), flush=True)
