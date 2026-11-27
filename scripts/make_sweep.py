"""Configs of the operator sweep (paper experiment E3): one YAML per family, width and seed.

    python scripts/make_sweep.py --base configs/debug_L5.yaml --out runs/sweep_L5 \
        --data-root $SCRATCH/healpix-ai/era5hp --seeds 0

Writes <out>/<operator>_w<w>_s<seed>.yaml and <out>/list.txt (one config per line,
the order of the Slurm array).  Every config is the base one with: the operator,
widths [w, 2w, 3w], the seed, its own out_dir, and a shorter rollout curriculum
that still ends on 36-pentad (6-month) rollouts.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import yaml

from healpix_ai.config import Config

GRID = {
    "gauge": [4, 8, 16, 32],
    "flat": [4, 8, 16, 32],
    "gcn": [4, 8, 16, 32, 64],
    "gat": [4, 8, 16, 32, 64],
    "healpix-ai": [8, 16, 32],
}
SCHEDULE = [[0, 1], [3, 2], [6, 4], [10, 8], [15, 16], [22, 36]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="configs/debug_L5.yaml")
    p.add_argument("--out", default="runs/sweep_L5")
    p.add_argument("--data-root", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    base = asdict(Config.load(a.base))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for seed in a.seeds:
        for op, ws in GRID.items():
            for w in ws:
                c = dict(base, operator=op, widths=[w, 2 * w, 3 * w], seed=seed, epochs=a.epochs,
                         rollout_schedule=SCHEDULE, data_root=a.data_root, amp=True,
                         out_dir=str(out / f"{op}_w{w}_s{seed}"))
                path = out / f"{op}_w{w}_s{seed}.yaml"
                path.write_text(yaml.safe_dump(c, sort_keys=False))
                lines.append(str(path))
    (out / "list.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} configs in {out}/list.txt")


if __name__ == "__main__":
    main()
