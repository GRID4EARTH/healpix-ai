#!/bin/bash
# Ablations of the gauge network (G=1, N=16), three seeds.
cd "$(dirname "$0")"
PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405} python reconstruct.py --seeds 0 1 2 --runs heal:G1:N16:k5 heal:G1:N16:maxpool heal:G1:N16:l1 heal:G1:N16:projected_ref heal:G1:N16:cosmo >> ablation.log 2>&1
echo ABL_DONE >> ablation.log
