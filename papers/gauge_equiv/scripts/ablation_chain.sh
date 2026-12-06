#!/bin/bash
cd "$(dirname "$0")"
while ! grep -q PARETO_DONE egu_pareto.log; do sleep 60; done
PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405} python egu_indep.py --protocol indep --seeds 0 1 2 --runs heal:G1:N16:k5 heal:G1:N16:maxpool heal:G1:N16:l1 heal:G1:N16:projected_ref heal:G1:N16:cosmo >> egu_ablation.log 2>&1
PYTHONPATH=${HA_EGU:-$PWD/../egu2026} python egu_indep.py --protocol indep --seeds 0 1 2 --lr 1e-3 --tag egucfg --runs hgnn:16-32-64-128-256:gcn:max:noori >> egu_ablation.log 2>&1
echo ABL_DONE >> egu_ablation.log
