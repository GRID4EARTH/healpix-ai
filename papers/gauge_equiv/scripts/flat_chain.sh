#!/bin/bash
# EGU flat (FlatAutoEncoder fc16-32-64-128 k5 max, best of the EGU flat sweep, 0.2162) on both protocols
cd "$(dirname "$0")"
while pgrep -f indep_chain.sh > /dev/null; do sleep 60; done
export PYTHONPATH=${HA_EGU:-$PWD/../egu2026}
S=hflat:16-32-64-128:k5:max
echo FLAT_START >> egu_flat.log
python egu_indep.py --protocol egu --seeds 42 --runs $S --epochs 50 --lr 3e-4 --weight-decay 3e-3 --tag egucfg >> egu_flat.log 2>&1
python egu_indep.py --protocol indep --seeds 0 1 2 --runs $S --lr 3e-4 --weight-decay 3e-3 --tag egucfg >> egu_flat.log 2>&1
python egu_indep.py --protocol indep --seeds 0 1 2 --runs $S >> egu_flat.log 2>&1
echo FLAT_DONE >> egu_flat.log
