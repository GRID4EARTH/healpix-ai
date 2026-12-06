#!/bin/bash
# EGU GNN (HealPixGNNAutoEncoder fc16-..-256 gcn max hop2 ori8, best of the EGU gnn sweep 0.2298) + wider graphs of ours
cd "$(dirname "$0")"
echo GNN_START >> egu_gnn.log
S=hgnn:16-32-64-128-256:gcn:max
PYTHONPATH=${HA_EGU:-$PWD/../egu2026} python egu_indep.py --protocol egu --seeds 42 --runs $S --lr 1e-3 --tag egucfg >> egu_gnn.log 2>&1
PYTHONPATH=${HA_EGU:-$PWD/../egu2026} python egu_indep.py --protocol indep --seeds 0 1 2 --runs $S --lr 1e-3 --tag egucfg >> egu_gnn.log 2>&1
PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405} python egu_indep.py --protocol indep --seeds 0 1 2 --runs gat:N32 gcn:N32 >> egu_gnn.log 2>&1
echo GNN_DONE >> egu_gnn.log
