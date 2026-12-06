cd "$(dirname "$0")"
PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405} python egu_indep.py --protocol indep --seeds 0 1 2 --runs pix gcn:N16 gat:N16 flat:N32 heal:G1:N16 heal:G1:N32 heal:G4:N16 >> egu_indep.log 2>&1
PYTHONPATH=${HA_EGU:-$PWD/../egu2026} python egu_indep.py --protocol indep --seeds 0 1 2 --runs hai:16-32-64-128:k3:g1:smooth:l2 hai:8-16-32:k5:g1:maxpool:l2 >> egu_indep.log 2>&1
echo CHAIN_DONE >> egu_indep.log
