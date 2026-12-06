cd "$(dirname "$0")"
for s in 42 0; do
PYTHONPATH=${HA_EGU:-$PWD/../egu2026} python egu_align.py --seeds $s --runs hai:16-32-64-128:k3:g1:smooth:l2 hai:8-16-32:k5:g1:maxpool:l2 >> egu_align.log 2>&1
PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405} python egu_align.py --seeds $s --runs pix gcn:N16 gat:N16 flat:N32 heal:G1:N16 heal:G1:N32 heal:G4:N16 >> egu_align.log 2>&1
done
echo CHAIN_DONE >> egu_align.log
