#!/bin/bash
# Test scores of the main text (three seeds).
cd "$(dirname "$0")"
PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405} python reconstruct.py --seeds 0 1 2 --runs pix gcn:N16 gat:N16 gcn:N32 gat:N32 flat:N32 heal:G1:N16 heal:G1:N32 heal:G4:N16 >> main.log 2>&1
echo MAIN_DONE >> main.log
