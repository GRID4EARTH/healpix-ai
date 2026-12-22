#!/bin/bash
# Controls of the appendix (run on NVIDIA A100, one command per control, three seeds).
cd "$(dirname "$0")"
export PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405}
FOUR="heal:G1:N16 flat:N16 gcn:N16 gat:N16"
python reconstruct.py --seeds 0 1 2 --iso-squares --tag iso --runs heal:G1:N16 heal:G1:N16:pref0_90 flat:N16 gcn:N16
python reconstruct.py --seeds 0 1 2 --iso-squares --rotate --tag rot --runs heal:G1:N16 heal:G1:N16:pref90_0 flat:N16 gcn:N16
python reconstruct.py --seeds 0 1 2 --iso-squares --rotate-roundtrip --tag rt --runs heal:G1:N16 flat:N16 gcn:N16
python reconstruct.py --seeds 0 1 2 --target curl --tag curl --runs $FOUR gcn:N64 gat:N64
python reconstruct.py --seeds 0 1 2 --target lap --tag lap --runs $FOUR gcn:N64 gat:N64
for y in 10 20 40; do python reconstruct.py --seeds 0 1 2 --train-years $y --tag y$y --runs $FOUR; done
python reconstruct.py --seeds 0 1 2 --nside 64 --tag n64 --runs $FOUR
