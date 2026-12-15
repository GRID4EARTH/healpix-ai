#!/bin/bash
# Gauge_Equiv, December 2026: the two controls that turn the wind vector, rerun after the fix of
# the mirrored grids (reconstruct.MIRROR, check_wind_mirror.py). 18 runs, seeds 0 1 2:
#   rotated physics (supplement S4), tag rot2: local-frame phi, local-frame aligned with the
#   rotated pole (pref90_0), planar, GCN;
#   wind in the kernel frame (supplement S6), tag isowf2: cosmo and projected_ref.
# Run on garoupe (3 T4) as one part per GPU:  CUDA_VISIBLE_DEVICES=k bash ge_wind_fix.sh k
set -uo pipefail
R="python reconstruct.py --iso-squares"
case "$1" in
0) $R --seeds 0 1 2 --rotate --tag rot2 --runs heal:G1:N16 flat:N16
   $R --seeds 0 --wind-frame projected_ref --tag isowf2 --runs heal:G1:N16:projected_ref ;;
1) $R --seeds 0 1 2 --rotate --tag rot2 --runs heal:G1:N16:pref90_0 gcn:N16
   $R --seeds 1 --wind-frame projected_ref --tag isowf2 --runs heal:G1:N16:projected_ref ;;
2) $R --seeds 0 1 2 --wind-frame cosmo --tag isowf2 --runs heal:G1:N16:cosmo
   $R --seeds 2 --wind-frame projected_ref --tag isowf2 --runs heal:G1:N16:projected_ref ;;
esac
echo PART_DONE $1
