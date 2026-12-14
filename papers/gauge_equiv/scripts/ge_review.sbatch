#!/bin/bash
# Gauge_Equiv, response to the review of 2026-12-14: one array task per experiment, seeds 0 1 2.
#   sbatch --array=0-6%4 ge_review.sbatch
#SBATCH --job-name=ge-review
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_review_%A_%a.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra
PY=/work/jmdeloui/ha-bench/venv/bin/python
R="$PY reconstruct.py --seeds 0 1 2"
nvidia-smi -L
case $SLURM_ARRAY_TASK_ID in
0)  # sensitivity to the trend removed (the quadratic one is the a100 runs)
    for t in lin none global; do $R --trend $t --tag a100 --runs heal:G1:N16 flat:N16; done ;;
1)  # GCN with a separate weight for the cell: SST and synthetic targets
    $R --tag a100 --runs gcns:N16 gcns:N32 gcns:N64
    $R --target curl --tag curl --runs gcns:N16 gcns:N64 gcn:N16 heal:G1:N16
    $R --target lap --tag lap --runs gcns:N16 gcns:N64 gcn:N16 heal:G1:N16 ;;
2)  # graph networks trained three times longer
    $R --epochs 300 --tag ep300 --runs gcn:N32 gat:N32 ;;
3)  # phi frame turned by a constant angle (90: permutation of the weights, a control)
    $R --tag a100 --runs heal:G1:N16:rot15 heal:G1:N16:rot30 heal:G1:N16:rot45 heal:G1:N16:rot90 ;;
4)  # frame turned by A cos(colatitude): smooth, not aligned with the local east
    $R --tag a100 --runs heal:G1:N16:lat45 heal:G1:N16:lat90 heal:G1:N16:lat180 ;;
5)  # per-pixel MLPs, and the other networks of the main table with the new scores
    $R --tag a100 --runs mlp:N64 mlpc:N64 pix heal:G2:N16 heal:G4:N8 heal:G4:N16 gcn:N16 gat:N16 ;;
6)  # nside 64 with the planar network at equal depth
    $R --nside 64 --tag n64 --runs heal:G1:N16 flat:N16:L5 flat:N16 ;;
esac
echo TASK_DONE
