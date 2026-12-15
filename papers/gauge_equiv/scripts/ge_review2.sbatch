#!/bin/bash
# Gauge_Equiv, second review (2026-12-15): main conclusions under the global quadratic trend,
# GCN+, GAT, frame turned by 90 cos(colatitude) and per-pixel MLP with position, seeds 0 1 2,
# then the scores and paired bootstrap of every group (review_scores.json).
#   sbatch ge_review2.sbatch
#SBATCH --job-name=ge-review2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_review2_%j.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra
PY=/work/jmdeloui/ha-bench/venv/bin/python
nvidia-smi -L
$PY reconstruct.py --seeds 0 1 2 --trend global --tag a100 --runs gcns:N16 gat:N16 heal:G1:N16:lat90 mlpc:N64
$PY review_scores.py
echo TASK_DONE