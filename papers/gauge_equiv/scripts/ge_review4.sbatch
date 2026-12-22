#!/bin/bash
# Gauge_Equiv, fourth review (2026-12-16), one run per array task on the cpu partition:
# tasks 0-23, Table 4 with the true curl of the wind (tag curl2; the runs tagged curl used a
# target with the wrong sign of one term, now --target shear); tasks 24-26, rotated physics
# with the frame aligned with it and the wind left in that frame (tag rot3, supplement S4).
#   sbatch ge_review4.sbatch ; sbatch --dependency=afterany:<id> ge_scores_windfix.sbatch
#SBATCH --job-name=ge-review4
#SBATCH --partition=cpu
#SBATCH --array=0-26
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_review4_%A_%a.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/work/jmdeloui/ha-bench/venv/bin/python
T=$SLURM_ARRAY_TASK_ID; S=$((T % 3))
SPECS=(heal:G1:N16 flat:N16 gcn:N16 gcn:N64 gcns:N16 gcns:N64 gat:N16 gat:N64)
if [ $T -lt 24 ]; then
  $PY reconstruct.py --seeds $S --target curl --tag curl2 --runs ${SPECS[$((T / 3))]}
else
  $PY reconstruct.py --iso-squares --seeds $S --rotate --rotate-physwind --tag rot3 --runs heal:G1:N16:pref90_0
fi
echo TASK_DONE
