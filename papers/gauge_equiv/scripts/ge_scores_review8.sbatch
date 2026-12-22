#!/bin/bash
# Gauge_Equiv: scores and paired bootstrap of every group (review_scores.json), run after the
# corrected rotated-physics and wind-in-kernel-frame runs of ge_review7.sbatch, with the direct contrasts between the turns with longitude and with latitude (group c8 only, merged into the file).
#   sbatch --dependency=afterany:<array job> ge_scores_windfix.sbatch
#SBATCH --job-name=ge-scores
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_scores_%j.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra PYTHONUNBUFFERED=1
PY=/work/jmdeloui/ha-bench/venv/bin/python
$PY review_scores.py --only c8
echo TASK_DONE
