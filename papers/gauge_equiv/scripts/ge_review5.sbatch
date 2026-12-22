#!/bin/bash
# Gauge_Equiv, fifth review (2026-12-16), one run per array task on the cpu partition. In the
# frames turned by A cos(colatitude) (section 5c) the wind stayed east-north, so the kernel-wind
# angle also varied with latitude. Tasks 0-8: those frames with the u~, v~ mean (tag iso, the
# baseline of this control); tasks 9-17: the same with the wind in the kernel frame (tag isowf2);
# tasks 18-20: rotated physics, phi kernel, wind left in the frame of the physics (tag rot3).
#   sbatch ge_review5.sbatch ; sbatch --dependency=afterany:<id> ge_scores_windfix.sbatch
#SBATCH --job-name=ge-review5
#SBATCH --partition=cpu
#SBATCH --array=0-20
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_review5_%A_%a.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/work/jmdeloui/ha-bench/venv/bin/python
T=$SLURM_ARRAY_TASK_ID; S=$((T % 3))
LATS=(lat45 lat90 lat180)
if [ $T -lt 9 ]; then
  $PY reconstruct.py --iso-squares --seeds $S --tag iso --runs heal:G1:N16:${LATS[$((T / 3))]}
elif [ $T -lt 18 ]; then
  L=${LATS[$(((T - 9) / 3))]}
  $PY reconstruct.py --iso-squares --seeds $S --wind-frame $L --tag isowf2 --runs heal:G1:N16:$L
else
  $PY reconstruct.py --iso-squares --seeds $S --rotate --rotate-physwind --tag rot3 --runs heal:G1:N16
fi
echo TASK_DONE
