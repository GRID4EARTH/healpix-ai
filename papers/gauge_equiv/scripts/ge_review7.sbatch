#!/bin/bash
# Gauge_Equiv, seventh review (2026-12-17), one run per array task on the cpu partition, eight seeds:
# tasks 0-23, main protocol with separate u~, v~ (tag main8): phi, phi turned by 90 cos(colatitude), planar;
# tasks 24-47, u~, v~ mean, east-north wind (tag isoc): phi turned by 45 sin(colatitude) cos(longitude)
#   (lon45), by +90 / -90 degrees north / south of the equator (stp90: latitude only, discontinuous)
#   and by a constant 90 degrees (rot90);
# tasks 48-71, the same three frames with the wind in the kernel frame (tag isowfc);
# tasks 72-76, seeds 3-7 of the planar network on the rotated physics (tag rot2).
#   sbatch ge_review7.sbatch ; sbatch --dependency=afterany:<id> ge_scores_review7.sbatch
#SBATCH --job-name=ge-review7
#SBATCH --partition=cpu
#SBATCH --array=0-76
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_review7_%A_%a.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/work/jmdeloui/ha-bench/venv/bin/python
T=$SLURM_ARRAY_TASK_ID
M8=(heal:G1:N16 heal:G1:N16:lat90 flat:N16)
FR=(lon45 stp90 rot90)
if [ $T -lt 24 ]; then
  $PY reconstruct.py --seeds $((T % 8)) --tag main8 --runs ${M8[$((T / 8))]}
elif [ $T -lt 48 ]; then
  U=$((T - 24))
  $PY reconstruct.py --iso-squares --seeds $((U % 8)) --tag isoc --runs heal:G1:N16:${FR[$((U / 8))]}
elif [ $T -lt 72 ]; then
  U=$((T - 48)); L=${FR[$((U / 8))]}
  $PY reconstruct.py --iso-squares --seeds $((U % 8)) --wind-frame $L --tag isowfc --runs heal:G1:N16:$L
else
  $PY reconstruct.py --iso-squares --seeds $((T - 69)) --rotate --tag rot2 --runs flat:N16
fi
echo TASK_DONE
