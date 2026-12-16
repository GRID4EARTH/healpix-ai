#!/bin/bash
# Gauge_Equiv, sixth review (2026-12-16), one run per array task on the cpu partition, eight seeds
# on one hardware for the frame controls with the u~, v~ mean:
# tasks 0-47, east-north wind (tag isoc): phi, phi turned by A cos(colatitude), phi turned by
#   90 sin(colatitude) cos(longitude) (lon90: smooth, no singularity, depends on longitude), planar;
# tasks 48-79, the turned frames with the wind in the kernel frame (tag isowfc);
# tasks 80-99, seeds 3-7 of the rotated physics: phi and aligned kernel, with the wind of the grid
#   (tag rot2) and with the wind of the physics (tag rot3).
#   sbatch ge_review6.sbatch ; sbatch --dependency=afterany:<id> ge_scores_windfix.sbatch
#SBATCH --job-name=ge-review6
#SBATCH --partition=cpu
#SBATCH --array=0-99
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_review6_%A_%a.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/work/jmdeloui/ha-bench/venv/bin/python
T=$SLURM_ARRAY_TASK_ID
EN=(heal:G1:N16 heal:G1:N16:lat45 heal:G1:N16:lat90 heal:G1:N16:lat180 heal:G1:N16:lon90 flat:N16)
WF=(lat45 lat90 lat180 lon90)
RT=("--tag rot2 --runs heal:G1:N16" "--tag rot2 --runs heal:G1:N16:pref90_0"
    "--rotate-physwind --tag rot3 --runs heal:G1:N16" "--rotate-physwind --tag rot3 --runs heal:G1:N16:pref90_0")
if [ $T -lt 48 ]; then
  $PY reconstruct.py --iso-squares --seeds $((T % 8)) --tag isoc --runs ${EN[$((T / 8))]}
elif [ $T -lt 80 ]; then
  U=$((T - 48)); L=${WF[$((U / 8))]}
  $PY reconstruct.py --iso-squares --seeds $((U % 8)) --wind-frame $L --tag isowfc --runs heal:G1:N16:$L
else
  U=$((T - 80))
  $PY reconstruct.py --iso-squares --seeds $((3 + U % 5)) --rotate ${RT[$((U / 5))]}
fi
echo TASK_DONE
