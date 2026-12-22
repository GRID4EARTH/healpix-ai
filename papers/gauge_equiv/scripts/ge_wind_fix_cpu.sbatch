#!/bin/bash
# Gauge_Equiv, supplement S4 and S6 rerun with the corrected wind orientation
# (reconstruct.py MIRROR = True: the input grids store phi = -longitude, so east = -e_phi).
# Same 18 runs as ge_wind_fix.sh, one run per array task on the cpu partition.
#   sbatch ge_wind_fix_cpu.sbatch
#SBATCH --job-name=ge-windfix
#SBATCH --partition=cpu
#SBATCH --array=0-17
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_windfix_%A_%a.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=/work/jmdeloui/ha-bench/venv/bin/python
ROT="--rotate --tag rot2"
case $SLURM_ARRAY_TASK_ID in
  0|1|2)    S=$SLURM_ARRAY_TASK_ID;        A="$ROT --runs heal:G1:N16" ;;
  3|4|5)    S=$((SLURM_ARRAY_TASK_ID-3));  A="$ROT --runs flat:N16" ;;
  6|7|8)    S=$((SLURM_ARRAY_TASK_ID-6));  A="$ROT --runs heal:G1:N16:pref90_0" ;;
  9|10|11)  S=$((SLURM_ARRAY_TASK_ID-9));  A="$ROT --runs gcn:N16" ;;
  12|13|14) S=$((SLURM_ARRAY_TASK_ID-12)); A="--wind-frame cosmo --tag isowf2 --runs heal:G1:N16:cosmo" ;;
  15|16|17) S=$((SLURM_ARRAY_TASK_ID-15)); A="--wind-frame projected_ref --tag isowf2 --runs heal:G1:N16:projected_ref" ;;
esac
$PY reconstruct.py --iso-squares --seeds $S $A
echo TASK_DONE
