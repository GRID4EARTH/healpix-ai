#!/bin/bash
# Gauge_Equiv, third review (2026-12-15): where the test anomaly leaves the range of the
# training anomalies (clip_check.json), and Fig. 4 rebuilt from the A100 reruns with the
# unclipped anomaly and the S0 labels (figs/fig5_maps_indep.pdf).
#   sbatch ge_review3.sbatch
#SBATCH --job-name=ge-review3
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_review3_%j.log
set -uo pipefail
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
export MPLBACKEND=Agg XDG_CACHE_HOME=$SCRATCH/healpix-ai/cache TRITON_CACHE_DIR=$SCRATCH/healpix-ai/cache/triton HEALPIXCONV_CACHE=$SCRATCH/healpix-ai/cache/hpc
export PYTHONPATH=$SCRATCH/healpix-ai/ha_1d20405:$SCRATCH/healpix-ai/extra
PY=/work/jmdeloui/ha-bench/venv/bin/python
$PY clip_check.py
$PY skill_maps.py
echo TASK_DONE
