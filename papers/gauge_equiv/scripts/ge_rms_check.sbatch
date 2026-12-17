#!/bin/bash
# Gauge_Equiv: distance of the arithmetic mean of the RMS wind channels from the rotation invariant (rms_mean_check.py)
#SBATCH --job-name=ge-rms
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/jmdeloui/healpix-ai/logs/ge_rms_%j.log
cd $SCRATCH/healpix-ai/gauge_equiv/scripts
/work/jmdeloui/ha-bench/venv/bin/python rms_mean_check.py
echo TASK_DONE
