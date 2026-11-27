#!/bin/bash
# Operator sweep: one array task per config line of <list> (train, then evaluate on the test years).
#   sbatch --array=1-21%2 scripts/hpc_sweep.sbatch runs/sweep_L5/list.txt
# Resumable: training restarts from <out_dir>/forecaster_last.pt, evaluation is skipped if done.
#SBATCH --job-name=hai-sw
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/sweep_%A_%a.log
set -euo pipefail
: "${HAI_ENV:?}" "${HAI_SRC:?}"
export PYTHONPATH="$HAI_SRC:${PYTHONPATH:-}"
CFG=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "config $CFG"
nvidia-smi -L
OUT=$("$HAI_ENV/bin/python" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['out_dir'])" "$CFG")
if [ ! -f "$OUT/train_done" ]; then
  "$HAI_ENV/bin/python" -m healpix_ai.train "$CFG" --stage forecaster
  touch "$OUT/train_done"
fi
ls "$OUT"/scores_*.json >/dev/null 2>&1 || "$HAI_ENV/bin/python" -m healpix_ai.evaluate "$CFG"
