#!/bin/bash
# Train on one A100 of hpc.
#   sbatch scripts/hpc_train.sbatch configs/L7.yaml forecaster
#   sbatch scripts/hpc_train.sbatch configs/L7.yaml diffusion
#   sbatch scripts/hpc_train.sbatch configs/L7.yaml evaluate
# Training resumes from <out_dir>/*_last.pt, so a job killed at its time limit is resubmitted as is.
#SBATCH --job-name=hai
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/hai_%j.log
set -euo pipefail
: "${HAI_ENV:?}" "${HAI_SRC:?}"
CONFIG=$1; STAGE=${2:-forecaster}
source "$HAI_ENV/bin/activate"
export PYTHONPATH="$HAI_SRC:${PYTHONPATH:-}"
nvidia-smi -L
if [ "$STAGE" = evaluate ]; then
  python -m healpix_ai.evaluate "$CONFIG"
else
  python -m healpix_ai.train "$CONFIG" --stage "$STAGE"
fi
