#!/bin/bash
# Train an embedder on one A100, then evaluate it.
#   HAI_ENV=... HAI_SRC=... sbatch scripts/hpc_embed_train.sbatch config.yaml [train options]
# Resumes from <out_dir>/last.pt: a job killed at its time limit is resubmitted as is.
#SBATCH --job-name=hpxemb
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=logs/embed_%j.log
set -euo pipefail
: "${HAI_ENV:?}" "${HAI_SRC:?}"
export PYTHONPATH="$HAI_SRC:${PYTHONPATH:-}" OMP_NUM_THREADS=1
nvidia-smi -L
"$HAI_ENV/bin/python" -m healpix_ai.embedding.train "$@"
OUT=$("$HAI_ENV/bin/python" -c "import sys; from healpix_ai.embedding import EmbedConfig; print(EmbedConfig.load(sys.argv[1]).out_dir)" "$1")
"$HAI_ENV/bin/python" -m healpix_ai.embedding.evaluate "$OUT/embedder.pt" --label "${LABEL:-worldcover}"
