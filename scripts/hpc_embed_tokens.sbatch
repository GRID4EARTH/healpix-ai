#!/bin/bash
# Token shards from HEALPix stores, 8 jobs of 4 cores.
#   HAI_ENV=... HAI_SRC=... sbatch scripts/hpc_embed_tokens.sbatch config.yaml stores.txt storage_options.json
# Stores already done are skipped: resubmit as is after a failure.
#SBATCH --job-name=hpxemb-tok
#SBATCH --partition=cpu
#SBATCH --array=0-7
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/tok_%A_%a.log
set -euo pipefail
: "${HAI_ENV:?}" "${HAI_SRC:?}"
export PYTHONPATH="$HAI_SRC:${PYTHONPATH:-}" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR GDAL_HTTP_MAX_RETRY=5 GDAL_HTTP_RETRY_DELAY=3
"$HAI_ENV/bin/python" -m healpix_ai.embedding.sentinel2 "$1" --stores "$2" --storage-options "$3" \
  --part "$SLURM_ARRAY_TASK_ID" --parts "$SLURM_ARRAY_TASK_COUNT" ${@:4}
