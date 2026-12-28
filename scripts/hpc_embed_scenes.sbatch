#!/bin/bash
# Token shards straight from UTM products (healpix_ai.embedding.sentinel2_utm), 8 jobs of 4 cores.
#   HAI_ENV=... HAI_SRC=... sbatch scripts/hpc_embed_scenes.sbatch config.yaml scenes.jsonl --images 48
# About 90 s and 75 MB per scene of 48 images.  Scenes already done are skipped: resubmit as is after a failure.
#SBATCH --job-name=hpxemb-utm
#SBATCH --partition=cpu
#SBATCH --array=0-7
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/utm_%A_%a.log
set -euo pipefail
: "${HAI_ENV:?}" "${HAI_SRC:?}"
export PYTHONPATH="$HAI_SRC:${PYTHONPATH:-}" OMP_NUM_THREADS=1
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR GDAL_HTTP_MAX_RETRY=5 GDAL_HTTP_RETRY_DELAY=3
"$HAI_ENV/bin/python" -W ignore -m healpix_ai.embedding.sentinel2_utm "$1" --scenes "$2" \
  --workers "$SLURM_CPUS_PER_TASK" --part "$SLURM_ARRAY_TASK_ID" --parts "$SLURM_ARRAY_TASK_COUNT" "${@:3}"
