#!/bin/bash
# ERA5 daily means on HEALPix levels 7 and 5, one array task per year.
#   sbatch --array=1979-2025%8 scripts/hpc_era5.sbatch
# Environment: HAI_ENV (a venv with numpy, requests, numcodecs, healpix-geo),
# HAI_SRC (this repository), HAI_DATA (output; on $SCRATCH: about 170 GB for 1979-2025).
#SBATCH --job-name=era5hp
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/era5hp_%a.log
set -euo pipefail
: "${HAI_ENV:?}" "${HAI_SRC:?}" "${HAI_DATA:?}"
source "$HAI_ENV/bin/activate"
export PYTHONPATH="$HAI_SRC:${PYTHONPATH:-}"
export HTTPS_PROXY=${HTTPS_PROXY:-http://proxy.local:8080} https_proxy=${https_proxy:-http://proxy.local:8080}
df -h "$HAI_DATA" | tail -1
python -m healpix_ai.era5.fetch --out "$HAI_DATA" --year "$SLURM_ARRAY_TASK_ID" --levels 7 5 --workers 16
