#!/bin/bash
# ERA5 daily means on HEALPix levels 7 and 5, one array task per year.
#   sbatch --array=1979-2025%6 scripts/hpc_era5.sbatch
# Environment: HAI_ENV (a venv or conda env with numpy, requests, numcodecs, healpix-geo),
# HAI_SRC (this repository), HAI_DATA (output; on $SCRATCH: about 150 GB for 1979-2025).
# Optional: HAI_DAYS (only the first N days, for a test, into a separate HAI_DATA).
# The job is network-bound (16 download threads); 4 cores are enough.
#SBATCH --job-name=era5hp
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/era5hp_%a.log
set -euo pipefail
: "${HAI_ENV:?}" "${HAI_SRC:?}" "${HAI_DATA:?}"
export PYTHONPATH="$HAI_SRC:${PYTHONPATH:-}"
export HTTPS_PROXY=${HTTPS_PROXY:-http://proxy.local:8080} https_proxy=${https_proxy:-http://proxy.local:8080}
mkdir -p "$HAI_DATA"
df -h "$HAI_DATA" | tail -1
"$HAI_ENV/bin/python" -m healpix_ai.era5.fetch --out "$HAI_DATA" --year "$SLURM_ARRAY_TASK_ID" \
    --levels 7 5 --workers 16 ${HAI_DAYS:+--days $HAI_DAYS}
