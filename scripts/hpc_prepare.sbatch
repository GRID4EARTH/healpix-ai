#!/bin/bash
# Pentads, climatology (train 1979-2010) and anomalies at levels 5 then 7.
#   sbatch scripts/hpc_prepare.sbatch
# Same environment variables as hpc_era5.sbatch.  Writes next to the daily files:
# about 3.5 GB at level 5 and 55 GB at level 7.
#SBATCH --job-name=hai-prep
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/prepare_%j.log
set -euo pipefail
: "${HAI_ENV:?}" "${HAI_SRC:?}" "${HAI_DATA:?}"
export PYTHONPATH="$HAI_SRC:${PYTHONPATH:-}"
for L in ${HAI_LEVELS:-5 7}; do
  "$HAI_ENV/bin/python" -m healpix_ai.data.prepare --raw "$HAI_DATA" --level "$L" \
      --years 1979 2025 --train 1979 2010 ${HAI_PREP_ARGS:-}
done
df -h "$HAI_DATA" | tail -1
