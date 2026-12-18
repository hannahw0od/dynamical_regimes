#!/bin/bash
#SBATCH --job-name=era5_stage4
#SBATCH --output=slurm_dump/stage4_%j.out
#SBATCH --error=slurm_dump/stage4_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask

# STAGE 4: one clustering CSV per level from the 1 deg budget
#
# Submit from this folder:
#     sbatch run_stage4_csv.sh                                  every level
#     sbatch run_stage4_csv.sh --levels 850 500 200             chosen levels

# Note for all levels jobs take longer than specifying 1 level

set -euo pipefail

module load jaspy

echo "Started: $(date)"

# This ensures all command-line arguments are passed to stage4_netcdf_to_csv.py
python stage4_netcdf_to_csv.py "$@"

echo "Finished: $(date)"
