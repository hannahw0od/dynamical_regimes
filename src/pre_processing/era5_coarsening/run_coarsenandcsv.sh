#!/bin/bash
#SBATCH --job-name=era5_coarsen
#SBATCH --output=slurm_dump/coarsen_%j.out
#SBATCH --error=slurm_dump/coarsen_%j.err
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask

# STAGE 4: one clustering CSV per level from the 1 deg budget
#
# Submit from this folder:
#     sbatch run_coarsenandcsv.sh                                  every level
#     sbatch run_coarsenandcsv.sh --levels 850 500 200             chosen levels

# Note for all levels jobs take longer than specifying 1 level

set -euo pipefail

module load jaspy

echo "Started: $(date)"

# This ensures all command-line arguments are passed to coarsen_and_csv.py
python coarsen_and_csv.py "$@"

echo "Finished: $(date)"
