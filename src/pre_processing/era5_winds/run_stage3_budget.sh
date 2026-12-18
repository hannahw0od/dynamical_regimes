#!/bin/bash
#SBATCH --job-name=era5_stage3
#SBATCH --output=slurm_dump/stage3_%j.out
#SBATCH --error=slurm_dump/stage3_%j.err
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask

# STAGE 3: momentum budget on a 1 deg grid 
# (run after stage 2, and after get_surface_geopotential.py has been run once).
#
# Memory: holds every variable at 1 deg for all pentads and levels (~40 GB).

set -euo pipefail

module load jaspy

echo "Started: $(date)"
python stage3_momentum_budget.py
echo "Finished: $(date)"
