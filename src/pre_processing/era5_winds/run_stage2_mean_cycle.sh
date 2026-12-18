#!/bin/bash
#SBATCH --job-name=era5_stage2
#SBATCH --output=slurm_dump/stage2_%j.out
#SBATCH --error=slurm_dump/stage2_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask

# STAGE 2: average each pentad over all the years (run after every stage-1 year has finished).
#
# Submit from this folder:
#     sbatch run_stage2_mean_cycle.sh
#
# It stops with an error listing what is missing if any year is incomplete.

set -euo pipefail

module load jaspy

echo "Started: $(date)"
python stage2_mean_pentad_cycle.py
echo "Finished: $(date)"
