#!/bin/bash
#SBATCH --job-name=era5_stage1
#SBATCH --output=slurm_dump/stage1_%A_%a.out
#SBATCH --error=slurm_dump/stage1_%A_%a.err
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask
#SBATCH --array=2001-2021%5

# STAGE 1: one array task per year. The task number IS the year.
# Downloads hourly u, v, w, z (+ products for the eddies) and saves 73 pentad files.
#
#     sbatch --array=2020 run_stage1_download.sh      just one year (do this first)
#     sbatch run_stage1_download.sh                   all years 2001-2021



set -euo pipefail

module load jaspy

year=$SLURM_ARRAY_TASK_ID

echo "Started: $(date)"
echo "Running year: $year with $SLURM_CPUS_PER_TASK workers"

python stage1_download_pentads.py --year "$year" --workers "$SLURM_CPUS_PER_TASK"

echo "Finished: $(date)"
