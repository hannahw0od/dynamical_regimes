#!/bin/bash
#SBATCH --job-name=imerg
#SBATCH --output=slurm_dump/imerg_%j.out
#SBATCH --error=slurm_dump/imerg_%j.err
#SBATCH --time=02:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask

set -euo pipefail

module load jaspy

export OMP_NUM_THREADS=1

year=2009

echo "Started: $(date)"
echo "Running year: $year"

python rainfall_pentads.py "$year"

echo "Finished: $(date)"
