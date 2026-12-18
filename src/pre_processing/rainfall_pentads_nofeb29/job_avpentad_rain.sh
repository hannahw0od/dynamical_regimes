#!/bin/bash
#SBATCH --job-name=monthly_rain
#SBATCH --output=slurm_dump/rain.out
#SBATCH --error=slurm_dump/rain.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask

set -euo pipefail

module load jaspy

python av_pentad_rain.py