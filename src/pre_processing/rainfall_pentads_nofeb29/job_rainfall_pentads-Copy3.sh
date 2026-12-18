#!/bin/bash
#SBATCH --job-name=imerg
#SBATCH --output=slurm_dump/imerg_%A_%a.out
#SBATCH --error=slurm_dump/imerg_%A_%a.err
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask
#SBATCH --array=0-7

set -euo pipefail

module load jaspy

export OMP_NUM_THREADS=1

years=(2013 2014 2015 2016 2017 2018 2019 2020)
year=${years[$SLURM_ARRAY_TASK_ID]}

echo "Started: $(date)"
echo "Running year: $year"

python rainfall_pentads.py "$year"

echo "Finished: $(date)"
