#!/bin/bash
#SBATCH --job-name=embedding
#SBATCH --output=slurm_dump/%j.out
#SBATCH --error=slurm_dump/%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=60G
#SBATCH --time=1:00:00
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask

set -e

module purge
conda activate cluster-env

# Inputs
ens=$1 # ensemble member
md=$2 # min_dist 
u_nn=$3 # number of neighbors
sclr=$4 # preprocessor 
csv_path=$5  # budget file
outdir=$6    # outpur directry
metric=$7 # metric

# Run ensemble members
for i in {1..5}; do
    ens=$(expr $ens + 1)
    echo "Running, ensemble = ${ens}"

    python -u export_embedding.py \
        "$csv_path" \
        "$ens" \
        "$md" \
        "$u_nn" \
        "$sclr" \
        "$outdir" \
        "$metric" \
        > slurm_dump/${ens}_${md}_${u_nn}_${metric}.log &
done

wait
