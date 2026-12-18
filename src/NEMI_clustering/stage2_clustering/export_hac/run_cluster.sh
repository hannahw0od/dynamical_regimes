#!/bin/bash
#SBATCH --job-name=clustering
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --partition=standard
#SBATCH --account=firstrains
#SBATCH --qos=dask
#SBATCH --output=slurm_dump/%j.out
#SBATCH --error=slurm_dump/%j.err

set -e

module purge
conda activate cluster-env

md=$1
u_knn=$2
nc=$3
h_knn=$4
sclr=$5
embeddings_dir=$6       # NEW
clusters_base_dir=$7    # NEW

echo "Running, ensemble = ${ens}"
echo "preprocessor : ${sclr}"
echo "embeddings_dir : ${embeddings_dir}"
echo "clusters_base_dir : ${clusters_base_dir}"

# Run 10 ensemble members at a time
for start in 1 11 21 31 41; do

    echo "Starting ensembles ${start} to $((start + 9))"

    pids=()

    for ens in $(seq "$start" "$((start + 9))"); do

        python -u export_sorted_clusters.py \
          "$ens" "$md" "$u_knn" "$nc" "$h_knn" "$sclr" \
          "$embeddings_dir" "$clusters_base_dir" \
          > "slurm_dump/${ens}_${md}_${u_knn}_${nc}.log" &

        pids+=($!)
    done

    # Wait for all 10 to finish before starting the next batch
    for pid in "${pids[@]}"; do
        wait "$pid"
    done

done
