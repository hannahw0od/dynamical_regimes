#!/bin/bash
# Runs for all parameters and for all ensemble members for each param combinations

embeddings_dir_base=$1   
clusters_base_dir=$2     

if [ $# -lt 2 ]; then
  echo "Usage: $0 <embeddings_dir_base> <clusters_base_dir>"
  exit 1
fi

n_nbr=40
md=(0.0)
u_knn=(100)
# ens=($(seq 1 1 50))
# ens=(1)
# nc=($(seq 3 1 16))
nc=(8)
sclr=("StandardScaler")
# sclr=("MinMaxScaler")

for i in "${md[@]}"; do
  for j in "${u_knn[@]}"; do
    for n in "${nc[@]}"; do

      outdir="${clusters_base_dir%/}/${sclr}/clusters_nclust${n}/"
      mkdir -p "$outdir"

      echo "Submitting clustering job for nc=${n}"

      sbatch run_cluster.sh \
        "$i" "$j" "$n" "$n_nbr" "$sclr" \
        "$embeddings_dir_base" "$clusters_base_dir"

    done
  done
done
