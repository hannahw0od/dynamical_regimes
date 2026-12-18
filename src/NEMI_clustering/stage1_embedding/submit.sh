#!/bin/bash

##############################################
# 1. User inputs
##############################################

# Arguments supplied when calling this script
csv_path=$1
outdir_base=$2

# Check that both arguments have been supplied
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <csv_path> <outdir_base>"
    exit 1
fi

# Check that the input CSV file exists
if [[ ! -f "$csv_path" ]]; then
    echo "Error: CSV file not found: $csv_path"
    exit 1
fi

##############################################
# 2. Embedding parameters
##############################################
# These are arrays so multiple parameter values can be tested

sclr="StandardScaler" # Data preprocessing method
md=(0.0) # UMAP minimum distance
u_nn=(100) # UMAP number of neighbours
metric="euclidean" # UMAP distance metric

##############################################
# 3. Ensemble configuration and submit jobs
##############################################
# Create the directory for SLURM logs if it does not exist
mkdir -p slurm_dump


echo "CSV path: ${csv_path}"
echo "preprocessor: ${sclr}"

# Set the ensemble members to run 
# 50 will run in sets of 5 for ens=($(seq 0 5 45))
ens=($(seq 0 5 45))

# Loop over each combination of embedding parameters and scalers
# Submit the embedding job if any of the five expected ensemble
# output files are missing
for i in "${md[@]}"; do
    for j in "${u_nn[@]}"; do
        for p in "${ens[@]}"; do
            q=$((p + 1))

            for sc in "${sclr[@]}"; do
                run_job=false
                outdir="${outdir_base%/}/${sc}"
                mkdir -p "$outdir"

                for offset in {0..4}; do
                    q_offset=$((q + offset))

                    if [ "$q_offset" -lt 10 ]; then
                        ofile="${outdir}/0${q_offset}th_ensemble_min_dist_${i}_n_neighbors_${j}_metric_${metric}.npy"
                    else
                        ofile="${outdir}/${q_offset}th_ensemble_min_dist_${i}_n_neighbors_${j}_metric_${metric}.npy"
                    fi

                    if [ ! -f "$ofile" ]; then
                        run_job=true
                        break
                    fi
                done

                if [ "$run_job" = true ]; then
                    echo "$(date): Exporting q=${q} to $((q + 4)) for min_dist=${i}, n_neighbors=${j}, scaler=${sc}", metric=${metric}
                    sbatch run_embedding.sh "$p" "$i" "$j" "$sc" "$csv_path" "$outdir" "$metric"
                fi
            done
        done
    done
done
