#!/bin/bash

#SBATCH --job-name=ms2_csd
#SBATCH -o slurm_output/%x_%j.out     # job name, job id
#SBATCH -e slurm_output/%x_%j.err
#SBATCH --mail-user=ayla.schroeder@tum.de
#SBATCH --mail-type=ALL

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8GB
#SBATCH --partition=compms-cpu-big   # only some of our nodes have for sure mono installed - needed for TRFP!


# ================ SETUP ================ #

source $HOME/condaInit.sh
conda activate py312_env_mini_AyS

mkdir -p "slurm_output"

# get timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  # year, month, day of month, hour (in 24h schema), minute, second
RUNNAME="ms2_csd"

# create specific identifier for this run
if [ -z "$SLURM_JOB_ID" ]; then
    SPEC_ID="${RUNNAME}_$TIMESTAMP"
    echo "not running under SLURM: $SPEC_ID"
else
    SPEC_ID="${RUNNAME}_${TIMESTAMP}_$SLURM_JOB_ID"
    echo "running under SLURM: $SPEC_ID"
fi

# ============ run pipeline ============= #

echo "start job"

# MS2-level CSD extraction directly from MaxQuant evidence.txt files:
# root dir contains one dir per project, each w/ raw files & MaxQuant search results
# outputs are saved as <root>/MS2_extraction/<project>_ms2_csd_per_raw.parquet
# min & max charge default values (1 & 6), min. Andromeda score 70

/usr/bin/time -vo "slurm_output/${SPEC_ID}_run_stats.txt" \
    python ms2_csd_extraction_pipeline.py \
    --root /cmnfs/proj/CSD_pred/Nov26_more_holdout_datasets \
    --n_jobs 8 \
    -v

echo "job done"
