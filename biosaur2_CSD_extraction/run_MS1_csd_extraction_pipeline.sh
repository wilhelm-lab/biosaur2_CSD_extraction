#!/bin/bash

#SBATCH --job-name=ms1_csd
#SBATCH -o slurm_output/%x_%j.out     # job name, job id
#SBATCH -e slurm_output/%x_%j.err
#SBATCH --mail-user=ayla.schroeder@tum.de
#SBATCH --mail-type=ALL

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=8GB
#SBATCH --partition=compms-cpu-big   # only some of our nodes have for sure mono installed - needed for TRFP!


# ================ SETUP ================ #

source $HOME/condaInit.sh
conda activate py312_env_mini_AyS

mkdir -p "slurm_output"

# get timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  # year, month, day of month, hour (in 24h schema), minute, second
RUNNAME="ms1_csd"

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

# run:
# 1. ThermoRawFileParser mzml creation
# 2. biosaur2 MS1 feature extraction
# 3. perform feature grouping, build CSD vector per sequence & raw file
#    (there might be > 1 feature group & thus CSD vector per sequence & raw file)
# DON'T run TRFP XIC
# mode: overwrite existing files
# min & max charge default values (1 & 6)

/usr/bin/time -vo "slurm_output/${SPEC_ID}_run_stats.txt" \
    python ms1_csd_extraction_pipeline.py \
    --root /cmnfs/proj/CSD_pred/seitz_ptm_integration/ptm_example2 \
    --overwrite \
    --run_trfp \
    --run_bs

echo "job done"
