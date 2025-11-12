#!/bin/bash

#SBATCH --job-name=prospect_ms1_csd
#SBATCH -o slurm_output/%x_%j.out     # job name, job id
#SBATCH -e slurm_output/%x_%j.err
#SBATCH --mail-user=ayla.schroeder@tum.de
#SBATCH --mail-type=ALL

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=8GB
#SBATCH --partition=shared-cpu


# ================ SETUP ================ #

source $HOME/condaInit.sh
conda activate py312_env_mini_AyS

mkdir -p "slurm_output"

# get timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  # year, month, day of month, hour (in 24h schema), minute, second
RUNNAME="prospect_ms1_csd"     # prospect_ms1_csd

# create specific identifier for this run
if [ -z "$SLURM_JOB_ID" ]; then
    SPEC_ID="${RUNNAME}_$TIMESTAMP"
    echo "not running under SLURM: $SPEC_ID"
else
    SPEC_ID="${RUNNAME}_${TIMESTAMP}_$SLURM_JOB_ID"
    echo "running under SLURM: $SPEC_ID"
fi

# TODO if this is ever run together w/ swaps, the *.mzML files created for swaps need to be saved elsewhere!

echo "start job"

# DON'T run ThermoRawFileParser mzml creation & incl. bio#saur2 feature extraction,
# overwrite existing files
# run biosaur post-processing
# DON'T run TRFP XIC
# min & max charge default values (1 & 6)
#/usr/bin/time -vo "slurm_output/${SPEC_ID}_run_stats.txt" python 1_biosaur2_trfp.py --root /cmnfs/proj/CSD_pred/proteometools_prospect --overwrite

#/usr/bin/time -vo "slurm_output/${SPEC_ID}_run_stats.txt" python 1_biosaur2_trfp.py --root /cmnfs/proj/CSD_pred/ayla_proteometools_subset2 --overwrite
#/usr/bin/time -vo "slurm_output/${SPEC_ID}_run_stats.txt" python 1_biosaur2_trfp.py --root /cmnfs/proj/CSD_pred/seitz_ptm_integration/ptm_example --overwrite
/usr/bin/time -vo "slurm_output/${SPEC_ID}_run_stats.txt" python 1_biosaur2_trfp.py --root /cmnfs/proj/CSD_pred/seitz_ptm_integration/ptm_example2 --overwrite -t -b

echo "job done"
