biosaur2 CSD extraction

Pipeline using TRFP & biosaur2 to extract precursor charge state distribution (CSD) feature groups from MS1 of raw files

Author: Ayla Schröder

## Pipelines

- `biosaur2_CSD_extraction/ms1_csd_extraction_pipeline.py`: MS1-level CSDs (TRFP → biosaur2 → matching of MaxQuant
  PSMs from msms.txt to MS1 features), saved as `<root>/MS1_extraction/<project>_ms1_csd_per_raw.parquet`
- `biosaur2_CSD_extraction/ms2_csd_extraction_pipeline.py`: MS2-level CSDs for comparison, directly from the
  MS2-identified precursors in MaxQuant evidence.txt (no raw data processing), saved as
  `<root>/MS2_extraction/<project>_ms2_csd_per_raw.parquet`

Both take a root directory (`--root`) that contains one directory per project with the raw files & search results
(one msms.txt / evidence.txt per project). Intermediate files of the MS1 pipeline are stored next to the raw files,
only the final project-centric results go to the central dir (changeable via `--out_dir`).
Example SLURM scripts: `run_MS1_csd_extraction_pipeline.sh` & `run_MS2_csd_extraction_pipeline.sh`.
