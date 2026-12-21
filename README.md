# biosaur2 CSD extraction

Pipeline using [ThermoRawFileParser](https://github.com/compomics/ThermoRawFileParser) (TRFP) &
[biosaur2](https://github.com/markmipt/biosaur2) to extract precursor **charge state distribution (CSD)** feature
groups from the MS1 level of Thermo raw files, matched to peptide identifications from MaxQuant.

## Table of contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
- [Repository structure](#repository-structure)
- [Related repositories](#related-repositories)
- [Author & lab](#author--lab)
- [Acknowledgements](#acknowledgements)
- [License](#license)
- [How to cite](#how-to-cite)

## Overview

A peptide is usually observed in more than one charge state in the MS1 scans. The relative abundance across
these charge states is called charge state distribution (CSD).
This repository extracts CSDs from raw files in combination with MAxQuant results.

Two pipelines are provided:

| Pipeline | Input | What it does | Output |
| --- | --- | --- | --- |
| **MS1 CSD extraction** (`ms1_csd_extraction_pipeline.py`) | Thermo `.raw` files + MaxQuant `msms.txt` | TRFP (raw → MS1 mzML) → biosaur2 MS1 feature detection → matching of MaxQuant PSMs to MS1 features → feature grouping & one CSD vector per sequence & raw file | `<root>/MS1_extraction/<project>_ms1_csd_per_raw.parquet` |
| **MS2 CSD extraction** (`ms2_csd_extraction_pipeline.py`) | MaxQuant `evidence.txt` | CSDs directly from the MS2-identified precursors (no raw data processing), mainly for comparison with the MS1-level CSDs | `<root>/MS2_extraction/<project>_ms2_csd_per_raw.parquet` |

The MS1 approach is based on the core idea & methods of
[Gorshkov & Kjeldsen, Anal. Chem. 2024](https://doi.org/10.1021/acs.analchem.3c04270), with convenience functions,
excluding the additional TRFP XIC run & a different CSD aggregation
(see the docstring of `ms1_csd_extraction_pipeline.py`).

Typical use cases:

- building large, project-centric CSD training / test datasets from PRIDE repositories
- extracting MS1 features (biosaur2) for many raw files in parallel
- comparing MS1-level CSDs with the CSDs observable from MS2 identifications alone

## Installation

Requires Python ≥ 3.10 (developed with Python 3.12).

```bash
git clone https://github.com/wilhelm-lab/biosaur2_CSD_extraction.git
cd biosaur2_CSD_extraction

conda create -n biosaur2_csd python=3.12
conda activate biosaur2_csd

pip install -e .            # add ".[dev]" for pytest, ruff & pre-commit
```

To reproduce the exact environment used for the publication, install the pinned versions first:
`pip install -r requirements.txt`.

External tools:

- **biosaur2** is installed automatically as a dependency.
- **ThermoRawFileParser** (needed only with `--run_trfp`) is currently loaded as the HPC environment module
  `thermorawfileparser/2.0.0-dev` (see `external_tools/trfp.py`), which requires `mono` on the node. Outside of that
  cluster, install TRFP yourself & adjust the call in `external_tools/trfp.py`, or provide the MS1 mzML files yourself
  & skip `--run_trfp`.

## Usage

### Expected input layout

Both pipelines take a root directory (`--root`) with **one directory per project**, each containing the raw files &
the search results of that project (one `msms.txt` / `evidence.txt` per project). The project ID is the first
directory below the root that looks like a PXD ID, otherwise the first directory below the root.

```
<root>/
├── PXD000001/
│   ├── *.raw
│   └── .../txt/msms.txt, evidence.txt
└── PXD000002/
    └── ...
```

Intermediate files of the MS1 pipeline (mzML, biosaur2 feature tables, …) are stored next to the raw files; only the
final project-centric results go to the central output directory (changeable via `--out_dir`).

### MS1-level CSDs

```bash
python biosaur2_CSD_extraction/ms1_csd_extraction_pipeline.py \
    --root /path/to/root \
    --run_trfp \
    --run_bs \
    --n_jobs 16
```

| Option | Description |
| --- | --- |
| `-r, --root` | root directory to start the recursive file searches from |
| `-o, --out_dir` | central directory for the final outputs (default: `<root>/MS1_extraction`) |
| `-t, --run_trfp` | run ThermoRawFileParser (raw → MS1 mzML) |
| `-b, --run_bs` | run biosaur2 feature detection on the mzML files |
| `-w, --overwrite` | overwrite existing mzML files, feature tables & CSD tables |
| `-s, --min_charge` / `-e, --max_charge` | charge range of the CSD (default: 1–6) |
| `-n, --n_jobs` | files processed in parallel per pipeline stage (default: number of CPUs) |
| `-v` / `-vv`, `-q` | more verbose output / debug output, only warnings & errors |

### MS2-level CSDs

```bash
python biosaur2_CSD_extraction/ms2_csd_extraction_pipeline.py \
    --root /path/to/root \
    --n_jobs 8 -v
```

Additional options: `-p, --projects` (only process the given projects), `-m, --mapping_table` (known PID-RID mapping,
for consistent integer IDs), `-a, --min_score` (minimum Andromeda score, default 70, as in the MS1 pipeline). Run any
pipeline with `--help` for the full list.

### SLURM

Example SLURM job scripts: `biosaur2_CSD_extraction/run_MS1_csd_extraction_pipeline.sh` &
`biosaur2_CSD_extraction/run_MS2_csd_extraction_pipeline.sh` (adjust conda environment, partition & paths).

## Repository structure

```
biosaur2_CSD_extraction/
├── ms1_csd_extraction_pipeline.py   # MS1 pipeline (entry point)
├── ms2_csd_extraction_pipeline.py   # MS2 pipeline (entry point)
├── run_MS*_csd_extraction_pipeline.sh
├── external_tools/                  # TRFP & biosaur2 wrappers
├── processing/                      # PSM parsing, feature matching, CSD building, annotation
└── common/                          # constants, file search, logging, parallelisation
tests/                               # pytest tests (run: `pytest`)
```

## Related repositories

- [pcs_toolkit](https://github.com/wilhelm-lab/pcs_toolkit): data processing, plotting & SOTA model inference for
  precursor charge state data
- [pcs_transformer](https://github.com/wilhelm-lab/pcs_transformer): Transformer model for precursor charge state
  (distribution) prediction, trained on the CSDs extracted here

## Author & lab

**Ayla Schröder** ([ayla.schroeder@tum.de](mailto:ayla.schroeder@tum.de))

[Computational Mass Spectrometry](https://www.mls.ls.tum.de/compms/) (Wilhelm lab), TUM School of Life Sciences,
Technical University of Munich, Freising, Germany · [github.com/wilhelm-lab](https://github.com/wilhelm-lab)

Questions & bug reports: please open an [issue](https://github.com/wilhelm-lab/biosaur2_CSD_extraction/issues).

## Acknowledgements

Many thanks to the contributors:
- **Noah Nußbaumer**
- **Annette Seitz**

The MS1 CSD extraction builds on the code published with Gorshkov & Kjeldsen, Anal. Chem. 2024, 96, 1167–1177
([supplementary code](https://pubs.acs.org/doi/suppl/10.1021/acs.analchem.3c04270/suppl_file/ac3c04270_si_004.zip)),
and on the tools [biosaur2](https://github.com/markmipt/biosaur2) &
[ThermoRawFileParser](https://github.com/compomics/ThermoRawFileParser).

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE).

## How to cite

> *Placeholder: citation of the upcoming publication will be added here.*

```bibtex
@article{TODO,
  title   = {TODO},
  author  = {Schr{\"o}der, Ayla and TODO},
  journal = {TODO},
  year    = {TODO},
  doi     = {TODO}
}
```

If you use the MS1 pipeline, please also cite Gorshkov & Kjeldsen (2024), biosaur2 & ThermoRawFileParser.
