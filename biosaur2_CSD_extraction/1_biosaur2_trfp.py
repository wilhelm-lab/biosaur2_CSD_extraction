"""complete CSD extraction pipeline, can also be used to extract MS1-features independent of CSD

based on Gorshkov et al., 2024, but with adjustments to suit our case.
Added convenience functions & different CSD aggregation

major steps of the pipeline:

1.  Finds all rawfiles recursively from the specified root directory
    and converts them to MS1 level mzML using ThermoRawFileParser.

    this utilizes the ThermoRawFileParser module on wilhelmlab slurm

2.  Finds all mzML files recursively from the specified root directory
    and extracts features using biosaur2.

    requires installation in conda environment: `pip install biosaur2`
    https://github.com/markmipt/biosaur2

3.  CSD preparation: core idea & methods from Gorshkov et al., 2024, but
    aggregation adjusted

---
Gorshkov code taken from the zip archive provided together with the
Gorshkov et al., 2024 publication:

Exploiting Charge State Distribution To Probe Intramolecular Interactions in
Gas-Phase Phosphopeptides and Enhance Proteomics Analyses
Vladimir Gorshkov* and Frank Kjeldsen
Anal. Chem. 2024, 96, 1167−1177

https://pubs.acs.org/doi/suppl/10.1021/acs.analchem.3c04270/suppl_file/ac3c04270_si_004.zip

Authors:
    Ayla Schröder,
    Noah Nußbaumer
"""

import argparse
import logging
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from subprocess import CalledProcessError

# Allow running this script directly (filename starts with digit, so not importable as module)
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from biosaur2_CSD_extraction.biosaur import extract_biosaur2_features
from biosaur2_CSD_extraction.csd import extract_csd_of_1mq_file_per_raw
from biosaur2_CSD_extraction.file_utils import find_filepaths
from biosaur2_CSD_extraction.trfp import raw_to_mzml


def runner(args: argparse.Namespace):
    """runs the ThermoRawFileParser & biosaur2 calls & the subsequent CSD preparation

    Args:
        args (argparse.Namespace): parsed commandline arguments
    """
    root_dir = Path(args.root)
    run_trfp = args.run_trfp
    run_bs = args.run_bs
    overwrite = args.overwrite
    run_trfp_xic = args.run_trfp_xic
    min_charge = args.min_charge
    max_charge = args.max_charge

    # optionally run ThermoRawFileParser
    # ----------------------------------
    if run_trfp:
        logging.info(
            "transform raw to mzML files - this uses the ThermoRawFileParser module on the HPC cluster!"
        )

        rawfile_paths = find_filepaths(root_dir, ".raw")
        logging.info(f"first 2 files to be processed: {rawfile_paths[:2]}")

        if not overwrite:
            # only run for files that don't already have the output
            rawfile_paths = [
                raw_path
                for raw_path in rawfile_paths
                if not raw_path.with_suffix(".mzML").exists()
            ]

        with ProcessPoolExecutor() as executor:
            executor.map(raw_to_mzml, rawfile_paths)

    # optionally run biosaur2
    # -----------------------
    if run_bs:
        logging.info("extract features from mzML files using biosaur2")

        mzml_file_paths = find_filepaths(root_dir, ".mzML")
        logging.info(f"first 2 files to be processed: {mzml_file_paths[:2]}")

        if not overwrite:
            # only run for files that don't already have the output
            mzml_file_paths = [
                mzml_path
                for mzml_path in mzml_file_paths
                if not mzml_path.with_suffix(".features.tsv").exists()
            ]

        # check if biosaur2 is installed by calling its help page
        try:
            subprocess.run(
                ["biosaur2", "-h"],
                check=True,
            )
        except (CalledProcessError, FileNotFoundError) as e:
            logging.warning(
                f"biosaur2 is not installed in your conda environment. Do so by running: `pip install biosaur2`\n{e}"
            )
            sys.exit(1)  # exiting with a non zero value for returning from an error

        extract_bs_fn = partial(
            extract_biosaur2_features, min_charge=min_charge, max_charge=max_charge
        )
        with ProcessPoolExecutor() as executor:
            executor.map(extract_bs_fn, mzml_file_paths)

    # do CSD extraction
    # -----------------
    # extract abs. intensities (feature areas) & group to CSD per feature group - can have several occurences per modified sequence!
    # NO aggregation across raw files!

    logging.info("extract CSDs")

    # get all MQ msms.txt file paths
    msms_files = find_filepaths(root_dir, "msms.txt")

    # removes non-"msms.txt" files (like aifMsms.txt or .msms.txt) from the list
    msms_files = [ms_path for ms_path in msms_files if ms_path.name == "msms.txt"]
    logging.info(f"first 2 files to be processed: {msms_files[:2]}")

    # run CSD extraction per msms.txt file
    extract_csd_fn = partial(
        extract_csd_of_1mq_file_per_raw,
        run_trfp_xic=run_trfp_xic,
        overwrite=overwrite,
        min_charge=min_charge,
        max_charge=max_charge,
    )
    with ProcessPoolExecutor() as executor:
        executor.map(extract_csd_fn, msms_files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__
    )

    parser.add_argument(
        "-r",
        "--root",
        help="root directory to start recursive searches for files from, intermediate outputs will be stored inplace, defaults to .",
        type=str,
        default=".",
    )
    parser.add_argument(
        "-t",
        "--run_trfp",
        help="flag to run ThermoRawFileParser for creation of mzML files from raw files",
        action="store_true",  # stores the value True to the variable run_trfp if -t is an CL argument
    )
    parser.add_argument(
        "-b",
        "--run_bs",
        help="flag to run biosaur2 for creation of feature tables from mzML files",
        action="store_true",  # stores the value True to the variable run_bs if -b is an CL argument
    )
    parser.add_argument(
        "-w",
        "--overwrite",
        help="flag to overwrite existing TRFP mzML files, biosaur2 feature tables & created CSD tables in parquet format",
        action="store_true",  # stores the value True to the variable overwrite if -w is an CL argument
    )
    parser.add_argument(
        "-x",
        "--run_trfp_xic",
        help="flag to run TRFP a second time, this time in xic mode, based on the biosaur2 features to extract more XICs from raw data - contains no QC criteria!",
        action="store_true",  # stores the value True to the variable run_trfp_xic if -x is an CL argument
    )

    # for ORIGIN, modifications are not relevant atm --> no support integrated rn
    # parser.add_argument('-p', '--minprob',
    #     help="Minimal probability of modification-sites, defaults to 0.95",
    #     default=0.95, type=float
    # )
    parser.add_argument(
        "-s",
        "--min_charge",
        help="minimum charge state to be considered for Charge State Distribution (CSD). Defaults to 1",
        type=int,
        default=1,
    )
    parser.add_argument(
        "-e",
        "--max_charge",
        help="maximum charge state to be considered for Charge State Distribution (CSD). Defaults to 6",
        type=int,
        default=6,
    )

    # TODO add optional parameter verbose (w/ default value)

    args = parser.parse_args()
    logging.info(f"all passed arguments: {args}")

    runner(args)
