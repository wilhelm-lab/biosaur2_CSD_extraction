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
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from subprocess import CalledProcessError

from biosaur2_CSD_extraction.common import (
    VERBOSE,
    find_filepaths,
    logger,
    setup_logging,
    verbosity_to_level,
)
from biosaur2_CSD_extraction.external_tools import extract_biosaur2_features, raw_to_mzml
from biosaur2_CSD_extraction.processing import extract_csd_of_1mq_file_per_raw

# Allow running this script directly (filename starts with digit, so not importable as module)
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))


def _run_parallel(fn, items: list, stage: str, log_level: int) -> int:
    """Apply *fn* to every item in a process pool and log the outcome per item.

    Exceptions raised in a worker are logged as warnings (with the offending item) instead of being silently
    dropped, and do not stop the remaining items.

    Args:
        fn: Callable taking a single item (use :func:`functools.partial` for further arguments).
        items: Items to process, usually file paths.
        stage: Short name of the pipeline stage, used as log prefix.
        log_level: Logging level passed to :func:`setup_logging` in each worker process.

    Returns:
        Number of items for which *fn* failed.
    """
    logger.info(f"[{stage}] {len(items)} files to process")
    if not items:
        return 0

    n_failed = 0
    with ProcessPoolExecutor(initializer=setup_logging, initargs=(log_level,)) as executor:
        futures = {executor.submit(fn, item): item for item in items}
        for future in as_completed(futures):
            exc = future.exception()
            if exc is None:
                logger.info(f"[{stage}] done: {futures[future]}")
            else:
                n_failed += 1
                logger.warning(f"[{stage}] failed: {futures[future]} ({type(exc).__name__}: {exc})")

    logger.info(f"[{stage}] finished: {len(items) - n_failed} succeeded, {n_failed} failed")
    return n_failed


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

    log_level = logger.getEffectiveLevel()  # worker processes need to be set up with the same level
    n_failed = 0

    # optionally run ThermoRawFileParser
    # ----------------------------------
    if run_trfp:
        logger.info("transform raw to mzML files - this uses the ThermoRawFileParser module on the HPC cluster!")

        rawfile_paths = find_filepaths(root_dir, ".raw")
        logger.info(f"found {len(rawfile_paths)} raw files")

        if not overwrite:
            # only run for files that don't already have the output
            n_found = len(rawfile_paths)
            rawfile_paths = [raw_path for raw_path in rawfile_paths if not raw_path.with_suffix(".mzML").exists()]
            logger.log(VERBOSE, f"skipping {n_found - len(rawfile_paths)} raw files with existing mzML output")
        logger.log(VERBOSE, f"first 2 files to be processed: {rawfile_paths[:2]}")

        n_failed += _run_parallel(raw_to_mzml, rawfile_paths, "TRFP", log_level)

    # optionally run biosaur2
    # -----------------------
    if run_bs:
        logger.info("extract features from mzML files using biosaur2")

        mzml_file_paths = find_filepaths(root_dir, ".mzML")
        logger.info(f"found {len(mzml_file_paths)} mzML files")

        if not overwrite:
            # only run for files that don't already have the output
            n_found = len(mzml_file_paths)
            mzml_file_paths = [
                mzml_path for mzml_path in mzml_file_paths if not mzml_path.with_suffix(".features.tsv").exists()
            ]
            logger.log(VERBOSE, f"skipping {n_found - len(mzml_file_paths)} mzML files with existing feature tables")
        logger.log(VERBOSE, f"first 2 files to be processed: {mzml_file_paths[:2]}")

        # check if biosaur2 is installed by calling its help page
        try:
            subprocess.run(
                ["biosaur2", "-h"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (CalledProcessError, FileNotFoundError) as e:
            logger.error(
                f"biosaur2 is not installed in your conda environment. Do so by running: `pip install biosaur2`\n{e}"
            )
            sys.exit(1)  # exiting with a non zero value for returning from an error

        extract_bs_fn = partial(extract_biosaur2_features, min_charge=min_charge, max_charge=max_charge)
        n_failed += _run_parallel(extract_bs_fn, mzml_file_paths, "biosaur2", log_level)

    # do CSD extraction
    # -----------------
    # extract abs. intensities (feature areas) & group to CSD per feature group - can have several
    # occurences per modified sequence!
    # NO aggregation across raw files!

    logger.info("extract CSDs")

    # get all MQ msms.txt file paths
    msms_files = find_filepaths(root_dir, "msms.txt")

    # removes non-"msms.txt" files (like aifMsms.txt or .msms.txt) from the list
    msms_files = [ms_path for ms_path in msms_files if ms_path.name == "msms.txt"]
    logger.info(f"found {len(msms_files)} msms.txt files")
    logger.log(VERBOSE, f"first 2 files to be processed: {msms_files[:2]}")

    # run CSD extraction per msms.txt file
    extract_csd_fn = partial(
        extract_csd_of_1mq_file_per_raw,
        run_trfp_xic=run_trfp_xic,
        overwrite=overwrite,
        min_charge=min_charge,
        max_charge=max_charge,
    )
    n_failed += _run_parallel(extract_csd_fn, msms_files, "CSD", log_level)

    if n_failed:
        logger.warning(f"pipeline finished, but {n_failed} task(s) failed - see warnings above")
    else:
        logger.info("pipeline finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)

    parser.add_argument(
        "-r",
        "--root",
        help="root directory to start recursive searches for files from, "
        "intermediate outputs will be stored inplace, defaults to .",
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
        help="flag to overwrite existing TRFP mzML files, biosaur2 feature tables & "
        "created CSD tables in parquet format",
        action="store_true",  # stores the value True to the variable overwrite if -w is an CL argument
    )
    parser.add_argument(
        "-x",
        "--run_trfp_xic",
        help="flag to run TRFP a second time, this time in xic mode, based on the biosaur2 features "
        "to extract more XICs from raw data - contains no QC criteria! Usually NOT done.",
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

    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v",
        "--verbose",
        help="increase output verbosity: -v adds per-file details (statistics, counts), -vv adds debug output "
        "(intermediate values, table dumps). Default: run-level progress & per-file outcome",
        action="count",
        default=0,
    )
    verbosity.add_argument(
        "-q",
        "--quiet",
        help="only show warnings & errors",
        action="store_true",
    )

    args = parser.parse_args()
    setup_logging(verbosity_to_level(args.verbose, args.quiet))
    logger.info(f"all passed arguments: {args}")

    runner(args)
