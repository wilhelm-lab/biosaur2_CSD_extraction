"""MS1-level charge state distribution (CSD) extraction pipeline; can also be used to extract MS1 features only

Based on Gorshkov et al., 2024, w/ convenience functions & a different CSD aggregation.

major steps of the pipeline:

1.  Finds all rawfiles recursively from the specified root directory
    and converts them to MS1 level mzML using ThermoRawFileParser.

    this uses the ThermoRawFileParser module of the wilhelmlab slurm cluster

2.  Finds all mzML files recursively from the specified root directory
    and extracts features using biosaur2.

    requires installation in conda environment: `pip install biosaur2`
    https://github.com/markmipt/biosaur2

3.  CSD preparation: core idea & methods from Gorshkov et al., 2024, but
    aggregation adjusted. Intermediate files are stored next to the raw files, the final project-centric CSDs
    centrally as <root>/MS1_extraction/<project>_ms1_csd_per_raw.parquet (one msms.txt per project). The project ID
    is the first dir below the root that looks like a PXD ID, otherwise the first dir below the root.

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
from functools import partial
from pathlib import Path
from subprocess import CalledProcessError

from biosaur2_CSD_extraction.common import (
    VERBOSE,
    find_filepaths,
    find_project_id,
    logger,
    project_output_paths,
    run_parallel,
    setup_logging,
    verbosity_to_level,
)
from biosaur2_CSD_extraction.external_tools import extract_biosaur2_features, raw_to_mzml
from biosaur2_CSD_extraction.processing import (
    combine_csds_of_1mq_file,
    extract_csd_of_1raw_file,
    prepare_raw_file_tasks,
)

OUT_DIR_NAME = "MS1_extraction"
OUT_FILE_SUFFIX = "_ms1_csd_per_raw.parquet"


def runner(args: argparse.Namespace) -> int:
    """runs the ThermoRawFileParser & biosaur2 calls & the subsequent CSD preparation

    Args:
        args (argparse.Namespace): parsed commandline arguments

    Returns:
        int: number of failed tasks (0 if everything succeeded)
    """
    root_dir = Path(args.root)
    run_trfp = args.run_trfp
    run_bs = args.run_bs
    overwrite = args.overwrite
    run_trfp_xic = args.run_trfp_xic
    min_charge = args.min_charge
    max_charge = args.max_charge
    out_dir = Path(args.out_dir) if args.out_dir else root_dir / OUT_DIR_NAME

    log_level = logger.getEffectiveLevel()  # worker processes need to be set up with the same level
    n_failed = 0

    # get all MQ msms.txt file paths - done first, to fail early in case of several msms.txt files per project
    msms_files = find_filepaths(root_dir, "msms.txt")

    # removes non-"msms.txt" files (like aifMsms.txt or .msms.txt) from the list
    msms_files = sorted(ms_path for ms_path in msms_files if ms_path.name == "msms.txt")
    logger.info(f"found {len(msms_files)} msms.txt files")

    # project-centric outputs in a central dir - several msms.txt files per project are not supported
    try:
        output_paths = project_output_paths(msms_files, root_dir, out_dir, OUT_FILE_SUFFIX)
    except ValueError as e:
        logger.error(e)
        return 1
    logger.info(f"final project-centric CSD outputs are saved in {out_dir}")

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

        n_failed += run_parallel(raw_to_mzml, rawfile_paths, "TRFP", log_level, max_workers=args.n_jobs)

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
        n_failed += run_parallel(extract_bs_fn, mzml_file_paths, "biosaur2", log_level, max_workers=args.n_jobs)

    # do CSD extraction
    # -----------------
    # extract abs. intensities (feature areas) & group to CSD per feature group - can have several
    # occurences per modified sequence! - 1 selected (via max. nr. of charge states)

    logger.info("extract CSDs")
    logger.log(VERBOSE, f"first 2 files to be processed: {msms_files[:2]}")

    # phase 1, per msms.txt: read & quality-filter the PSMs once & split them per raw file
    tasks_per_msms: dict[Path, list] = {}
    prepare_fn = partial(prepare_raw_file_tasks, overwrite=overwrite)
    n_failed += run_parallel(
        prepare_fn, msms_files, "CSD - read PSMs", log_level, max_workers=args.n_jobs, results=tasks_per_msms
    )

    # phase 2, per raw file (across all msms.txt files): match PSMs to features, group them & build CSDs
    raw_tasks = [task for tasks in tasks_per_msms.values() for task in tasks]
    csd_paths: dict = {}
    extract_csd_fn = partial(
        extract_csd_of_1raw_file, run_trfp_xic=run_trfp_xic, min_charge=min_charge, max_charge=max_charge
    )
    n_failed += run_parallel(
        extract_csd_fn, raw_tasks, "CSD - per raw file", log_level, max_workers=args.n_jobs, results=csd_paths
    )

    # phase 3, per msms.txt: combine the CSDs of its raw files - only if none of its raw files failed
    complete_msms = []
    for msms_path, tasks in tasks_per_msms.items():
        failed = [task.rf_name for task in tasks if task not in csd_paths]
        if failed:
            logger.error(f"no combined output for {msms_path}, CSD extraction failed for raw files: {failed}")
        else:
            complete_msms.append(msms_path)

    def combine_fn(msms_path: Path):
        """phase 3 for 1 msms.txt: combine the CSDs of its raw files into the project-centric output"""
        return combine_csds_of_1mq_file(
            msms_path,
            [csd_paths[task] for task in tasks_per_msms[msms_path] if csd_paths[task] is not None],
            min_charge,
            max_charge,
            output_path=output_paths[msms_path],
            project_id=find_project_id(msms_path, root_dir),
        )

    # cheap step, done sequentially
    for msms_path in complete_msms:
        try:
            combine_fn(msms_path)
            logger.info(f"[CSD - combine] done: {msms_path}")
        except Exception as e:
            n_failed += 1
            logger.warning(f"[CSD - combine] failed: {msms_path} ({type(e).__name__}: {e})")

    if n_failed:
        logger.warning(f"pipeline finished, but {n_failed} task(s) failed - see warnings above")
    else:
        logger.info("pipeline finished")
    return n_failed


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
        "-o",
        "--out_dir",
        help="central dir for the final project-centric outputs <project>_ms1_csd_per_raw.parquet. "
        "Defaults to <root>/MS1_extraction",
        type=str,
        default=None,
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

    parser.add_argument(
        "-n",
        "--n_jobs",
        help="number of files processed in parallel per pipeline stage. Defaults to the number of CPUs",
        type=int,
        default=None,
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

    sys.exit(1 if runner(args) else 0)  # non zero exit code if any task failed
