"""MS2-level charge state distribution (CSD) extraction directly from MaxQuant evidence.txt files

Counterpart of the MS1-level extraction (ms1_csd_extraction_pipeline.py) for comparison purposes: instead of
extracting additional precursor features from the raw MS1 data, only the MS2-identified precursors listed in
evidence.txt (incl. their precursor intensity, as MaxQuant extracts it) are used.
Filtering, grouping & aggregation follow the MS1 pipeline as closely as possible,
see biosaur2_CSD_extraction.processing.evidence.

1.  Finds all evidence.txt files recursively from the specified root directory, which contains one directory per
    project (e.g. <root>/<PXD>/... or <root>/<year>/<month>/<PXD>/...). The project ID is the first dir below the
    root that looks like a PXD ID, otherwise the first dir below the root.

2.  Per evidence.txt (in parallel): reads & filters the MS2-identified precursors, groups co-eluting charge states
    per raw file & modified sequence & reduces to the best CSD per sequence & raw file.
    Only raw files whose .raw file lies next to the evidence.txt or up to 2 levels above it are used (as in the MS1
    pipeline) - unless a PID-RID mapping table is given, then the raw files listed there are used.

3.  Saves the project-centric CSDs centrally as <root>/MS2_extraction/<project>_ms2_csd_per_raw.parquet
    (as <root>/MS1_extraction/<project>_ms1_csd_per_raw.parquet of the MS1 pipeline).

Author:
    Ayla Schröder
"""

import argparse
import sys
from functools import partial
from pathlib import Path

import pandas as pd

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
from biosaur2_CSD_extraction.processing import extract_ms2_csd_of_1mq_file

OUT_DIR_NAME = "MS2_extraction"
OUT_FILE_SUFFIX = "_ms2_csd_per_raw.parquet"


def process_evidence_file(
    evidence_path: Path,
    root_dir: Path,
    output_paths: dict[Path, Path],
    mapping: pd.DataFrame | None,
    **kwargs,
) -> Path | None:
    """Wrapper of :func:`extract_ms2_csd_of_1mq_file` deriving the project ID & output path from the file path."""
    return extract_ms2_csd_of_1mq_file(
        evidence_path,
        project_id=find_project_id(evidence_path, root_dir),
        output_path=output_paths[evidence_path],
        mapping=mapping,
        **kwargs,
    )


def runner(args: argparse.Namespace) -> int:
    """runs the MS2-level CSD extraction for all evidence.txt files below the root directory

    Args:
        args (argparse.Namespace): parsed commandline arguments

    Returns:
        int: number of failed tasks (0 if everything succeeded)
    """
    root_dir = Path(args.root)
    out_dir = Path(args.out_dir) if args.out_dir else root_dir / OUT_DIR_NAME
    mapping = pd.read_csv(args.mapping_table) if args.mapping_table else None

    log_level = logger.getEffectiveLevel()  # worker processes need to be set up with the same level

    logger.info("extract MS2-level CSDs from MaxQuant evidence.txt files")

    # get all MQ evidence.txt file paths
    evidence_files = find_filepaths(root_dir, "evidence.txt")

    # removes non-"evidence.txt" files (like ._evidence.txt of __MACOSX dirs) from the list
    evidence_files = sorted(ev_path for ev_path in evidence_files if ev_path.name == "evidence.txt")
    if args.projects:
        evidence_files = [ev for ev in evidence_files if find_project_id(ev, root_dir) in args.projects]
    logger.info(f"found {len(evidence_files)} evidence.txt files")
    for ev_path in evidence_files:
        logger.log(VERBOSE, f"{find_project_id(ev_path, root_dir)}: {ev_path}")

    # project-centric outputs in a central dir - several evidence.txt files per project are not supported
    try:
        output_paths = project_output_paths(evidence_files, root_dir, out_dir, OUT_FILE_SUFFIX)
    except ValueError as e:
        logger.error(e)
        return 1
    logger.info(f"outputs are saved in {out_dir}")

    extract_fn = partial(
        process_evidence_file,
        root_dir=root_dir,
        output_paths=output_paths,
        mapping=mapping,
        overwrite=args.overwrite,
        min_charge=args.min_charge,
        max_charge=args.max_charge,
        min_score=args.min_score,
    )
    n_failed = run_parallel(extract_fn, evidence_files, "MS2 CSD", log_level, max_workers=args.n_jobs)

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
        help="root directory w/ one dir per project, to start recursive searches for evidence.txt files from. "
        "Defaults to .",
        type=str,
        default=".",
    )
    parser.add_argument(
        "-o",
        "--out_dir",
        help="central dir for the project-centric outputs <project>_ms2_csd_per_raw.parquet. "
        "Defaults to <root>/MS2_extraction",
        type=str,
        default=None,
    )
    parser.add_argument(
        "-m",
        "--mapping_table",
        help="optional known PID-RID mapping table (csv w/ columns PXD_id, raw_file, PXD_id_int_categ & "
        "raw_file_int_categ): only the raw files listed there are used (no raw data needed) & the int. categories "
        "are added to the output",
        type=str,
        default=None,
    )
    parser.add_argument(
        "-p",
        "--projects",
        nargs="+",
        help="subset of project IDs to process. Defaults to all projects below the root directory",
    )
    parser.add_argument(
        "-w",
        "--overwrite",
        help="flag to overwrite existing CSD tables in parquet format",
        action="store_true",
    )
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
        "-a",
        "--min_score",
        help="minimum Andromeda score. Defaults to 70 (as in the MS1 pipeline)",
        type=float,
        default=70,
    )
    parser.add_argument(
        "-n",
        "--n_jobs",
        help="number of evidence.txt files processed in parallel. Defaults to the number of CPUs",
        type=int,
        default=None,
    )

    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v",
        "--verbose",
        help="increase output verbosity: -v adds per-file details (statistics, counts), -vv adds debug output "
        "(intermediate values). Default: run-level progress & per-file outcome",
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
