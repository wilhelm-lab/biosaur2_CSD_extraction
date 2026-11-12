"""Utilities for recursively discovering files and locating raw mass spectrometry data relative to MQ result files.

Author: Ayla Schröder
"""

import os
import re
from pathlib import Path
from typing import Tuple

from .constants import logger


def find_filepaths(root_dir: Path, file_end: str, case_insensitive: bool = True) -> list:
    """Return all file paths under *root_dir* whose name ends with *file_end*.

    The file-end specification can be more than the file extension (e.g.
    ``"msms.txt"`` or ``".features.tsv"``).

    Args:
        root_dir: Root directory to start the recursive search from.
        file_end: Suffix to look for, e.g. ``.raw`` or ``.mzML``.
        case_insensitive: Whether the suffix match should ignore case. Defaults to True.

    Returns:
        List of :class:`~pathlib.Path` objects ending in ``file_end``.

    Authors:
        Ayla Schröder
        Noah Nußbaumer
    """

    files = []

    if not root_dir.exists():
        logger.warning(f"{root_dir} is not a valid directory.")
        return files

    for dirpath, _, filenames in root_dir.walk(on_error=print):
        for filename in filenames:
            if case_insensitive and filename.lower().endswith(file_end.lower()):
                files.append(dirpath / filename)
            elif filename.endswith(file_end):
                files.append(dirpath / filename)

    logger.debug(f"found {len(files)} files ending in '{file_end}' under {root_dir}")
    return files


def find_raw_dir(msms_file_path: Path, rf_name: str) -> Tuple[Path, Path]:
    """Locate the .raw file for *rf_name* by searching near *msms_file_path*.

    Looks for ``<rf_name>.raw`` / ``<rf_name>.RAW`` next to the msms.txt file
    and then up to two directory levels above it, which covers the typical
    MaxQuant folder layout where the combined search result sits one level below
    the raw files.

    Args:
        msms_file_path: Path to the msms.txt file whose parent directories are searched.
        rf_name: Raw file base name (without extension) as reported in the ``run`` column of psm_utils output.

    Returns:
        Tuple of ``(rawfile_path, base_path)`` where ``base_path`` is the
        directory that contains the raw file and will receive all intermediate
        output files. Returns ``(None, None)`` when the file cannot be found.

    Author:
        Ayla Schröder
    """

    relative_paths = [
        f"{rf_name}.RAW",
        f"{rf_name}.raw",
    ]
    for rel_path in relative_paths:
        rawfile_path = msms_file_path.parent / rel_path
        if rawfile_path.exists():
            break

        rawfile_path = msms_file_path.parent.parent / rel_path
        if rawfile_path.exists():
            break

        rawfile_path = msms_file_path.parent.parent.parent / rel_path
        if rawfile_path.exists():
            break

    if not rawfile_path.exists():
        logger.warning(f"Could not find rawfile {rf_name} in {msms_file_path} or up to 2 levels up, skipping rawfile")
        return None, None

    base_path = rawfile_path.parent

    return rawfile_path, base_path


def find_project_id(file_path: Path, root_dir: Path) -> str:
    """Derive the project ID of a (search result) file below *root_dir* from its path.

    The first directory below *root_dir* that looks like a ProteomeXchange ID (e.g. ``PXD029512``) is used, which also
    covers nested layouts like ``<root>/<year>/<month>/<PXD>/...``. Otherwise, the first directory below *root_dir*
    (= one dir per project) or, for files directly in *root_dir*, the name of *root_dir* itself.

    Args:
        file_path: Path to a file below *root_dir*, e.g. an evidence.txt.
        root_dir: Root directory containing one directory per project.

    Returns:
        Project ID, e.g. ``"PXD029512"``.

    Author:
        Ayla Schröder
    """
    # absolute paths w/o resolving symlinks (files found below root_dir may be symlinks pointing elsewhere)
    root_abs = Path(os.path.abspath(root_dir))
    dirs = Path(os.path.abspath(file_path)).parent.relative_to(root_abs).parts
    for part in dirs:
        if re.fullmatch(r"PXD\d+", part):
            return part
    return dirs[0] if dirs else root_abs.name


def project_output_paths(file_paths: list[Path], root_dir: Path, out_dir: Path, file_suffix: str) -> dict[Path, Path]:
    """Map each (search result) file to its project-centric output file ``<out_dir>/<project><file_suffix>``.

    Args:
        file_paths: Paths to files below *root_dir*, e.g. msms.txt or evidence.txt files.
        root_dir: Root directory containing one directory per project, see :func:`find_project_id`.
        out_dir: Central output directory, e.g. ``<root_dir>/MS1_extraction``.
        file_suffix: Output file name after the project ID, e.g. ``"_ms1_csd_per_raw.parquet"``.

    Returns:
        Dict of input file path -> output file path.

    Raises:
        ValueError: If several files belong to the same project & would therefore overwrite each other's output.

    Author:
        Ayla Schröder
    """
    output_paths = {fp: out_dir / f"{find_project_id(fp, root_dir)}{file_suffix}" for fp in file_paths}
    seen: dict[Path, list[Path]] = {}
    for fp, out in output_paths.items():
        seen.setdefault(out, []).append(fp)
    duplicates = {out: fps for out, fps in seen.items() if len(fps) > 1}
    if duplicates:
        raise ValueError(f"several search result files per project, outputs would overwrite each other: {duplicates}")
    return output_paths
