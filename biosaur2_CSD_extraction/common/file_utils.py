"""Utilities for recursively discovering files and locating raw mass spectrometry data relative to MQ result files.

Author: Ayla Schröder
"""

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
