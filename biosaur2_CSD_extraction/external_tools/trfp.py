"""Interface for running ThermoRawFileParser (TRFP) to convert Thermo .raw files to MS1-level mzML.

TRFP is invoked via the HPC SLURM module system where available; otherwise a
local installation at ``~/ThermoRawFileParser1.4.5/`` is used as a fallback.
"""

import subprocess
import sys
from pathlib import Path
from subprocess import CalledProcessError

from ..common import VERBOSE, logger


def raw_to_mzml(rawfile_path: Path):
    """Convert a single Thermo .raw file to a centroided MS1-level mzML file.

    Attempts to load ThermoRawFileParser via the HPC SLURM module
    ``thermorawfileparser/1.4.3``; on failure falls back to a direct call of
    ``~/ThermoRawFileParser1.4.5/ThermoRawFileParser.exe``. The output mzML is
    written to the same directory as the input raw file (TRFP default
    behaviour).

    Args:
        rawfile_path: Absolute path to the ``.raw`` file to convert.

    Authors:
        Ayla Schröder
        Noah Nußbaumer
    """

    logger.log(VERBOSE, f"TRFP: converting {rawfile_path} to mzML")

    # -i defines raw file
    # -L defines MS1-level
    cmd = [
        "bash",
        "-c",
        f"""
        module load thermorawfileparser/1.4.3 &&
        mono ThermoRawFileParser.exe -i={rawfile_path} -L=1 &&
        module unload thermorawfileparser/1.4.3
        """,
    ]
    # home folder & version specified
    backup_cmd = [
        "bash",
        "-c",
        f"mono ~/ThermoRawFileParser1.4.5/ThermoRawFileParser.exe -i={rawfile_path} -L=1",
    ]

    # TODO check if this makes sense or better use check=True argument
    try:
        process = subprocess.run(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except CalledProcessError as e:
        logger.log(
            VERBOSE,
            f"""TRFP execution via HPC slurm module failed.\n{e}\n --> Calling ThermoRawFileParser.exe directly
            (expecting it in home folder)""",
        )
        try:
            process = subprocess.run(
                backup_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except CalledProcessError as e:  # TODO find proper Exception
            logger.error(f"TRFP execution via ~/ThermoRawFileParser1.4.5/ThermoRawFileParser.exe failed.\n{e}")
            sys.exit(1)  # exiting with a non zero value for returning from an error

    std_out = process.stdout.decode("utf-8")
    logger.debug(std_out)

    if process.returncode != 0:
        std_err = process.stderr.decode("utf-8")
        logger.warning(f"TRFP returned a non-zero exit code for {rawfile_path}:\n{std_err}")
