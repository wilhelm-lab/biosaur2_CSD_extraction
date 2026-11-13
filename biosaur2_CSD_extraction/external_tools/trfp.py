"""Interface for running ThermoRawFileParser (TRFP) to convert Thermo .raw files to MS1-level mzML.

TRFP is invoked via the HPC SLURM module ``thermorawfileparser/2.0.0-dev``.
"""

import subprocess
from pathlib import Path
from subprocess import CalledProcessError

from ..common import VERBOSE, logger


def raw_to_mzml(rawfile_path: Path):
    """Convert a single Thermo .raw file to a centroided MS1-level mzML file.

    Loads ThermoRawFileParser via the HPC SLURM module
    ``thermorawfileparser/2.0.0-dev``. The output mzML is written to the same
    directory as the input raw file (TRFP default behaviour).

    Args:
        rawfile_path: Absolute path to the ``.raw`` file to convert.

    Raises:
        RuntimeError: If the TRFP call fails.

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
        set -e
        module load thermorawfileparser/2.0.0-dev
        ThermoRawFileParser -i={rawfile_path} -L=1
        module unload thermorawfileparser/2.0.0-dev
        """,
    ]

    try:
        process = subprocess.run(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except CalledProcessError as e:
        std_err = e.stderr.decode("utf-8") if e.stderr else ""
        raise RuntimeError(f"TRFP execution via HPC slurm module failed for {rawfile_path}:\n{std_err}") from e

    logger.debug(process.stdout.decode("utf-8"))
