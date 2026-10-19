"""Interface for running biosaur2 MS1 feature extraction from centroided mzML files.

The ``-minlh`` (minimum LC hill length) parameter required by biosaur2 is
derived automatically from the gradient length via a linear regression
calibrated empirically on reference datasets.
"""

import math
import subprocess
from pathlib import Path

from pyteomics import mzml

from ..common import VERBOSE, logger


def get_max_retention_time(mzml_path: str) -> int:
    """Return the maximum scan start time (in minutes) found in an mzML file.

    Iterates over all spectra in the file and extracts the ``scan start time``
    field from each scan entry.

    Args:
        mzml_path: Path to the mzML file as a string. Pyteomics cannot handle
            :class:`~pathlib.Path` objects directly.

    Returns:
        Maximum retention time in minutes (as an int).
    """
    max_rt = 0

    # Pyteomics can't handle Path!!
    with mzml.MzML(mzml_path) as reader:
        for spectrum in reader:
            if "scanList" in spectrum and "scan" in spectrum["scanList"]:
                for scan in spectrum["scanList"]["scan"]:
                    if "scan start time" in scan:
                        rt = scan["scan start time"]
                        if rt > max_rt:
                            max_rt = rt
    return max_rt


def get_minlh(mzML_path: str) -> int:
    """Compute the recommended biosaur2 ``-minlh`` parameter for *mzML_path*.

    Uses a linear model calibrated empirically (``minlh = ceil(0.075 * max_rt + 0.5)``),
    which yields values in the range 1–3 for short gradients and 5–10 for long
    ones, matching the biosaur2 documentation recommendations.

    Args:
        mzML_path: Path to the mzML file as a string.

    Returns:
        Recommended minimum LC hill length (integer ≥ 1).
    """
    max_rt = get_max_retention_time(mzML_path)
    # according to linear regression of points in readme
    # yields good values empirically
    minlh = math.ceil(0.075 * max_rt + 0.5)
    logger.debug(f"max. retention time {max_rt:.1f} min --> minlh={minlh}")
    return minlh


def extract_biosaur2_features(mzML_path: Path, min_charge: int, max_charge: int):
    """Run biosaur2 feature extraction on a centroided mzML file.

    The ``-minlh`` value is derived automatically via :func:`get_minlh`. The
    resulting ``.features.tsv`` file is written to the same directory as the
    input mzML (biosaur2 default behaviour).

    biosaur2 CLI flags used:
        - ``-minlh``: minimum number of MS1 scans per peak (auto-derived)
        - ``-cmin`` / ``-cmax``: charge state range for isotopic clusters

    Args:
        mzML_path: Path to the centroided mzML file.
        min_charge: Minimum charge state to consider for isotopic clusters.
        max_charge: Maximum charge state to consider for isotopic clusters.
    """
    # from biosaur2 github repo:
    # The **centroided** mzML file is required for of the script.
    # -minlh: Minimum number of MS1 scans for peaks extracted from the mzML file.
    #   Optimal usually is in 1-3 range for 5-15 min LC gradients and 5-10 for 60-180 min gradients. Default = 2
    # -cmin: Minimum allowed charge for isotopic clusters. Default = 1
    # -cmax: Maximal allowed charge for isotopic clusters. Default = 6
    # -minmz : Minimal m/z value for peaks extracted from the mzML file. Default = 350
    # -maxmz : Maximal m/z value for peaks extracted from the mzML file. Default = 1500
    minlh = get_minlh(str(mzML_path))  # Pyteomics can't handle Path!!
    logger.log(
        VERBOSE,
        f"biosaur2: extracting features from {mzML_path} (minlh={minlh}, charges {min_charge}-{max_charge})",
    )

    cmd = [
        "biosaur2",
        "-minlh",
        str(minlh),
        "-cmin",
        str(min_charge),
        "-cmax",
        str(max_charge),
        mzML_path,
    ]
    process = subprocess.run(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    std_out = process.stdout.decode("utf-8")
    logger.debug(std_out)

    if process.returncode != 0:
        std_err = process.stderr.decode("utf-8")
        logger.warning(f"biosaur2 returned a non-zero exit code for {mzML_path}:\n{std_err}")
