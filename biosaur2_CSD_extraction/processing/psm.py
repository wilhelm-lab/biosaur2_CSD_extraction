"""MaxQuant PSM reading, modification standardisation, and monoisotopic mass computation.

Reads msms.txt output from MaxQuant via psm_utils, converts modification
notation to UNIMOD bracket format, applies fixed modifications, and corrects
theoretical masses for the uncalibrated ppm shift stored in evidence.txt.

Core logic adjusted from Gorshkov et al., 2024.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from psm_utils.io.maxquant import MSMSReader
from psm_utils.psm import PSM

from ..common import VERBOSE, logger, modification_mapping


def compute_monoisotopic_mass(modified_sequence: str) -> float:
    """Compute the monoisotopic neutral mass of a modified peptide sequence.

    Args:
        modified_sequence: Amino acid sequence with modifications in UNIMOD
            bracket notation, e.g. ``[]-AC[UNIMOD:4]DEM[UNIMOD:35]K-[]``.
            N- and C-terminal markers ``[]-`` and ``-[]`` must be present.
            Only modifications occurring in the Seitz dataset are supported.

    Returns:
        Monoisotopic neutral mass in Daltons.
    """
    # initialize other masses
    PARTICLE_MASSES = {"PROTON": 1.007276467, "ELECTRON": 0.00054858}

    # masses of different atoms
    ATOM_MASSES = {
        "H": 1.007825035,
        "C": 12.0,
        "O": 15.9949146,
        "N": 14.003074,
    }

    MASSES = {**PARTICLE_MASSES, **ATOM_MASSES}
    MASSES["N_TERMINUS"] = MASSES["H"]
    MASSES["C_TERMINUS"] = MASSES["H"] + MASSES["O"]

    AA_MASSES = {
        "A": 71.037114,
        "R": 156.101111,
        "N": 114.042927,
        "D": 115.026943,
        "C": 103.009185,
        "E": 129.042593,
        "Q": 128.058578,
        "G": 57.021464,
        "H": 137.058912,
        "I": 113.084064,
        "L": 113.084064,
        "K": 128.094963,
        "M": 131.040485,
        "F": 147.068414,
        "P": 97.052764,
        "S": 87.032028,
        "T": 101.047679,
        "U": 150.95363,
        "W": 186.079313,
        "Y": 163.063329,
        "V": 99.068414,
        "[]-": MASSES["N_TERMINUS"],
        "-[]": MASSES["C_TERMINUS"],
    }

    MOD_MASSES = {
        "[UNIMOD:737]": 229.162932,  # TMT_6
        "[UNIMOD:1342]": 329.226595,  # other TMT
        "[]": 0.0,
        "[UNIMOD:1]": 42.010565,  # Acetylation
        "[UNIMOD:21]": 79.966331,  # Phosphorylation
        "[UNIMOD:35]": 15.994915,  # Hydroxylation
        "[UNIMOD:4]": 57.021464,  # Carbamidomethyl
        "[UNIMOD:5]": 43.005814,  # Carbamyl
        "[UNIMOD:7]": 0.984016,  # Deamidation
        "[UNIMOD:312]": 119.004099,  # Cysteinylation
        "[UNIMOD:425]": 31.989829,  # dihydroxy
        "[UNIMOD:27]": -18.010565,  # Pyro-glu from E
    }

    total_mass = 0.0
    pattern = re.compile(r"(\[UNIMOD:\d+\]|\[\]-|-\[]|[A-Z])")
    parts = pattern.findall(modified_sequence)

    for part in parts:
        if part in AA_MASSES:
            total_mass += AA_MASSES[part]
        elif part in MOD_MASSES:
            total_mass += MOD_MASSES[part]

    return total_mass


def handle_old_mq_mods(seq: str) -> str:
    """Convert legacy MaxQuant lowercase-prefix phospho notation to UNIMOD bracket format.

    Old MaxQuant versions denote phosphorylated residues with a lowercase ``p``
    prefix (e.g. ``pS``, ``pT``, ``pY``). This function replaces every such
    occurrence with the UNIMOD bracket equivalent (e.g. ``S[UNIMOD:21]``).

    Args:
        seq: Peptide sequence string that may contain legacy phospho notation.

    Returns:
        Sequence with all legacy phospho prefixes replaced.
    """
    phospho_sites = ["S", "T", "Y", "D", "H", "C", "R", "K", "E"]
    for phospho_site in phospho_sites:
        seq = seq.replace(f"p{phospho_site}", f"{phospho_site}[UNIMOD:21]")

    return seq


class LegacyAwareMSMSReader(MSMSReader):
    """psm_utils reader for MaxQuant msms.txt that also handles the legacy phospho notation (e.g. ``pS``).

    psm_utils can't parse the legacy notation, so every modified sequence is converted w/
    :func:`handle_old_mq_mods` before parsing. Sequences in the current notation are unaffected.

    Author:
        Ayla Schröder
    """

    @staticmethod
    def _parse_peptidoform(modified_seq: str, charge: int):
        """Parse a MaxQuant modified sequence (w/ legacy phospho notation converted) to a psm_utils Peptidoform."""
        return MSMSReader._parse_peptidoform(handle_old_mq_mods(modified_seq), charge)


def read_fixed_mods(summary_path: Path, missing_ok: bool = False) -> list[str]:
    """Read the fixed modifications (MaxQuant notation) of a search from its summary.txt.

    Assumption: all raw files of a search share the same fixed modifications.

    Args:
        summary_path: Path to the MaxQuant ``summary.txt``.
        missing_ok: If ``True``, a missing summary.txt results in a warning & an empty list instead of an error.
            Defaults to ``False``.

    Returns:
        Fixed modifications, e.g. ``["Carbamidomethyl (C)"]``.

    Author:
        Ayla Schröder
    """
    if missing_ok and not summary_path.exists():
        logger.warning(f"{summary_path} not found, only Carbamidomethyl (C) is set as fixed modification")
        return []

    summary = pd.read_csv(summary_path, sep="\t", low_memory=False)
    fixed_mod_cols = [
        col for col in ["Fixed modifications", "Multi modifications"] if col in summary.columns and summary[col].any()
    ]
    fixed_mods = []
    for col in fixed_mod_cols:
        fixed_mods.extend(list(set(summary[col].dropna().values)))

    logger.debug(f"fixed modifications: {fixed_mods}")
    return fixed_mods


def to_fixed_mod_tuples(fixed_mods: list[str]) -> list[tuple[str, list[str]]]:
    """Translate MaxQuant fixed modifications into the psm_utils format; Carbamidomethyl (C) is always included.

    Args:
        fixed_mods: Fixed modifications in MaxQuant notation, e.g. ``["Carbamidomethyl (C)"]``.

    Returns:
        Fixed modifications in psm_utils format, e.g. ``[("UNIMOD:4", ["C"])]``.

    Author:
        Ayla Schröder
    """
    fixed_mod_tuples = [(modification_mapping[p], [p.split()[-1].strip("()")]) for p in fixed_mods]
    if ("UNIMOD:4", ["C"]) not in fixed_mod_tuples:
        fixed_mod_tuples.append(("UNIMOD:4", ["C"]))
    return fixed_mod_tuples


def standardize_termini(proforma: str) -> str:
    """Convert C-term modifications to modifications of the last AA & add explicit (empty) termini.

    Args:
        proforma: ProForma sequence w/o charge, e.g. ``AC[UNIMOD:4]K``.

    Returns:
        Sequence w/ explicit termini, e.g. ``[]-AC[UNIMOD:4]K-[]``.

    Author:
        Ayla Schröder
    """
    proforma = proforma.replace("-[", "[")  # converting c-term modifications to modifications of the last AA
    if not proforma.endswith("-[]"):
        proforma += "-[]"
    if not proforma.startswith("["):
        proforma = "[]-" + proforma
    return proforma


def mq_modified_sequence_to_proforma(modified_sequence: str, fixed_mod_tuples: list[tuple[str, list[str]]]) -> str:
    """Translate a MaxQuant modified sequence (e.g. from evidence.txt) into the notation used by :func:`read_MQ`.

    Same steps as in :func:`read_MQ`: psm_utils parsing (incl. legacy phospho notation, e.g. ``pS``, see
    :class:`LegacyAwareMSMSReader`), renaming to UNIMOD, applying fixed modifications & :func:`standardize_termini`.

    Args:
        modified_sequence: MaxQuant modified sequence, e.g. ``_(Acetyl (Protein N-term))AM(Oxidation (M))CK_``.
        fixed_mod_tuples: Fixed modifications in psm_utils format, see :func:`to_fixed_mod_tuples`.

    Returns:
        e.g. ``[UNIMOD:1]-AM[UNIMOD:35]C[UNIMOD:4]K-[]``

    Author:
        Ayla Schröder
    """
    # charge is needed for parsing, but is stripped below again
    peptidoform = LegacyAwareMSMSReader._parse_peptidoform(modified_sequence, 1)
    peptidoform.rename_modifications(modification_mapping)
    peptidoform.add_fixed_modifications(fixed_mod_tuples)
    peptidoform.apply_fixed_modifications()

    return standardize_termini(re.sub(r"/\d+$", "", peptidoform.proforma))


def mq_to_dict(p: PSM) -> dict:
    """Extract relevant fields from a psm_utils PSM object into a flat dict.

    Selects the subset of PSM and peptidoform properties needed downstream:
    proforma sequence (w/o charge), plain sequence,
    evidence ID, precursor charge, spectrum metadata, and quality scores.

    Adjusted from Gorshkov et al., 2024.

    Args:
        p: A :class:`psm_utils.psm.PSM` object as returned by ``psm_utils.io.read_file``.

    Returns:
        Flat dictionary with one key per extracted property.
    """
    return {
        # ------ from the peptidoform obj. (part of the PSM obj.):
        "proforma": re.sub(r"/\d+$", "", p.peptidoform.proforma),  # w/o charge
        "sequence": p.peptidoform.sequence,
        "evidence": int(p.metadata["Evidence ID"]) if p.metadata["Evidence ID"] != "None" else None,
        "charge": p.peptidoform.precursor_charge,  # this is the precursor charge
        # ------ from PSM obj.:
        "spectrum_id": p.spectrum_id,
        "run": p.run,
        "score": p.score,
        "pep": p.pep,
        "precursor_mz": p.precursor_mz,  # observed
        "source": p.source,
        "rt": p.retention_time,
        "decoy": p.is_decoy,
    }


def read_MQ(
    msms_file: Path,
    fixed_mods: list,
) -> pd.DataFrame:
    """Read MaxQuant msms.txt, apply modifications, and return quality-filtered PSMs.

    Steps performed:
        1. Parse msms.txt via psm_utils into a PSMList (incl. legacy phospho notation, e.g. ``pS``, see
           :class:`LegacyAwareMSMSReader`).
        2. Rename variable modifications to UNIMOD notation using
           ``modification_mapping``.
        3. Add and apply fixed modifications (Carbamidomethyl on C is always
           included).
        4. Convert to a DataFrame and add explicit N- and C-terminal markers.
        5. Compute monoisotopic masses via :func:`compute_monoisotopic_mass`.
        6. Correct masses for the uncalibrated ppm shift from evidence.txt.
        7. Filter to Andromeda score ≥ 70 and non-decoy hits.

    Adjusted from Gorshkov et al., 2024.

    Args:
        msms_file: Path to the MaxQuant ``msms.txt`` file. The sibling
            ``evidence.txt`` file must exist in the same directory.
        fixed_mods: List of fixed modification strings in MaxQuant notation
            (e.g. ``["Carbamidomethyl (C)"]``), typically parsed from
            ``summary.txt``.

    Returns:
        DataFrame of high-quality PSMs with one row per spectrum, including
        ``proforma``, ``mass``, ``charge``, ``rt``, and ``ppm_shift`` columns.
    """
    logger.log(VERBOSE, f"Reading PSMs from {msms_file}")
    psms = LegacyAwareMSMSReader(msms_file).read_file()
    logger.debug(f"parsed {len(psms)} PSMs with psm_utils")

    psms.rename_modifications(modification_mapping)

    psms.add_fixed_modifications(to_fixed_mod_tuples(fixed_mods))
    psms.apply_fixed_modifications()

    logger.debug("Applying modifications & converting to DataFrame")
    psm_frame = pd.DataFrame([mq_to_dict(psm) for psm in psms])
    # c-term modifications to modifications of the last AA, add unmodified C- and N-termini
    psm_frame["proforma"] = psm_frame["proforma"].apply(standardize_termini)
    logger.debug(psm_frame, extra={"header": f"psm_frame (parsed MQ output), shape={psm_frame.shape}"})
    psm_frame["theor_mass"] = psm_frame["proforma"].apply(
        compute_monoisotopic_mass
    )  # done here w/ Method by Noah, cause value of psm_utils didn't cover mods in same way (?)

    logger.log(VERBOSE, f"Read {psm_frame.shape[0]} PSMs")

    # correcting masses to match non calibrated features
    evidence = pd.read_csv(msms_file.parent / "evidence.txt", sep="\t", index_col="id", low_memory=False)
    ppm_shift = (
        evidence.rename(lambda s: s.lower(), axis=1)
        .reindex(psm_frame["evidence"])["uncalibrated mass error [ppm]"]
        .values
    )
    ppm_shift = np.nan_to_num(ppm_shift, np.nanmedian(ppm_shift))
    psm_frame["ppm_shift"] = ppm_shift  # added by Noah
    psm_frame["mass"] = psm_frame["theor_mass"] * (1 + psm_frame["ppm_shift"] * 1e-6)
    logger.log(VERBOSE, f"Median mass shift: {np.median(ppm_shift):.3f} ppm")

    # high quality index
    hq = np.logical_and(
        psm_frame["score"] >= 70,
        ~psm_frame["decoy"],  # filter for andromeda score >= 70 & not being a decoy
    )

    logger.log(VERBOSE, f"{hq.sum()} of {len(hq)} PSMs pass the quality filter")

    return psm_frame[hq].copy()
