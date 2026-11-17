"""Tests of the MaxQuant sequence conversion in processing.psm (legacy phospho notation)."""

import pytest

from biosaur2_CSD_extraction.processing.psm import (
    handle_old_mq_mods,
    mq_modified_sequence_to_proforma,
    read_MQ,
    to_fixed_mod_tuples,
)


@pytest.mark.parametrize(
    "seq, expected",
    [
        ("_AApSK_", "_AAS[UNIMOD:21]K_"),
        ("_pTApYK_", "_T[UNIMOD:21]AY[UNIMOD:21]K_"),
        ("_AAS(Phospho (STY))K_", "_AAS(Phospho (STY))K_"),  # current notation stays as is
        ("_AASK_", "_AASK_"),
    ],
)
def test_handle_old_mq_mods(seq, expected):
    """Legacy lowercase-p phospho notation is converted, everything else stays unchanged."""
    assert handle_old_mq_mods(seq) == expected


@pytest.mark.parametrize(
    "modified_sequence, expected",
    [
        ("_AApSK_", "[]-AAS[UNIMOD:21]K-[]"),
        ("_AAS(Phospho (STY))K_", "[]-AAS[UNIMOD:21]K-[]"),  # same result as the legacy notation
        ("_(Acetyl (Protein N-term))AM(Oxidation (M))pTCK_", "[UNIMOD:1]-AM[UNIMOD:35]T[UNIMOD:21]C[UNIMOD:4]K-[]"),
    ],
)
def test_mq_modified_sequence_to_proforma(modified_sequence, expected):
    """Legacy & current MaxQuant notation result in the same ProForma sequence (incl. fixed Carbamidomethyl)."""
    assert mq_modified_sequence_to_proforma(modified_sequence, to_fixed_mod_tuples([])) == expected


def test_read_mq_legacy_phospho_notation(tmp_path):
    """read_MQ parses msms.txt w/ legacy phospho notation & gives the same result as for the current notation."""
    columns = ["Raw file", "Scan number", "Charge", "Modified sequence", "Proteins", "m/z", "Reverse",
               "Retention time", "PEP", "Score", "Evidence ID"]  # fmt: skip
    rows = [
        ["run1", "1", "2", "_AApSK_", "P1", "300.0", "", "10.0", "0.001", "100", "0"],
        ["run1", "2", "2", "_AAS(Phospho (STY))K_", "P1", "300.0", "", "11.0", "0.001", "100", "1"],
    ]
    (tmp_path / "msms.txt").write_text("\n".join("\t".join(r) for r in [columns, *rows]) + "\n")
    (tmp_path / "evidence.txt").write_text("id\tUncalibrated mass error [ppm]\n0\t1.0\n1\t1.0\n")

    psms = read_MQ(tmp_path / "msms.txt", [])
    assert psms["proforma"].tolist() == ["[]-AAS[UNIMOD:21]K-[]"] * 2
    assert psms["theor_mass"].nunique() == 1
