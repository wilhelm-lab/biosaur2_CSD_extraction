"""Tests of the duplicate charge state resolution of the MS2-level extraction in processing.evidence."""

import pandas as pd

from biosaur2_CSD_extraction.processing.evidence import resolve_duplicate_charge_states


def _entries(rows):
    """rows: (feature_group_id, charge, rt_start, rt_end, intensity)"""
    return pd.DataFrame(rows, columns=["feature_group_id", "charge", "rt_start", "rt_end", "Intensity"])


def test_unique_charge_states_stay():
    df = _entries([(0, "2", 1.0, 2.0, 10.0), (0, "3", 1.5, 2.5, 5.0), (1, "2", 8.0, 9.0, 7.0)])
    assert len(resolve_duplicate_charge_states(df)) == 3


def test_consecutive_duplicates_keep_the_most_intense():
    """overlapping RT windows of the same charge state: merged, the most intense entry stays"""
    df = _entries([(0, "2", 1.0, 2.0, 10.0), (0, "2", 1.8, 3.0, 20.0), (0, "3", 1.5, 2.5, 5.0)])
    out = resolve_duplicate_charge_states(df).set_index("charge")
    assert set(out.index) == {"2", "3"}
    assert out.loc["2", "Intensity"] == 20.0


def test_disjoint_duplicates_are_removed_but_not_the_other_charge_states():
    """RT windows w/ a gap: all entries of this charge state are removed, the other charge states stay"""
    df = _entries([(0, "2", 1.0, 2.0, 10.0), (0, "2", 3.0, 4.0, 20.0), (0, "3", 1.5, 3.5, 5.0)])
    out = resolve_duplicate_charge_states(df)
    assert out.charge.tolist() == ["3"]


def test_chain_of_overlaps_is_consecutive_even_if_the_first_and_last_do_not_overlap():
    df = _entries([(0, "2", 1.0, 2.0, 10.0), (0, "2", 1.9, 3.0, 30.0), (0, "2", 2.9, 4.0, 20.0)])
    out = resolve_duplicate_charge_states(df)
    assert len(out) == 1 and out.Intensity.iloc[0] == 30.0


def test_a_wide_first_window_covers_a_later_one():
    """the 3rd window overlaps the 1st (wide) one, although not the 2nd --> no gap"""
    df = _entries([(0, "2", 1.0, 10.0, 10.0), (0, "2", 2.0, 3.0, 20.0), (0, "2", 5.0, 6.0, 15.0)])
    out = resolve_duplicate_charge_states(df)
    assert len(out) == 1 and out.Intensity.iloc[0] == 20.0


def test_duplicates_are_resolved_per_feature_group():
    df = _entries(
        [
            (0, "2", 1.0, 2.0, 10.0),
            (0, "2", 3.0, 4.0, 20.0),  # disjoint in group 0
            (1, "2", 1.0, 2.0, 10.0),
            (1, "2", 1.5, 4.0, 20.0),  # consecutive in group 1
        ]
    )
    out = resolve_duplicate_charge_states(df)
    assert out.feature_group_id.tolist() == [1] and out.Intensity.iloc[0] == 20.0
