"""annotate charge state related & peptide sequence related features

Author: Ayla Schröder
"""

import re
from typing import Iterable

import numpy as np
import pandas as pd


def cs_are_consecutive(cs: list) -> bool:
    """Check if charge states are consecutive / skipped charge states

    Args:
        cs (list): list of charge states

    Returns:
        bool: True if input list contains consecutive CS, otherwise False

    Author:
        Ayla Schröder
    """
    return sorted(cs) == list(range(min(cs), max(cs) + 1))


def peptide_length_unimod(sequence: str) -> int:
    """Number of amino acids in a peptide sequence annotated with UNIMOD modifications.

    UNIMOD annotations in square brackets and the (even empty) N- & C-terminal `[]-` & `-[]` are not counted.

    Args:
        sequence (str): modified peptide sequence, e.g. `[]-AC[UNIMOD:4]DK-[]`

    Returns:
        int: number of amino acids, e.g. 4 for the example above

    Author:
        Ayla Schröder
    """
    peptide = sequence.split("-")[-2]
    cleaned_peptide = re.sub(r"\[.*?\]", "", peptide)

    return len(cleaned_peptide)


def number_of_basic_sites(sequence: str) -> int:
    """Count the potential protonation sites of a peptide.

    Counts every R, K & H in the sequence, plus one for an unmodified N-terminus (`[]-` prefix).

    Args:
        sequence (str): modified peptide sequence with terminal annotations, e.g. `[]-AC[UNIMOD:4]DK-[]`

    Returns:
        int: number of basic sites

    Author:
        Ayla Schröder
    """
    return sequence.count("R") + sequence.count("K") + sequence.count("H") + sequence.startswith("[]-")  # unmod. N-term


def number_of_different_CS_per_pept_from_columns(df: pd.DataFrame) -> pd.Series:
    """Count per peptide (row) the charge states with a non-zero, non-NaN intensity.

    To be applied to a df of charge state intensity columns, e.g. `df[["1","2","3","4","5","6"]]`.

    Args:
        df (pd.DataFrame): charge state intensity columns, one row per peptide

    Returns:
        pd.Series: number of observed charge states per row

    Author:
        Ayla Schröder
    """
    return ((df != 0) & df.notna()).sum(axis=1)


def number_of_different_CS_per_pept_from_single_column_w_vector(ser: pd.Series) -> pd.Series:
    """Count per peptide the non-zero entries of its charge state vector.

    To be applied to a single column containing either observed or relative charge state vectors,
    e.g. `ser = df["csd_vector"]`.

    Args:
        ser (pd.Series): column where each cell is a charge state vector (list of numbers)

    Returns:
        pd.Series: number of non-zero entries (= observed charge states) per vector

    Author:
        Ayla Schröder
    """
    return ser.apply(lambda x: sum(v != 0 for v in x))


def create_csd_vector_columns(
    df: pd.DataFrame,
    charge_cols: Iterable = ["1", "2", "3", "4", "5", "6"],
) -> pd.DataFrame:
    """Compute charge state distribution (CSD) vectors and add summary columns.

    Adds the columns:
        - `number_diff_cs`: number of observed charge states
        - `dominant_cs`: most abundant charge state (first one in case of ties)
        - `dominant_cs_vector`: one-hot vector marking the most abundant charge state(s)
        - `present_cs_vector`: binary vector marking observed charge states
        - `csd_vector`: relative intensities per charge state (sum to 1), rounded to 3 decimals
        - `intensity_sum`: summed intensity over all charge states

    Args:
        df (pd.DataFrame): input DataFrame with charge state intensities and metadata.
        charge_cols (Iterable, optional): charge state column names (charge states as strings, in ascending order).
            Defaults to ["1", "2", "3", "4", "5", "6"].

    Returns:
        pd.DataFrame: copy of df with the additional columns listed above.

    Author:
        Ayla Schröder
    """

    # Compute number of different charge states
    df = df.copy()
    df["number_diff_cs"] = number_of_different_CS_per_pept_from_columns(df[charge_cols])  # type: ignore

    # Compute 3 types of charge state vectors
    charge_vals = df[charge_cols].to_numpy()
    max_vals = np.nanmax(charge_vals, axis=1)
    sum_vals = np.nansum(charge_vals, axis=1)

    most_abund = (charge_vals == max_vals[:, None]).astype(int).tolist()
    charge_vals_int = [int(re.sub(r"\D", "", str(c))) for c in charge_cols]
    dom_cs = [charge_vals_int[i.index(1)] for i in most_abund]
    presence = ((~np.isnan(charge_vals)) & (charge_vals != 0)).astype(int).tolist()
    safe_sums = np.where(sum_vals == 0, 1, sum_vals)
    relative = np.nan_to_num(charge_vals) / safe_sums[:, None]
    relative = np.round(relative, 3).tolist()

    # Assign to DataFrame
    df["dominant_cs"] = dom_cs
    df["dominant_cs_vector"] = most_abund
    df["present_cs_vector"] = presence
    df["csd_vector"] = relative
    df["intensity_sum"] = sum_vals

    return df


def select_best_row(group):
    """Select the best CSD row from the rows of one modified sequence.

    The row with the most observed charge states wins; ties are broken by the highest ``min_andromeda_score``.

    Args:
        group: Rows of a single ``modified_sequence`` incl. the ``number_diff_cs`` & ``min_andromeda_score`` columns.

    Returns:
        DataFrame with the selected row.
    """
    if len(group) == 1:
        return group
    max_cs = group["number_diff_cs"].max()
    best_group = group[group["number_diff_cs"] == max_cs]
    if len(best_group) == 1:
        return best_group
    return best_group.loc[[best_group["min_andromeda_score"].idxmax()]]


def select_best_csd_per_sequence(csd_table: pd.DataFrame, charge_cols: list[str]) -> pd.DataFrame:
    """Reduce a wide CSD table (one row per feature group) to one annotated CSD row per modified sequence.

    Steps: add missing charge state columns (as NaN), drop ambiguous sequences (containing ``;``), add the CSD
    vector columns via :func:`create_csd_vector_columns` and keep the best row per sequence via
    :func:`select_best_row`.

    Args:
        csd_table: Wide CSD table of one raw file, as written to ``<raw>_csd_fg.parquet``.
        charge_cols: Charge state column names to use for the CSD vectors, in ascending order.

    Returns:
        DataFrame with one row per modified sequence; empty if *csd_table* is empty.

    Author:
        Ayla Schröder
    """
    if csd_table.empty:
        return csd_table

    csd_table = csd_table.copy()
    # all requested charge state columns need to be present - create missing ones
    for col in charge_cols:
        if col not in csd_table.columns:
            csd_table[col] = np.nan

    # drop rows with ambiguous sequences: have ";" in seq. column, separating several possible seq.
    csd_table_red = csd_table[~csd_table["modified_sequence"].str.contains(";")]

    # create standardized CSD annotation columns
    annotated = create_csd_vector_columns(csd_table_red, charge_cols=charge_cols)

    # select best row per sequence
    best_rows = [select_best_row(group) for _, group in annotated.groupby("modified_sequence")]
    return pd.concat(best_rows, axis=0) if best_rows else annotated


def add_peptide_annotations(df: pd.DataFrame) -> pd.DataFrame:
    """Add the sequence-derived columns ``proforma``, ``peptide_length`` & ``number_of_basic_sites``.

    ``proforma`` is a copy of ``modified_sequence``: a second column like this is needed, cause the sequence column is
    overwritten in the huggingface dataset class of dlomix.

    Args:
        df: Combined CSD table w/ a ``modified_sequence`` column (modified in-place).

    Returns:
        The annotated *df*.

    Author:
        Ayla Schröder
    """
    df["proforma"] = df["modified_sequence"]
    df["peptide_length"] = df["proforma"].apply(peptide_length_unimod)
    df["number_of_basic_sites"] = df["proforma"].apply(number_of_basic_sites)
    return df
