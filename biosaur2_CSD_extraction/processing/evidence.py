"""MS2-level charge state distribution (CSD) extraction from MaxQuant evidence.txt files.

Counterpart of the MS1-level extraction (:mod:`.csd`) for comparison purposes: instead of extracting additional
precursor features from the raw MS1 data, only the MS2-identified precursors listed in evidence.txt (incl. their
MaxQuant MS1 intensity) are used.

Filtering, grouping & aggregation follow the MS1 pipeline as closely as possible:
    - decoy removal & score >= 70 (as in :func:`.psm.read_MQ`)
    - ProForma translation via psm_utils, incl. fixed modifications from summary.txt (as in :func:`.psm.read_MQ`)
    - grouping of co-eluting charge states per raw file & modified sequence by overlapping RT windows
      (as in :func:`.feature_matching.groupPFMs`), duplicate charge states within a group are resolved as there:
      consecutive ones are merged, disjoint ones removed (see :func:`resolve_duplicate_charge_states`)
    - one wide CSD row per feature group (as in :func:`.csd.extract_csd_of_1raw_file`), reduced to the best
      CSD per raw file & modified sequence via :func:`.annotation.select_best_csd_per_sequence`

Author: Ayla Schröder
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..common import VERBOSE, find_raw_dir, logger
from .annotation import add_peptide_annotations, select_best_csd_per_sequence
from .psm import mq_modified_sequence_to_proforma, read_fixed_mods, to_fixed_mod_tuples

EVIDENCE_COLS = [
    "id",
    "Raw file",
    "Modified sequence",
    "Charge",
    "Mass",
    "Intensity",
    "Score",
    "Reverse",
    "Retention time",
    "Calibrated retention time",
    "Calibrated retention time start",
    "Calibrated retention time finish",
]

# columns of the PID-RID mapping table that are merged into the output, if a mapping table is given
MAPPING_COLS = ["PXD_id", "raw_file", "PXD_id_int_categ", "raw_file_int_categ"]


def assign_feature_groups(df: pd.DataFrame) -> np.ndarray:
    """Group co-eluting entries of the same raw file & modified sequence, analog to groupPFMs of the MS1 pipeline.

    Starting from each not yet grouped entry (in order of RT start), all entries w/ an overlapping RT window
    (rt_start <= end & rt_end >= start) join its group. If some of them already belong to a group, the ungrouped ones
    are added to that (the first, in case of several) group. The mass criterion of groupPFMs is always met, cause all
    entries share the same sequence.

    Args:
        df: entries w/ columns raw_file, modified_sequence, rt_start & rt_end, sorted by these columns

    Returns:
        feature group ID per entry (unique per raw file), in row order of df

    Author:
        Ayla Schröder
    """
    starts = df["rt_start"].to_numpy()
    ends = df["rt_end"].to_numpy()
    keys = (df["raw_file"].astype(str) + "|" + df["modified_sequence"]).to_numpy()
    bounds = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    bounds = np.concatenate([[0], bounds, [len(df)]])

    group_ids = np.full(len(df), -1, dtype=np.int64)
    next_id = 0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi - lo == 1:  # most common case, nothing to group
            group_ids[lo] = next_id
            next_id += 1
            continue
        s, e, ids = starts[lo:hi], ends[lo:hi], group_ids[lo:hi]  # ids is a view, modified in-place
        for i in range(hi - lo):
            if ids[i] != -1:
                continue
            candidates = (s <= e[i]) & (e >= s[i])
            occupied = candidates & (ids != -1)
            if occupied.any():
                ids[candidates & ~occupied] = ids[occupied].min()
            else:
                ids[candidates] = next_id
                next_id += 1
    return group_ids


def load_filtered_evidence(
    evidence_path: Path,
    raw_files: set[str] | None,
    min_charge: int,
    max_charge: int,
    min_score: float = 70,
    fixed_mods: list[str] | None = None,
) -> pd.DataFrame:
    """Read evidence.txt, filter it & translate the modified sequences to ProForma.

    Removes decoys, entries w/ score < min_score (incl. match-between-runs entries w/o score), charge states outside
    [min_charge, max_charge], entries w/o intensity, raw files not in raw_files & sequences w/ modifications without
    UNIMOD mapping (e.g. Acetyl (K), which in the MS1 pipeline never matches a biosaur2 feature due to a wrong mass).

    Args:
        evidence_path: path of the evidence.txt
        raw_files: raw files to keep; ``None`` keeps all
        min_charge: minimum charge state
        max_charge: maximum charge state
        min_score: minimum Andromeda score. Defaults to 70.
        fixed_mods: fixed modifications in MaxQuant notation. Defaults to ``None`` (= read from the summary.txt
            next to evidence.txt, if present).

    Returns:
        1 row per evidence entry w/ the columns of EVIDENCE_COLS, plus raw_file, modified_sequence, rt_start & rt_end
        (uncalibrated RT window, like the RTs of biosaur2 features)

    Author:
        Ayla Schröder
    """
    header = pd.read_csv(evidence_path, sep="\t", nrows=0).columns
    df = pd.read_csv(
        evidence_path, sep="\t", usecols=[c for c in EVIDENCE_COLS if c in header], low_memory=False
    ).reindex(columns=EVIDENCE_COLS)
    n_total = len(df)
    df["raw_file"] = df["Raw file"].astype(str)

    in_raw_files = df["raw_file"].isin(raw_files) if raw_files is not None else pd.Series(True, index=df.index)
    keep = (
        in_raw_files
        & (df["Reverse"].fillna("").astype(str).str.strip() != "+")
        & (df["Score"] >= min_score)
        & df["Charge"].between(min_charge, max_charge)
        & (df["Intensity"] > 0)
    )
    logger.log(
        VERBOSE,
        f"{evidence_path}: {keep.sum()} of {n_total} entries pass the filters (raw file, decoy, score, charge, "
        f"intensity); {(~in_raw_files).sum()} entries are from not considered raw files",
    )
    df = df[keep].copy()

    if fixed_mods is None:
        fixed_mods = read_fixed_mods(evidence_path.parent / "summary.txt", missing_ok=True)
    fixed_mod_tuples = to_fixed_mod_tuples(fixed_mods)
    logger.debug(f"fixed modifications: {fixed_mod_tuples}")

    proforma = {s: mq_modified_sequence_to_proforma(s, fixed_mod_tuples) for s in df["Modified sequence"].unique()}
    df["modified_sequence"] = df["Modified sequence"].map(proforma)

    unmapped_pattern = r"\[(?!UNIMOD:\d+\])([^\]]+)\]"
    unmapped = df["modified_sequence"].str.contains(r"\[(?!UNIMOD:\d+\])[^\]]+\]")
    if unmapped.any():
        mods = df.loc[unmapped, "modified_sequence"].str.findall(unmapped_pattern).explode()
        logger.log(
            VERBOSE,
            f"dropping {unmapped.sum()} entries w/ unmapped modifications (# occurrences): "
            f"{mods.value_counts().to_dict()}",
        )
        df = df[~unmapped]

    # uncalibrated RT window: shift calibrated start & finish by the calibration offset of the entry
    calib_offset = df["Calibrated retention time"] - df["Retention time"]
    df["rt_start"] = df["Calibrated retention time start"] - calib_offset
    df["rt_end"] = df["Calibrated retention time finish"] - calib_offset
    no_rt = df[["rt_start", "rt_end"]].isna().any(axis=1)
    if no_rt.any():
        logger.warning(f"{evidence_path}: dropping {no_rt.sum()} entries w/o RT window")
        df = df[~no_rt]

    return df


def resolve_duplicate_charge_states(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve charge states occurring several times within a feature group, analog to groupPFMs of the MS1 pipeline.

    Per feature group & charge state w/ several entries:
        - consecutive (the RT windows of the entries form a chain of overlapping windows, sorted by RT start): the
          entry w/ the highest intensity is kept (MS1: the feature w/ the highest apex intensity)
        - disjoint (>= 1 gap between the RT windows of the entries): all entries of this charge state are removed
          from the feature group, the other charge states stay (MS1: the scan lists of the features have a gap > 1
          missing scan; RT windows instead of scan lists, as the evidence.txt has no scans)

    Args:
        df: filtered evidence w/ the columns feature_group_id, charge (str), rt_start, rt_end & Intensity

    Returns:
        df w/ at most 1 entry per feature group & charge state

    Author:
        Ayla Schröder
    """
    keys = ["feature_group_id", "charge"]
    df = df.sort_values(keys + ["rt_start", "rt_end"], kind="mergesort")
    # gap between an entry & all entries of the same group & charge state before it (sorted by RT start)
    latest_previous_end = df.groupby(keys, sort=False)["rt_end"].cummax()
    latest_previous_end = latest_previous_end.groupby([df[k] for k in keys], sort=False).shift()
    disjoint = (df["rt_start"] > latest_previous_end).groupby([df[k] for k in keys], sort=False).transform("any")
    n_cases = int((df.groupby(keys, sort=False)["rt_start"].transform("size") > 1).sum())  # entries involved
    logger.debug(
        f"""duplicate charge states: {n_cases} entries involved,
        {int(disjoint.sum())} of them in disjoint cases (removed)"""
    )
    df = df[~disjoint]

    n_before = len(df)
    df = df.sort_values("Intensity", ascending=False, kind="mergesort").drop_duplicates(keys)
    logger.debug(f"merged {n_before - len(df)} consecutive duplicate charge states within feature groups")
    return df


def aggregate_evidence_csds(df: pd.DataFrame) -> pd.DataFrame:
    """Group co-eluting charge states & pivot them into 1 wide CSD row per feature group, analog to aggregate_csd.

    In case a charge state occurs several times within a feature group, consecutive entries are merged (highest
    intensity kept) & disjoint ones removed, as in the MS1 pipeline (see :func:`resolve_duplicate_charge_states`).

    Args:
        df: filtered evidence, as returned by :func:`load_filtered_evidence`

    Returns:
        1 row per feature group, w/ 1 column per observed charge state (str) holding the intensity, plus raw_file,
        modified_sequence, feature_source, evidence_ids, feature_group_id, andromeda_scores, min_andromeda_score,
        mean_calib_mass, mean_rt_apex, min_rt_start & max_rt_end; sorted column names

    Author:
        Ayla Schröder
    """
    df = df.sort_values(["raw_file", "modified_sequence", "rt_start", "rt_end"], kind="mergesort")
    df["feature_group_id"] = assign_feature_groups(df)
    df["charge"] = df["Charge"].astype(int).astype(str)

    df = resolve_duplicate_charge_states(df)

    group_cols = ["raw_file", "feature_group_id"]
    intensities = df.pivot(index=group_cols, columns="charge", values="Intensity")
    meta = df.groupby(group_cols).agg(
        modified_sequence=("modified_sequence", "first"),
        evidence_ids=("id", list),
        andromeda_scores=("Score", list),
        min_andromeda_score=("Score", "min"),
        mean_calib_mass=("Mass", "mean"),
        mean_rt_apex=("Retention time", "mean"),
        min_rt_start=("rt_start", "min"),
        max_rt_end=("rt_end", "max"),
    )
    csd_table = intensities.join(meta).reset_index()
    csd_table.columns.name = None
    csd_table["feature_source"] = "maxquant_evidence"
    csd_table["feature_group_id"] = csd_table["feature_group_id"].astype(str)
    return csd_table.reindex(columns=sorted(csd_table.columns))


def extract_ms2_csd_of_1mq_file(
    evidence_path: Path,
    project_id: str,
    overwrite: bool,
    min_charge: int,
    max_charge: int,
    min_score: float = 70,
    output_path: Path | None = None,
    mapping: pd.DataFrame | None = None,
) -> Path | None:
    """Full MS2-level CSD extraction of all raw files of a single evidence.txt (= 1 MaxQuant search).

    Raw files considered: if *mapping* is given, the raw files listed there for *project_id* (no raw data needed);
    otherwise those whose .raw file is found next to the evidence.txt or up to 2 levels above it
    (via :func:`~..common.find_raw_dir`, as in the MS1 pipeline).

    Args:
        evidence_path: path of the MaxQuant evidence.txt; a summary.txt next to it is used for the fixed mods
        project_id: project ID, e.g. ``"PXD029512"``, saved in the ``PXD_id`` column
        overwrite: re-process, if the output exists already
        min_charge: minimum charge state
        max_charge: maximum charge state
        min_score: minimum Andromeda score. Defaults to 70.
        output_path: output parquet, the pipeline uses ``<root>/MS2_extraction/<project>_ms2_csd_per_raw.parquet``.
            Defaults to ``None`` (= ``ms2_csd_combined.parquet`` next to evidence.txt).
        mapping: known PID-RID mapping table w/ the columns of MAPPING_COLS. Defaults to ``None``.

    Returns:
        path of the output file; ``None`` if no CSDs are left

    Author:
        Ayla Schröder
    """
    if output_path is None:
        output_path = evidence_path.parent / "ms2_csd_combined.parquet"
    if output_path.exists() and not overwrite:
        logger.info(f"{output_path} exists already, skipping {evidence_path}")
        return output_path

    if mapping is not None:
        project_mapping = mapping.loc[mapping["PXD_id"] == project_id, MAPPING_COLS].copy()
        project_mapping["raw_file"] = project_mapping["raw_file"].astype(str)
        raw_files = set(project_mapping["raw_file"])
        if not raw_files:
            logger.warning(f"{project_id}: no raw files listed in the mapping table, nothing written")
            return None
    else:
        evidence_raw_files = pd.read_csv(evidence_path, sep="\t", usecols=["Raw file"])["Raw file"].astype(str)
        raw_files = {rf for rf in evidence_raw_files.unique() if find_raw_dir(evidence_path, rf)[0] is not None}
    logger.log(VERBOSE, f"{project_id}: {len(raw_files)} raw files considered for {evidence_path}")

    evidence = load_filtered_evidence(evidence_path, raw_files, min_charge, max_charge, min_score)
    if evidence.empty:
        logger.warning(f"{project_id}: no evidence entries left after filtering, nothing written")
        return None

    csd_table = aggregate_evidence_csds(evidence)
    logger.log(VERBOSE, f"{project_id}: {len(csd_table)} feature groups from {len(evidence)} evidence entries")

    # reduce to 1 CSD per seq. & raw file based on max. nr. of CS & andromeda score
    charge_cols = [str(z) for z in range(min_charge, max_charge + 1)]
    combined = pd.concat(
        [select_best_csd_per_sequence(raw_df, charge_cols) for _, raw_df in csd_table.groupby("raw_file")], axis=0
    )

    # further annotation, as in the MS1 pipeline
    combined = add_peptide_annotations(combined)
    combined["PXD_id"] = project_id
    if mapping is not None:
        combined = combined.merge(project_mapping, on=["PXD_id", "raw_file"], how="left")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, index=False)
    logger.info(
        f"{project_id}: wrote {len(combined)} CSDs ({combined['raw_file'].nunique()} raw files) to {output_path}"
    )
    return output_path
