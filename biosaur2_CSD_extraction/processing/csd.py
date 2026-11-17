"""Charge State Distribution (CSD) extraction: feature AUC integration, feature group aggregation,
and per-raw-file CSD table generation.

This module implements the core CSD preparation described in Gorshkov et al.,
2024, with the following adjustments:
  - Aggregation across charges uses trapezoidal AUC instead of apex intensity.
  - Feature grouping and sequence transfer are handled upstream in
    :mod:`feature_matching`.

Core logic taken from / adjusted from Gorshkov et al., 2024.
"""

import logging
from ast import literal_eval
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import VERBOSE, find_raw_dir, logger
from .annotation import add_peptide_annotations, select_best_csd_per_sequence
from .feature_matching import groupPFMs, matchPSM
from .psm import read_fixed_mods, read_MQ


def AUC(x, y) -> float:
    """Compute the area under a chromatographic peak using the trapezoidal rule.

    Taken from Gorshkov et al., 2024.

    Args:
        x: Array of retention time values.
        y: Array of intensity values corresponding to *x*.

    Returns:
        Scalar area estimate (trapezoidal sum).
    """
    # x = RTs, y = intensities
    # element-wise addition / subtraction operation
    return (0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])).sum()


def aggregate_csd(g) -> dict:
    """Pivot a per-feature-entry sub-DataFrame into a wide-format CSD dict keyed by charge state.

    Converts the long-format feature table (one row per charge state) into a
    dict where numeric charge states are keys and AUC areas are values, plus
    metadata fields. Called per group of a ``groupby(...)`` to produce
    the final CSD table.

    Adjusted from Gorshkov et al., 2024.

    Args:
        g: Sub-DataFrame for a single ``feature_group_id`` (after filtering to
            rows with an assigned sequence), containing ``charge``, ``area``,
            ``raw_file``, ``modified_sequence``, ``source``, ``feature_id``,
            ``andromeda_score``, ``massCalib``, ``rtApex``, ``rtStart``, and
            ``rtEnd`` columns.

    Returns:
        Dictionary with charge states as keys (``int``), AUC areas as values,
        plus the metadata keys ``raw_file``, ``modified_sequence``,
        ``feature_source``, ``feature_ids``, ``feature_group_id``,
        ``andromeda_scores``, ``min_andromeda_score`` (if any score is
        available), ``mean_calib_mass``, ``mean_rt_apex``, ``min_rt_start``,
        and ``max_rt_end``.
    """
    # g is a sub-df for a particular feature group id
    # returns a dict - used for transforming long form table into wide form table
    result = {k: v for k, v in zip(g["charge"], g["area"])}
    result["raw_file"] = g["raw_file"].iloc[0]
    result["modified_sequence"] = g["modified_sequence"].iloc[0]
    result["feature_source"] = g["source"].iloc[0]
    result["feature_ids"] = g["feature_id"].to_list()
    result["feature_group_id"] = g["feature_group_id"].iloc[0]
    result["andromeda_scores"] = [
        x for xs in g["andromeda_score"].tolist() for x in xs
    ]  # this is a list of strings, some of them empty

    tmp = [float(x) for x in result["andromeda_scores"] if x != ""]
    if tmp:
        # list is not empty
        result["min_andromeda_score"] = min(tmp)

    result["mean_calib_mass"] = g["massCalib"].mean()
    result["mean_rt_apex"] = g["rtApex"].mean()
    result["min_rt_start"] = g["rtStart"].min()
    result["max_rt_end"] = g["rtEnd"].max()

    return result


@dataclass(eq=False)  # eq=False: hashable by identity, so tasks can be used as dict keys
class RawFileTask:
    """CSD extraction task of a single raw file of an msms.txt (phase 2 of the CSD extraction).

    Attributes:
        rf_name: Raw file base name, as in the ``Raw file`` column of msms.txt.
        rawfile_path: Path to the ``.raw`` file.
        base_path: Dir of the raw file, holding all intermediate files of it.
        psms: Quality-filtered PSMs of this raw file (from :func:`~.psm.read_MQ`); ``None`` if an existing
            ``_csd_fg.parquet`` is reused.
    """

    rf_name: str
    rawfile_path: Path
    base_path: Path
    psms: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def features_path(self) -> Path:
        """biosaur2 feature table of the raw file (``<raw file>.features.tsv`` next to it)."""
        return self.base_path / f"{self.rf_name}.features.tsv"

    @property
    def csd_output(self) -> Path:
        """Processing result per raw file ("wide" format table w/ CSD per feature group)."""
        return self.base_path / f"{self.rf_name}_csd_fg.parquet"

    def __str__(self) -> str:
        """The raw file path, e.g. for log messages & the item names of :func:`~..common.run_parallel`."""
        return str(self.rawfile_path)


def prepare_raw_file_tasks(msms_file_path: Path, overwrite: bool) -> list[RawFileTask]:
    """Phase 1 of the CSD extraction of an msms.txt: read & quality-filter its PSMs & split them per raw file.

    Raw files w/o .raw file (searched via :func:`~..common.find_raw_dir`) or w/o biosaur2 ``.features.tsv`` are
    skipped w/ a warning. Raw files w/ an existing ``_csd_fg.parquet`` are reused unless *overwrite* is set - if
    that's the case for all raw files, msms.txt isn't parsed at all.

    Known limitation: the fixed modifications are read once per msms.txt (from its ``summary.txt``), i.e. all raw
    files of a search are assumed to share the same fixed modifications.

    Args:
        msms_file_path: Path to the MaxQuant ``msms.txt`` file. Sibling files ``summary.txt`` and ``evidence.txt``
            must exist.
        overwrite: If ``True``, re-process raw files w/ an existing ``_csd_fg.parquet``.

    Returns:
        One task per raw file to process (``psms`` set) or to reuse (``psms`` is ``None``).

    Author:
        Ayla Schröder
    """
    # cheap check first, which raw files need to be processed at all
    rf_names = pd.read_csv(msms_file_path, sep="\t", usecols=["Raw file"])["Raw file"].astype(str).unique()
    tasks = []
    for rf_name in sorted(rf_names):
        rawfile_path, base_path = find_raw_dir(msms_file_path, rf_name)
        if rawfile_path is None:
            continue  # find_raw_dir already logged a warning
        task = RawFileTask(rf_name, rawfile_path, base_path)
        if not task.features_path.exists():
            logger.warning(
                f"biosaur2 features file not found for {rf_name}, the rest of the steps will be skipped for this "
                "raw file"
            )
            continue
        tasks.append(task)

    to_process = [t for t in tasks if overwrite or not t.csd_output.exists()]
    logger.log(VERBOSE, f"{msms_file_path}: {len(to_process)} of {len(tasks)} raw files need to be processed")
    if not to_process:
        return tasks

    # modified from Gorshkov et al., 2024 extract_CSD_phospho.py main()
    # fixed modifications from summary.txt, read once per msms.txt (see docstring)
    fixed_mods = read_fixed_mods(msms_file_path.parent / "summary.txt")
    psm_frame = read_MQ(msms_file_path, fixed_mods)
    psms_per_raw = dict(list(psm_frame.groupby("run")))

    prepared = []
    for task in tasks:
        if task in to_process:
            if task.rf_name not in psms_per_raw:
                logger.warning(f"{task.rf_name}: no PSMs left after quality filtering, skipping this raw file")
                continue
            task.psms = psms_per_raw[task.rf_name]
        prepared.append(task)
    return prepared


def extract_csd_of_1raw_file(task: RawFileTask) -> Path | None:
    """Phase 2 of the CSD extraction of an msms.txt: CSDs per feature group of a single raw file.

    1. Loads the corresponding biosaur2 ``.features.tsv`` file.
    2. Matches PSMs to features (:func:`~.feature_matching.matchPSM`) and groups co-eluting charge states
       (:func:`~.feature_matching.groupPFMs`).
    3. Propagates peptide sequences to ungrouped charge state features within each group.
    4. Computes trapezoidal AUC intensities for each feature.
    5. Writes a wide-format CSD parquet (one row per feature group, columns = charge states) & for debugging (-vv)
       an identified-features parquet.

    Modified from Gorshkov et al., 2024.

    Args:
        task: Raw file task from :func:`prepare_raw_file_tasks`. If its ``psms`` are ``None``, the existing
            ``_csd_fg.parquet`` is reused.

    Returns:
        Path to the ``_csd_fg.parquet``; ``None`` if no features are left after grouping.
    """
    rf_name, base_path, psms = task.rf_name, task.base_path, task.psms
    features_path, csd_output = task.features_path, task.csd_output
    if psms is None:
        logger.info(f"{csd_output} file already exists, reusing it for the combined output")
        return csd_output

    logger.info(f"{rf_name}: processing {psms.shape[0]} PSMs")

    id_features_output = base_path / f"{rf_name}_identified_features_biosaur.parquet"

    # load features extracted by biosaur2
    features = pd.read_csv(
        features_path,
        sep="\t",
        converters={
            "mono_hills_intensity_list": literal_eval
        },  # parse the content of these columns to lists - are otherwise a string
    )
    logger.log(VERBOSE, f"Read {features.shape[0]} features")

    logger.log(VERBOSE, f"Mapping {psms.shape[0]} MQ-PSMs to biosaur2 features")
    features.insert(
        0, "feature_id", range(1, 1 + len(features))
    )  # unique identifier for each biosaur2 feature (added by Ayla)
    features["match"] = ""
    features["andromeda_score"] = ""

    psms.apply(
        matchPSM, axis=1, features=features
    )  # modifies in-place, adds column with matching peptide seq. to features table,
    # matching is based on RTstart, RTend, charge & mass (incl. some tolerance)
    features["match"] = features["match"].apply(
        lambda s: ";".join(set(s.strip(";").split(";")))
    )  # "match" column contains peptide seq.; if several peptide seq. matched --> str w/ concatenated seq.
    features["andromeda_score"] = features["andromeda_score"].apply(lambda s: set(s.strip(";").split(";")))
    features["match_count"] = features["match"].str.count(";") + 1
    features.loc[features["match"] == "", "match_count"] = 0
    logger.log(
        VERBOSE,
        f"""{features.shape} | Found PFMs (= matches between biosaur2 features & parsed MQ-results):
        {Counter(features["match_count"])}  <-- displayed features counts are split
        by # of matches to unique peptide seq.)""",
    )

    logger.debug("Grouping PFMs")
    groupPFMs(features)  # modifies in-place --> removes features that couldn't be matched to a peptide seq.,
    # groups features w/ matching mass & RT, removes the rest introduces unique feature_group_id column:
    # each entry in the resulting table has a unique combo of feature_group_id + charge
    # a unique peptide sequence (match) + charge combo can be assigned several feature_group_id's
    # --> different RT ranges per creation
    # each feature_group_id (= each feature group) needs to have at least 1 pep. seq. assigned to it

    # transfer seq. to all participants of a feature group
    features.loc[:, "match"] = features.match.astype(str)
    features["modified_sequence"] = features["match"].copy()
    counter = 0
    for feat, feat_df in features.groupby("feature_group_id"):
        # only deal with feature groups where there is a need for transfer
        if (feat != -1) & (0 in feat_df["match_count"].values):
            counter += 1
            # assign sequ. occuring in feature group - retrieval of seq. is so convoluted due to empty stings
            features.loc[feat_df[(feat_df["match_count"] == 0)].index, "modified_sequence"] = list(
                filter(bool, feat_df["match"].unique())
            )[0]
    # source & label columns (source is kept in the CSD table, the rest only in the debug output)
    features["source"] = "biosaur2"
    features["level1_biosaur"] = ""
    features.loc[features.match_count > 0, "level1_biosaur"] = "x"
    features["level2_biosaur"] = ""
    features.loc[
        ((features.match_count == 0) & (features.feature_group_id != -1)),
        "level2_biosaur",
    ] = "x"
    features["feature_group_id"] = features["feature_group_id"].astype(str)
    features["feature_id"] = features["feature_id"].astype(str)
    features["label"] = features[["feature_group_id", "feature_id", "level1_biosaur"]].agg("|".join, axis=1)
    features["mz_rounded"] = features["mz"].round(3)
    features["charge"] = features["charge"].astype(str)
    features["mz_rounded"] = features["mz_rounded"].astype(str)
    features["datasource_featureID_z_mz"] = features[["source", "label", "charge", "mz_rounded"]].agg("_".join, axis=1)
    features["intensity_lists"] = features["mono_hills_intensity_list"]
    # calc. individual RT values - assumption: equally spaced
    features["rt_lists"] = features.apply(lambda row: np.linspace(row.rtStart, row.rtEnd, row.nScans), axis=1)
    features["area"] = features.apply(
        lambda row: AUC(np.array(row["rt_lists"]), np.array(row["mono_hills_intensity_list"])),
        axis=1,
    )

    logger.log(
        VERBOSE,
        f"""biosaur2 features table w/ grouped PFMs, shape={features.shape},
        # features assigned to a group={len(features[features.feature_group_id != -1])},
        # unique feature_group_ids={len(features.feature_group_id.drop_duplicates())},
        # # unique peptide seq (incl. mods)={len(features.match.drop_duplicates())},
        # # of feature groups with peptide ID transfer={counter}""",
    )

    if features.shape[0] == 0:
        logger.warning(f"{rf_name} - no features left after grouping, the rest will be skipped")
        return None

    # reduce to those entries w/ identification
    feature_out_df_filt = features[features.modified_sequence.str.len() > 0].copy()
    feature_out_df_filt["raw_file"] = rf_name
    if logger.isEnabledFor(logging.DEBUG):
        # intermediate output, only written for debugging (-vv)
        feature_out_df_filt.to_parquet(id_features_output, index=False)
        logger.debug(f"{rf_name}: wrote identified features to {id_features_output}")

    # transform feature-centric table /w separate CS to CSD format per feature_group_id ("wide" table),
    # using area as intensity measure - can have several occurences per modified_sequence!
    csd_table = pd.DataFrame(
        [aggregate_csd(g) for _, g in feature_out_df_filt.groupby("feature_group_id")]
    )  # basically a pivot transformation, bringing charges into wide format
    csd_table.rename(
        columns={k: v for k, v in zip(csd_table.columns, csd_table.columns.astype(str))},
        inplace=True,
    )
    csd_table = csd_table.reindex(columns=sorted(csd_table.columns))
    csd_table.to_parquet(
        csd_output, index=False
    )  # save the CSD per feature groups - not yet aggregated to peptides & with abs. intensity values
    logger.log(VERBOSE, f"{rf_name}: wrote {csd_table.shape[0]} feature groups to {csd_output}")

    return csd_output


def combine_csds_of_1mq_file(
    msms_file_path: Path,
    csd_paths: list[Path],
    min_charge: int,
    max_charge: int,
    output_path: Path | None = None,
    project_id: str | None = None,
) -> Path | None:
    """Phase 3 of the CSD extraction of an msms.txt: combine the CSDs of its raw files into one annotated table.

    Reduces each raw file's CSDs to the best CSD per sequence (based on max. nr. of CS & andromeda score, see
    :func:`~.annotation.select_best_csd_per_sequence`) & annotates them.

    Args:
        msms_file_path: Path to the MaxQuant ``msms.txt`` file, used for the default output path & logging.
        csd_paths: ``_csd_fg.parquet`` files of the raw files of this msms.txt.
        min_charge: Minimum charge state to include in the CSD.
        max_charge: Maximum charge state to include in the CSD.
        output_path: Output parquet of the CSDs combined for this msms.txt. Defaults to ``None``
            (= ``ms1_csd_combined.parquet`` next to msms.txt).
        project_id: If given, saved in a ``PXD_id`` column of the combined output. Defaults to ``None``.

    Returns:
        Path to the combined output; ``None`` if no CSDs are available.
    """
    # charge state columns of the CSD vectors, derived from the requested charge range
    charge_cols = [str(z) for z in range(min_charge, max_charge + 1)]

    one_csd_df_per_raw_n_seq = []
    for csd_path in csd_paths:
        selected_df = select_best_csd_per_sequence(pd.read_parquet(csd_path), charge_cols)
        if selected_df.empty:
            logger.warning(f"{csd_path} - no CSDs with unambiguous sequence, nothing to add to the combined output")
            continue
        one_csd_df_per_raw_n_seq.append(selected_df)

    if not one_csd_df_per_raw_n_seq:
        logger.warning(f"no CSDs available for any raw file of {msms_file_path}, no combined output written")
        return None

    # combine outputs per msms.txt
    combined = pd.concat(one_csd_df_per_raw_n_seq, axis=0)

    # further annotation
    combined = add_peptide_annotations(combined)
    if project_id is not None:
        combined["PXD_id"] = project_id

    # save next to msms.txt, or in the given (e.g. central, project-centric) location
    if output_path is None:
        output_path = msms_file_path.parent / "ms1_csd_combined.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, index=False)
    logger.info(
        f"CSDs combined for {msms_file_path}, annotated and reduced to best CSD per seq. & raw file: {output_path}"
    )
    return output_path
