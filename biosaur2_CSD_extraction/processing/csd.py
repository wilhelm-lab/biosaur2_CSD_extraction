"""Charge State Distribution (CSD) extraction: XIC integration, feature group aggregation,
and per-raw-file CSD table generation.

This module implements the core CSD preparation described in Gorshkov et al.,
2024, with the following adjustments:
  - Aggregation across charges uses trapezoidal AUC instead of apex intensity.
  - An optional second TRFP XIC pass can supplement biosaur2 features with
    additional charge states not detected in the initial feature extraction.
  - Feature grouping and sequence transfer are handled upstream in
    :mod:`feature_matching`.

Core logic taken from / adjusted from Gorshkov et al., 2024.
"""

import json
import logging
import subprocess
from ast import literal_eval
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import CalledProcessError

import numpy as np
import pandas as pd

from ..common import PROTON, VERBOSE, find_raw_dir, logger
from .annotation import add_peptide_annotations, select_best_csd_per_sequence
from .feature_matching import groupPFMs, matchPSM
from .psm import read_fixed_mods, read_MQ


def extract_feature_properties(group, faims_mode=False):
    """Aggregate mass and RT properties per feature group for use as TRFP XIC query input.

    Applied to a sub-DataFrame belonging to a single ``feature_group_id``.
    Returns one row per unique peptide sequence assigned to the group, with:
    ``mass`` (mean), ``rtApex`` (mean), ``rtStart`` (min), ``rtEnd`` (max), and
    optionally ``FAIMS`` (mean).

    Only groups that have at least one peptide sequence assigned are processed;
    the function returns ``None`` for groups without any match.

    Taken from Gorshkov et al., 2024.

    Args:
        group: Sub-DataFrame for a single ``feature_group_id``, containing
            ``match``, ``massCalib``, ``rtApex``, ``rtStart``, ``rtEnd``, and
            optionally ``FAIMS`` columns.
        faims_mode: If ``True``, also aggregate the ``FAIMS`` column.
            Defaults to ``False``.

    Returns:
        DataFrame indexed by peptide sequence with aggregated properties, or
        ``None`` if no sequence is assigned to the group.
    """
    # this is a check to only process feature groups that have a peptide sequence assigned
    group["sequence"] = group["match"].str.replace(r"\/\d+?", "", regex=True)
    sequence_vect = group.loc[group["match"].astype(str) != "", "sequence"].str.split(";", expand=True).values.flatten()
    sequence_vect = np.unique(sequence_vect[sequence_vect is not None])

    if len(sequence_vect) > 0:
        if faims_mode:
            feat_vect = [
                group.agg(
                    {
                        "massCalib": "mean",
                        "rtApex": "mean",
                        "rtStart": "min",
                        "rtEnd": "max",
                        "FAIMS": "mean",
                    }
                ).values.reshape(1, -1)
                for _ in sequence_vect
            ]
            frame = pd.DataFrame(
                np.concatenate(feat_vect),
                columns=["mass", "rtApex", "rtStart", "rtEnd", "FAIMS"],
                index=sequence_vect,
            )
        else:
            feat_vect = [
                group.agg(
                    {
                        "massCalib": "mean",
                        "rtApex": "mean",
                        "rtStart": "min",
                        "rtEnd": "max",
                    }
                ).values.reshape(1, -1)
                for _ in sequence_vect
            ]
            frame = pd.DataFrame(
                np.concatenate(feat_vect),
                columns=["mass", "rtApex", "rtStart", "rtEnd"],
                index=sequence_vect,
            )
        return frame


def expand_charges(row, min_charge, max_charge, mode):
    """Expand a single feature group entry across a range of charge states with theoretical m/z values.

    Applied to a row from the aggregated feature group table. For each charge
    state in ``[min_charge, max_charge]`` the theoretical m/z is computed as
    ``mass / charge + PROTON * mode``. The resulting DataFrame has one row per
    charge state and retains RT, mass, proforma, and feature_group_id from
    *row*.

    Taken from Gorshkov et al., 2024.

    Args:
        row: A single row of the aggregated feature group table, containing
            ``feature_group_id``, ``mass``, ``rtStart``, ``rtEnd``, ``rtApex``,
            ``proforma``, and optionally ``FAIMS``.
        min_charge: Minimum charge state to include.
        max_charge: Maximum charge state to include.
        mode: Ion mode factor (``+1`` for positive, ``-1`` for negative).

    Returns:
        DataFrame with one row per charge state, indexed by
        ``"<feature_group_id>_<z>"``.
    """
    charge = np.arange(min_charge, max_charge + 1).reshape(-1, 1)  # creates a 2D array
    mz = row["mass"] / charge + PROTON * mode  # 2D array
    index = [f"{row['feature_group_id']}_{z[0]}" for z in charge]
    result = pd.DataFrame(mz, columns=["mz"], index=index)
    result["z"] = charge
    result["mass"] = row["mass"]  # mean of feature group
    result["rt_start"] = row["rtStart"]  # min RT of feature group
    result["rt_end"] = row["rtEnd"]  # max RT of feature group
    result["rt"] = row["rtApex"]  # mean rtApex of feature group
    result["proforma"] = row["proforma"]
    result["feature_group_id"] = row["feature_group_id"]
    if "FAIMS" in row.keys():
        result["scan_filter"] = f"ms cv={row['FAIMS']}"

    return result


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


def second_trfp_xics_mode(
    features,
    rawfile_path,
    xic_input_json,
    xic_output_json,
    min_charge: int,
    max_charge: int,
):
    """Run ThermoRawFileParser in XIC mode to extract chromatograms for all feature groups.

    Builds a JSON query table covering the full charge state range for every
    feature group, submits it to TRFP, reads the resulting chromatograms, and
    computes trapezoidal AUC values. Returns an mz_table DataFrame that can be
    concatenated with the biosaur2 feature table.

    TRFP is invoked via the HPC SLURM module ``thermorawfileparser/2.0.0-dev``.

    Note: this XIC mode contains no quality criteria — all returned signals are
    included regardless of feature quality.

    Args:
        features: biosaur2 feature DataFrame (with ``feature_group_id`` and
            ``match`` columns already populated).
        rawfile_path: Path to the original ``.raw`` file.
        xic_input_json: Path where the TRFP JSON query file will be written.
        xic_output_json: Path where TRFP writes its chromatogram output.
        min_charge: Lower bound of the charge state range for XIC queries.
        max_charge: Upper bound of the charge state range for XIC queries.

    Returns:
        DataFrame of XIC-derived features with AUC intensities, formatted to
        match the biosaur2 feature table schema for downstream concatenation.

    Raises:
        RuntimeError: If the TRFP invocation fails.
        Exception: If the returned chromatograms are misaligned with the query table.
    """
    # per PFM group (feature_group_id) extract mass & RT value ranges
    # there can still be several entries for the same peptide seq., but then with diff. e.g. RT values each time
    # --> different starting points for subsequent TRFP XIC
    agg_feature_groups = (
        features[features.feature_group_id != -1]
        .groupby("feature_group_id")
        .apply(extract_feature_properties, include_groups=False)
    )
    agg_feature_groups.index.names = ["feature_group_id", "proforma"]
    agg_feature_groups.reset_index(inplace=True)

    # making mz-table with all theoretical m/z values, args: row, min_charge, max_charge, mode
    mz_table_raw = pd.concat(
        agg_feature_groups.apply(expand_charges, axis=1, args=(min_charge, max_charge, 1)).tolist()
    )  # agg_feature_groups table, but exploded across range of CSs --> calc. all putative m/z
    # reduce mz_table to the actually measured m/z range
    mz_table = mz_table_raw[
        (mz_table_raw.mz >= np.floor(features["mz"].min())) & (mz_table_raw.mz <= np.ceil(features["mz"].max()))
    ].copy()  # w/o copy, get SettingWithCopyWarning

    mz_table["tolerance"] = 5
    mz_table["tolerance_unit"] = "ppm"
    mz_table["comment"] = (
        mz_table.index
    )  # this is the feature_group_id, based on which the calc. was started & the charge
    logger.log(
        VERBOSE,
        f"""mz_table (agg. PFM groups w/ all hypothetical CS + m/zs) | all calc. m/z: {mz_table_raw.shape},
        reduced to measured m/z range: {mz_table.shape} | total # PFM groups: {agg_feature_groups.shape[0]}""",
    )

    # TRFP searches based on mz (w/ a tolerance of 5ppm) & rt_start & rt_end
    with open(xic_input_json, "w") as xic_input:
        # some columns need to be dropped for creation of TRFP query json input file
        json.dump(
            mz_table.drop(["z", "mass", "proforma", "rt", "feature_group_id"], axis=1)
            .apply(lambda row: {k: v for k, v in zip(row.index, row)}, axis=1)
            .tolist(),
            xic_input,
        )

    # run TRFP in xic mode: returns chromatogram data based on JSON filter input, specifying neither output dir or file,
    # writes to the input directory.
    try:
        logger.log(VERBOSE, f"Using TRFP to extract data for {mz_table.shape[0]} candidate XICs")
        _ = subprocess.run(
            [
                "bash",
                "-c",
                f"""set -e
                module load thermorawfileparser/2.0.0-dev
                ThermoRawFileParser xic -i={rawfile_path} -j={xic_input_json}
                module unload thermorawfileparser/2.0.0-dev""",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except CalledProcessError as e:
        std_err = e.stderr.decode("utf-8") if e.stderr else ""
        raise RuntimeError(f"TRFP XIC extraction via HPC slurm module failed for {rawfile_path}:\n{std_err}") from e

    # reading TRFP xic output
    """ TRFP xic data has following structure:
    chromatograms.keys() > dict_keys(['OutputMeta', 'Content'])
    chromatograms['OutputMeta'] > {'base64': False, 'timeunit': 'minutes'}
    chromatograms['Content'] > list of dicts like the following:

        {'Meta':
            {'MzStart': 377.5270677699096, 'MzEnd': 377.53084305946373, 'RtStart': 14.6846118442667,
            'RtEnd': 15.0878532621333, 'Comment': '725_3'},
            'RetentionTimes': [14.684611844266668, 14.718002039466667, 14.751485913066666, 14.784717992,
            14.819194054399999, 14.852729885333334, 14.885959831466666, 14.9191609616, 14.952982055733335,
            14.986495130666666, 15.021114705333334, 15.055632289866667, 15.087853262133333],
            'Intensities': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 41378.09765625]
        }
    """
    with open(xic_output_json, "r") as xic_output:
        chromatograms = json.load(xic_output)

    # integrity check
    if not np.all(mz_table["comment"] == [cr["Meta"]["Comment"] for cr in chromatograms["Content"]]):
        logger.critical("Misalignment between XICs and mz_table!")
        raise Exception("Misalignment; processing failed")
    # calculating areas - the following 2 operations ASSUME the ORDER is PRESERVED
    mz_table["area"] = [
        AUC(np.array(cr["RetentionTimes"]), np.array(cr["Intensities"])) for cr in chromatograms["Content"]
    ]
    mz_table["intensity_lists"] = [cr["Intensities"] for cr in chromatograms["Content"]]
    mz_table["rt_lists"] = [cr["RetentionTimes"] for cr in chromatograms["Content"]]
    # reduce to those entries that contain a signal
    mz_table = mz_table[~(mz_table.area.isna() | (mz_table.area == 0))].copy()
    # prepare some columns in preparation for later merging w/ TRFP results
    mz_table["source"] = "TRFP"
    mz_table["feature_group_id"] = mz_table["comment"].str.split("_", expand=True).iloc[:, 0]  # .astype(int)
    mz_table.insert(0, "feature_id", range(1, 1 + len(mz_table)))
    mz_table["feature_id"] = mz_table["feature_id"].astype(str)
    mz_table["label"] = mz_table[["feature_group_id", "feature_id"]].agg("|".join, axis=1)
    mz_table["mz_rounded"] = mz_table["mz"].round(3)
    mz_table = mz_table.rename(
        columns={
            "z": "charge",
            "proforma": "modified_sequence",
            # ---- below: agg. from biosaur, no direct equivalent
            "rt_start": "min_rt_start",
            "rt_end": "max_rt_end",
            "mass": "mean_calib_mass",
            "rt": "mean_rt_apex",
        }
    )
    mz_table["charge"] = mz_table["charge"].astype(str)
    mz_table["mz_rounded"] = mz_table["mz_rounded"].astype(str)
    mz_table["level1_TRFP"] = ""
    tmp_sideways_merge = (
        mz_table.reset_index()
        .merge(
            features,
            on=["modified_sequence", "feature_group_id", "charge"],
            how="inner",
        )
        .set_index("index")
    )
    mz_table.loc[tmp_sideways_merge.index, "level1_TRFP"] = "x"
    del tmp_sideways_merge
    mz_table["level2_TRFP"] = ""
    mz_table.loc[(mz_table.level1_TRFP != "x"), "level2_TRFP"] = "x"
    mz_table["datasource_featureID_z_mz"] = mz_table[["source", "label", "charge", "mz_rounded"]].agg("_".join, axis=1)

    logger.log(VERBOSE, f"Retrieved MS1 TRFP XICs: {mz_table.shape}")
    return mz_table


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

    # TODO fix below in case TRFP XIC is used - doesn't work atm due to column names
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
    # extract fixed modifications from summary.txt --> assumption: all raw files of a search share the same fixed mods
    # TODO later: might want to differentiate raw files, look at commit 7bc647c90ce088ef38a5cecbd5f95a5585e9c222
    # (but needs some more work)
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


def extract_csd_of_1raw_file(
    task: RawFileTask,
    run_trfp_xic: bool,
    min_charge: int,
    max_charge: int,
) -> Path | None:
    """Phase 2 of the CSD extraction of an msms.txt: CSDs per feature group of a single raw file.

    1. Loads the corresponding biosaur2 ``.features.tsv`` file.
    2. Matches PSMs to features (:func:`~.feature_matching.matchPSM`) and groups co-eluting charge states
       (:func:`~.feature_matching.groupPFMs`).
    3. Propagates peptide sequences to ungrouped charge state features within each group.
    4. Computes trapezoidal AUC intensities for each feature.
    5. Optionally runs a second TRFP XIC pass to supplement biosaur2 features (:func:`second_trfp_xics_mode`).
    6. Writes a wide-format CSD parquet (one row per feature group, columns = charge states) & for debugging (-vv)
       an identified-features parquet.

    Modified from Gorshkov et al., 2024.

    Args:
        task: Raw file task from :func:`prepare_raw_file_tasks`. If its ``psms`` are ``None``, the existing
            ``_csd_fg.parquet`` is reused.
        run_trfp_xic: If ``True``, run a second TRFP XIC pass after biosaur2 matching to extract additional
            charge-state chromatograms.
        min_charge: Minimum charge state to include in the CSD (only used for TRFP XIC).
        max_charge: Maximum charge state to include in the CSD (only used for TRFP XIC).

    Returns:
        Path to the ``_csd_fg.parquet``; ``None`` if no features are left after grouping.
    """
    rf_name, rawfile_path, base_path, psms = task.rf_name, task.rawfile_path, task.base_path, task.psms
    features_path, csd_output = task.features_path, task.csd_output
    if psms is None:
        logger.info(f"{csd_output} file already exists, reusing it for the combined output")
        return csd_output

    logger.info(f"{rf_name}: processing {psms.shape[0]} PSMs")

    id_features_output = base_path / f"{rf_name}_identified_features_biosaur.parquet"
    if run_trfp_xic:
        xic_input_json = base_path / f"{rf_name}_mz.json"
        xic_output_json = base_path / f"{rf_name}.json"
        id_features_output = base_path / f"{rf_name}_identified_features_biosaur_n_trfp.parquet"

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
    # prepare some columns in preparation for later merging w/ TRFP results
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

    if run_trfp_xic:
        # TRFP can be run a second time - this time in XIC mode - on a query of rt start & end & masses,
        # build from features table
        mz_table = second_trfp_xics_mode(
            features, rawfile_path, xic_input_json, xic_output_json, min_charge, max_charge
        )

        # concat biosaur & TRFP tables below each other
        feat_biosaur_trfp = pd.concat([features, mz_table], axis=0)
        feature_out_df = feat_biosaur_trfp
    else:
        # only biosaur, no TRFP XIC
        feature_out_df = features

    # reduce to those entries w/ identification
    feature_out_df_filt = feature_out_df[feature_out_df.modified_sequence.str.len() > 0].copy()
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
