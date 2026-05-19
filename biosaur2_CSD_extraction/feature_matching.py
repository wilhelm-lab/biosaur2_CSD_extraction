"""Matching MS2-identified PSMs to MS1 biosaur2 features and grouping co-eluting charge states into feature groups.

The central concept follows Gorshkov et al., 2024: PSMs from MaxQuant are
matched to isotopic features detected by biosaur2 based on RT overlap, charge
state, and mass tolerance. Matched features sharing similar mass and
overlapping elution windows are then consolidated into *feature groups*, each
representing a single peptide species detected across multiple charge states.

Core logic adjusted from Gorshkov et al., 2024.
"""

import logging

import numpy as np
import pandas as pd

from .constants import index_max, logger, mzTol


def matching_idx(
    df: pd.DataFrame,
    single_entry: pd.Series,
    se_rt_start: str,
    se_rt_end: str,
    se_mass: str,
    faims_mode: bool = False,
    se_cv: str = None,
    use_charge: bool = False,
    se_charge: str = None,
) -> pd.Index:
    """Return a boolean index of rows in *df* that match *single_entry* on 3–5 criteria.

    The base criteria are RT overlap (feature spans the PSM retention time) and
    mass agreement within ``mzTol``. Optionally adds charge-state equality and,
    in FAIMS mode, compensation-voltage equality.

    Created for reusability across PSM matching and feature grouping.

    Args:
        df: Feature DataFrame to match against (must have columns ``rtStart``,
            ``rtEnd``, ``massCalib``; optionally ``charge`` and ``FAIMS``).
        single_entry: A single PSM or feature row to match.
        se_rt_start: Column name for the RT lower bound in *single_entry*.
        se_rt_end: Column name for the RT upper bound in *single_entry*.
        se_mass: Column name for the mass in *single_entry*.
        faims_mode: If ``True``, add a compensation voltage equality criterion.
            Defaults to ``False``.
        se_cv: Column name for the CV value in *single_entry*. Required when
            *faims_mode* is ``True``.
        use_charge: If ``True``, add a charge state equality criterion.
            Defaults to ``False``.
        se_charge: Column name for the charge in *single_entry*. Required when
            *use_charge* is ``True``.

    Returns:
        Boolean :class:`~pandas.Index` selecting rows of *df* that satisfy all
        active criteria.

    Author:
        Ayla Schröder
    """
    reference = 3
    # TODO consider using a certain RT tolerance
    base_combo = (
        (df["rtStart"] < single_entry[se_rt_start]).astype(int)
        + (df["rtEnd"] > single_entry[se_rt_end]).astype(int)
        + (
            np.abs((df["massCalib"] - single_entry[se_mass]) / single_entry[se_mass])
            < mzTol
        ).astype(int)
    )
    if use_charge:
        reference += 1
        base_combo = base_combo + (df["charge"] == single_entry[se_charge]).astype(int)
    if faims_mode:
        reference += 1
        base_combo = base_combo + (df["FAIMS"] == single_entry[se_cv]).astype(int)

    return base_combo == reference


def matchPSM(psm, features, faims_mode=False):
    """Annotate biosaur2 features that match a single MS2-based PSM.

    Compares *psm* against every row in *features* using :func:`matching_idx`
    (RT overlap, charge, mass within ``mzTol``, optionally CV in FAIMS mode).
    For each matched feature the peptide proforma sequence and Andromeda score
    are appended to the ``match`` and ``andromeda_score`` columns in-place via
    semicolon concatenation, allowing multiple PSMs to match a single feature.

    Adjusted from Gorshkov et al., 2024.

    Args:
        psm: A single row of the PSM DataFrame (as a :class:`~pandas.Series`),
            containing at least ``proforma``, ``score``, ``rt``, ``mass``, and
            ``charge`` columns.
        features: The biosaur2 feature DataFrame, modified in-place.
        faims_mode: If ``True``, also require CV equality. Defaults to ``False``.
    """
    match_index = matching_idx(
        df=features,
        single_entry=psm,
        se_rt_start="rt",
        se_rt_end="rt",
        se_mass="mass",
        faims_mode=faims_mode,
        se_cv="CV",
        use_charge=True,
        se_charge="charge",
    )
    if sum(match_index) > 1:
        logging.warning("Warning: multiple PSM match\n")
        # TODO add proper handling!
        # FIXME

    elif sum(match_index) == 1:
        features.loc[
            match_index, "match"
        ] += f';{psm["proforma"]}'  # during the 'apply' cycles of matchPSM(), several PSMs could match a particular feature
        # FIXME

        # also save andromeda score! - TODO do this in a more elegant way
        features.loc[match_index, "andromeda_score"] += f';{psm["score"]}'


def groupPFMs(features, faims_mode=False):
    """Group co-eluting biosaur2 features across charge states into feature groups.

    Starting from features that have at least one PSM match (``match_count > 0``),
    this function finds all biosaur2 features that share similar mass (within
    ``mzTol``) and overlapping retention-time windows and assigns them a common
    ``feature_group_id``. Peak-shape proximity is approximated by requiring
    scan apex indices to differ by at most ``index_max`` (= 2 scans), avoiding
    grouping of unrelated peaks that happen to overlap in RT.

    After initial grouping, duplicate charge states within a group are resolved:
    consecutive duplicate features (determined by scan list continuity) are
    merged by keeping the apex-intensity winner; disjoint duplicates are marked
    suspicious and removed.

    **Limitation**: only charge states eluting at similar RTs are grouped. A
    peptide eluting at two distinct RT windows is treated as two separate
    feature groups, unless both windows have an MS2 identification.

    Adjusted from Gorshkov et al., 2024.

    Args:
        features: The biosaur2 feature DataFrame, modified in-place. Gains a
            ``feature_group_id`` column (``-1`` for ungrouped features).
        faims_mode: If ``True``, requires matching FAIMS CV values when
            selecting grouping candidates. Defaults to ``False``.
    """
    features["feature_group_id"] = -1
    feature_group_id = 1

    # only start from features where a match to an MS2-based peptide seq. could be established,
    # but integrates also unmatched features (no peptide seq. assigned) into feature groups
    for index in features.index[features["match_count"] > 0]:
        current_feature = features.loc[index]
        if features.at[index, "feature_group_id"] == -1:  # == not assigned so far
            mass = features.at[index, "massCalib"]
            start = features.at[index, "rtStart"]
            end = features.at[index, "rtEnd"]
            cv = features.at[index, "FAIMS"]

            # select other features based on similar mass and overlapping elution to current feature
            # TODO look for other criteria in addition, e.g. feature shape (spectral angle) to match feature groups
            if faims_mode:
                join_candidates = features[
                    (np.abs(features["massCalib"] - mass) / mass < mzTol).astype(int)
                    + (features["rtStart"] <= end).astype(int)
                    + (features["rtEnd"] >= start).astype(int)
                    + (features["FAIMS"] == cv).astype(int)
                    == 4
                ]
            else:
                join_candidates = features[
                    (np.abs(features["massCalib"] - mass) / mass < mzTol).astype(int)
                    + (features["rtStart"] <= end).astype(int)
                    + (features["rtEnd"] >= start).astype(int)
                    == 3
                ]

            # require scanApex indices (scan number of the peak apex) of the other features to be not more than index_max (global var, value 2) away
            # == very cheap proxy for peak shape
            group_ind = join_candidates.index[
                np.abs(
                    join_candidates["scanApex"] - join_candidates.at[index, "scanApex"]
                )
                <= index_max
            ]

            # create new group / assign feature to the single existing group / assign feature to the more fitting feature group
            occupied = (
                features.loc[group_ind, "feature_group_id"] != -1
            )  # features are already assigned to other feat. groups
            if np.any(occupied):
                occupied_feature_group_id = np.unique(
                    features.loc[group_ind[occupied], "feature_group_id"]
                )
                if len(occupied_feature_group_id) > 1:
                    # due to the curr. feature, 2 previously separate feature groups are combined
                    logging.warning(
                        f"WARNING several putative feature groups observed for feature {index}; candidate IDS: {group_ind}; feature_group_ids: {occupied_feature_group_id}"
                    )
                    logging.info("Finding group with the smallest mass difference:")
                    # assign feature to the more fitting feature group
                    best_delta = features.at[index, "massCalib"] * mzTol
                    best_feature_group_id = -1
                    for i in occupied_feature_group_id:
                        delta = np.abs(
                            features.at[index, "massCalib"]
                            - np.mean(
                                features.loc[
                                    features["feature_group_id"] == i, "massCalib"
                                ]
                            )
                        )
                        if delta < best_delta:
                            best_feature_group_id = i
                            best_delta = delta

                    logging.info(
                        f"Best feature_group_id: {best_feature_group_id}; w/ best mast delta of: {best_delta} | feature {index} now assigned there"
                    )
                    features.loc[
                        group_ind[~occupied], "feature_group_id"
                    ] = best_feature_group_id

                else:
                    # assign the current feature to the 1 existing group
                    features.loc[
                        group_ind, "feature_group_id"
                    ] = occupied_feature_group_id[0]

            else:
                # create a new group w/ new feature_group_id
                features.loc[group_ind, "feature_group_id"] = feature_group_id
                feature_group_id += 1

    # features that don't fit into any group (mass or RT are off), are dropped <-- TODO reconsider in future, how to use more features!

    logging.info("Solving multiple assignements if needed")
    features_mapped = features.drop(
        features.index[features["feature_group_id"] == -1], axis=0
    )
    # try solving multiple assignment cases (in quite a simple way)
    # also getting some stats
    counts = {"Cases": 0, "Joinable": 0, "Disjoint": 0, "Multicase": 0}

    for gid, group in features_mapped.groupby(["feature_group_id", "charge"]):
        if group.shape[0] > 1:
            # one of the charge states of the feature group occurs several times
            counts["Cases"] += 1
            z = gid[1]
            candidates = features_mapped[
                features_mapped["feature_group_id"] == gid[0]
            ].copy()
            # more than one double assignment per feature group
            if not np.all(
                candidates[candidates["charge"] != z]
                .groupby("charge")
                .count()["massCalib"]
                == 1
            ):
                counts["Multicase"] += 1
                logging.warning(
                    f"WARNING several charge states occur multiple times per feature group:"
                )
                logger.info(candidates)

            scans = (
                group["mono_hills_scan_lists"]
                .str.slice(1, -1)
                .apply(np.fromstring, sep=",")
            )
            sorted_index = (scans.apply(np.min).sort_values()).index
            # feature can be merged - all scan numbers are consecutive with max 1 gap
            if np.all(
                scans[sorted_index[1:]].apply(np.min).values
                - scans[sorted_index[0:-1]].apply(np.max).values
                <= 2
            ):
                counts["Joinable"] += 1
                remove = group.index.drop(
                    group.index[np.argmax(group["intensityApex"])]
                )
                # mark as unneeded, cause joined
                features_mapped.loc[remove, "charge"] = 0
            else:
                counts["Disjoint"] += 1
                logging.warning(f"WARNING Disjoint features_mapped:\n{candidates}")
                # mark all as suspicious
                features_mapped.loc[group.index, "charge"] = 0

    # drop unneeded & suspicious features
    features.drop(features_mapped.index[features_mapped["charge"] == 0], inplace=True)
    logging.info(f"Solving done:\n{counts}")
