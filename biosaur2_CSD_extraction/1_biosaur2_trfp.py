"""complete CSD extraction pipeline, can also be used to extract MS1-features independent of CSD

based on Gorshkov et al., 2024, but with adjustments to suit our case.
Added convenience functions & different CSD aggregation

major steps of the pipeline:

1.  Finds all rawfiles recursively from the specified root directory
    and converts them to MS1 level mzML using ThermoRawFileParser.

    this utilizes the ThermoRawFileParser module on wilhelmlab slurm

2.  Finds all mzML files recursively from the specified root directory
    and extracts features using biosaur2.

    requires installation in conda environment: `pip install biosaur2`
    https://github.com/markmipt/biosaur2

3.  CSD preparation: core idea & methods from Gorshkov et al., 2024, but
    aggregation adjusted

---
Gorshkov code taken from the zip archive provided together with the
Gorshkov et al., 2024 publication:

Exploiting Charge State Distribution To Probe Intramolecular Interactions in
Gas-Phase Phosphopeptides and Enhance Proteomics Analyses
Vladimir Gorshkov* and Frank Kjeldsen
Anal. Chem. 2024, 96, 1167−1177

https://pubs.acs.org/doi/suppl/10.1021/acs.analchem.3c04270/suppl_file/ac3c04270_si_004.zip

Authors:
    Ayla Schröder,
    Noah Nußbaumer
"""

import argparse
import json
import logging
import math
import re
import subprocess
import sys
import os
from ast import literal_eval
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from subprocess import CalledProcessError
from typing import Tuple, List
from copy import deepcopy

import numpy as np
import pandas as pd
from psm_utils.io.maxquant import MSMS_REQUIRED_COLUMNS
from psm_utils.io import read_file
from psm_utils.psm import PSM
from psm_utils import PSMList
from pyteomics import mzml
from codebase.charge_state_utils import create_csd_vector_columns, peptide_length_unimod, number_of_basic_sites
import warnings
warnings.filterwarnings("ignore")

os.environ["DLOMIX_BACKEND"] = "pytorch"
from dlomix.data.processing.feature_tables import PTM_MOD_DELTA_MASS_LOOKUP

# constant
mzTol = 5e-6
index_max = 2
PROTON = 1.00727646677 # TODO replace in code with PARTICLE_MASS["PROTON"]??


# global variable
# logging.basicConfig(format='%(asctime)s %(message)s', datefmt='%H:%M:%S', level=logging.INFO)
# logging.info() statements end up in *.err logging file when using slurm on HPC
# or are printed to the console when script is run on it's own on console


class DataFrameFormatter(logging.Formatter):
    # https://stackoverflow.com/questions/77747229/log-a-dataframe-using-logging-and-pandas
    def __init__(self, fmt: str, n_rows: int = 4) -> None:
        self.n_rows = n_rows
        super().__init__(fmt)

    def format(self, record: logging.LogRecord) -> str:
        if isinstance(record.msg, pd.DataFrame):
            s = ""
            if hasattr(record, "n_rows"):
                self.n_rows = record.n_rows
            lines = record.msg.head(self.n_rows).to_string().splitlines()
            if hasattr(record, "header"):
                record.msg = record.header.strip()
                s += super().format(record) + "\n"
            for line in lines:
                record.msg = line
                s += super().format(record) + "\n"
            return s.strip()
        return super().format(record)


formatter = DataFrameFormatter("%(asctime)s %(levelname)-8s %(message)s", n_rows=15)

logger = logging.getLogger()
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setFormatter(formatter)
logger.addHandler(ch)


# New modification mapping with UNIMOD
modification_mapping = {
    "ac": ["UNIMOD:1"],
    "Acetyl": ["UNIMOD:1"],
    "Acetyl (Protein N-term)": ["UNIMOD:1"],
    "bi": ["UNIMOD:3"],
    "Biotin": ["UNIMOD:3"],
    "bu": ["UNIMOD:1289"],
    "Butyryl": ["UNIMOD:1289"],
    "ca": ["UNIMOD:4"],
    "cam": ["UNIMOD:4"],
    "ci": ["UNIMOD:7"],
    "Carbamidomethyl (C)": ["UNIMOD:4"],
    "Carbamidomethyl": ["UNIMOD:4"],
    "Carboxymethyl (C)": ["UNIMOD:6"],
    "de": ["UNIMOD:7"],
    "Deamidation (NQ)": ["UNIMOD:7"],
    "di": ["UNIMOD:425", # dioxidation
           "UNIMOD:36"], # dimethylation -> also add dimethylation of Proline?
    "Dimethyl": ["UNIMOD:36"],
    "Dioxidation": ["UNIMOD:425"],
    "fo": ["UNIMOD:122"],
    "Formyl": ["UNIMOD:122"],
    "ga": ["UNIMOD:43"], # OGalNAc
    "GalNAc": ["UNIMOD:43"],
    "gl": ["UNIMOD:27", "UNIMOD:28", "UNIMOD:359", # pyro-Glu
           "UNIMOD:43", # GlcNAc
           "UNIMOD:121", # ubiquitin/GlyGly
           "UNIMOD:1848"], # Glutarylation
    "GlcNAc": ["UNIMOD:43"],
    "Gln->pyro-Glu": ["UNIMOD:28"],
    "Glutaryl": ["UNIMOD:1848"],
    "Glu->pyro-Glu": ["UNIMOD:27"],
    "GlyGly": ["UNIMOD:121"],
    "hy": ["UNIMOD:35", # hydroxylation of proline
           "UNIMOD:1849"], # hydroxyisobutyryl
    "Hydroxyisobutyryl": ["UNIMOD:1849"],
    "Hydroxyproline manuell (M)": ["UNIMOD:35"],
    "ma": ["UNIMOD:747"],
    "Malonyl": ["UNIMOD:747"],
    "me": ["UNIMOD:34"], # can be at C-term
    "ni": ["UNIMOD:354"],
    "Nitrotyrosine (Y)": ["UNIMOD:354"],
    "ox": ["UNIMOD:35"], # can be at C-term when G
    "Oxidation (M)": ["UNIMOD:35"], # can be at C-term when G
    "ph": ["UNIMOD:21"],
    "Phospho (STY)": ["UNIMOD:21"],
    "Phospho": ["UNIMOD:21"],
    "pr": ["UNIMOD:58"],
    "Propion": ["UNIMOD:58"],
    "Pro->pyro-Glu": ["UNIMOD:359"],
    "su": ["UNIMOD:64"],
    "Succinyl": ["UNIMOD:64"],
    "tr": ["UNIMOD:37"],
    "Trimethyl": ["UNIMOD:37"],
}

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

# can theoretically switch to PTM_MOD_DELTA_MASS_LOOKUP but at least
# '[UNIMOD:27]-' and '[UNIMOD:28]-' are missing -> need to check what
# else missing and add
MOD_MASSES = {
    "[]": 0.0,
    "[UNIMOD:1]": 42.010565,  # Acetylation
    "[UNIMOD:3]": 226.077598, # Biotinylation
    "[UNIMOD:4]": 57.021464,  # Carbamidomethyl
    #"[UNIMOD:5]": 43.005814,  # Carbamyl
    "[UNIMOD:6]": 58.005479, # Carboxymethyl
    "[UNIMOD:7]": 0.984016,  # Deamidation
    "[UNIMOD:21]": 79.966331,  # Phosphorylation
    "[UNIMOD:27]": -18.010565,  # Pyro-glu from E
    "[UNIMOD:28]": -17.026549,  # Pyro-glu from Q
    "[UNIMOD:34]": 14.01565, # Methylation
    "[UNIMOD:35]": 15.994915,  # Hydroxylation
    "[UNIMOD:36]": 28.0313, # Dimethylation
    "[UNIMOD:37]": 42.04695, # Trimethylation
    "[UNIMOD:43]": 203.079373, # OGlcNAc and OGalNAc
    "[UNIMOD:58]": 56.026215, # Propionylation
    "[UNIMOD:64]": 100.016044, # Succinylation
    "[UNIMOD:121]": 114.042927, # Ubiqutination
    "[UNIMOD:122]": 27.994915, # Formylation
    "[UNIMOD:354]": 44.985078, # Oxidation to Nitro -> nitrotryosine
    "[UNIMOD:359]": 13.979265,  # Pyro-glu from P
    "[UNIMOD:425]": 31.989829,  # Dihydroxy
    "[UNIMOD:737]": 229.162932,  # TMT_6
    "[UNIMOD:747]": 86.000394, # Malonylation
    "[UNIMOD:1289]": 70.041865, # Butyryl
    "[UNIMOD:1342]": 329.226595,  # other TMT
    "[UNIMOD:1848]": 114.031694, # Glutarylation
    "[UNIMOD:1849]": 86.036779, # Hydroxyisobutyrylation
}

def find_filepaths(
    root_dir: Path, file_end: str, case_insensitive: bool = True
) -> list:
    """from a root directory & all its subdirectories return all filepaths for files with a certain ending.

    This file end specification can be more than the file extension!

    Args:
        root_dir (Path): Root directory to start recursive search from,
        file_end (str): file extension to look for, e.g. `.raw` or `.mzML`
        case_insensitive (bool, optional): if search should be case sensitive. Defaults to True.

    Returns:
        list: List with all filepaths of type Path ending in `file_end`

    Authors:
        Ayla Schröder
        Noah Nußbaumer
    """

    files = []

    if not root_dir.exists():
        logging.warning(f"{root_dir} is not a valid directory.")
        return files

    # per default walks top-down
    # dirpath is a Path to the directory currently being walked,
    # dirnames is a list of strings for the names of subdirectories in dirpath (excluding '.' and '..'), and
    # filenames is a list of strings for the names of the non-directory files in dirpath
    for dirpath, _, filenames in root_dir.walk(on_error=print):
        for filename in filenames:
            if 'combined_dda' in str(dirpath).lower():
                continue
            if case_insensitive and filename.lower().endswith(file_end.lower()):
                files.append(dirpath / filename)
            elif filename.endswith(file_end):
                files.append(dirpath / filename)

    return files


def raw_to_mzml(rawfile_path: Path):
    """first looks for TRFP module (HPC slurm), then tries

    Args:
        rawfile_path (_type_): _description_

    Authors:
        Ayla Schröder
        Noah Nußbaumer
    """

    # -i defines raw file
    # -L defines MS1-level
    cmd = [
        "bash",
        "-c",
        f"""
        module load thermorawfileparser/1.4.3 &&
        mono ThermoRawFileParser.exe -i={rawfile_path} -L=1 &&
        module unload thermorawfileparser/1.4.3
        """,
    ]
    # home folder & version specified
    backup_cmd = [
        "bash",
        "-c",
        f"mono ~/ThermoRawFileParser1.4.5/ThermoRawFileParser.exe -i={rawfile_path} -L=1",
    ]

    # TODO check if this makes sense or better use check=True argument
    try:
        process = subprocess.run(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except CalledProcessError as e:
        logging.warning(
            f"TRFP execution via HPC slurm module failed.\n{e}\n --> Calling ThermoRawFileParser.exe directly (expecting it in home folder)"
        )
        try:
            process = subprocess.run(
                backup_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except CalledProcessError as e:  # TODO find proper Exception
            logging.warning(
                f"TRFP execution via ~/ThermoRawFileParser1.4.5/ThermoRawFileParser.exe failed.\n{e}"
            )
            sys.exit(1)  # exiting with a non zero value for returning from an error

    std_out = process.stdout.decode("utf-8")
    logging.info(std_out)

    if process.returncode != 0:
        std_err = process.stderr.decode("utf-8")
        logging.warning(std_err)


def get_max_retention_time(mzml_path: str) -> int:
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
    max_rt = get_max_retention_time(mzML_path)
    # according to linear regression of points in readme
    # yields good values empirically
    return math.ceil(0.075 * max_rt + 0.5)


def extract_biosaur2_features(mzML_path: Path):
    # from biosaur2 github repo:
    # The **centroided** mzML file is required for of the script.
    # -minlh: Minimum number of MS1 scans for peaks extracted from the mzML file. Optimal usually is in 1-3 range for 5-15 min LC gradients and 5-10 for 60-180 min gradients. Default = 2
    # -cmin: Minimum allowed charge for isotopic clusters. Default = 1
    # -cmax: Maximal allowed charge for isotopic clusters. Default = 6
    # -minmz : Minimal m/z value for peaks extracted from the mzML file. Default = 350
    # -maxmz : Maximal m/z value for peaks extracted from the mzML file. Default = 1500
    minlh = get_minlh(str(mzML_path))  # Pyteomics can't handle Path!!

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
    process = subprocess.run(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    std_out = process.stdout.decode("utf-8")
    logging.info(std_out)

    if process.returncode != 0:
        std_err = process.stderr.decode("utf-8")
        logging.warning(std_err)


def compute_monoisotopic_mass(modified_sequence: str):
    """
    ## Input:
    Amino acid sequence with modifications in UNIMOD format.
    Only modifications found in the Seitz dataset are supported.
    ## Output:
    Monoisotopic mass of the modified sequence.
    """
    total_mass = 0.0
    pattern = re.compile(r"(\[UNIMOD:\d+\]|\[\]-|-\[]|[A-Z])")
    parts = pattern.findall(modified_sequence)

    for part in parts:
        if part in AA_MASSES:
            total_mass += AA_MASSES[part]
        elif part in MOD_MASSES:
            total_mass += MOD_MASSES[part]

    # separately add mass of N- and C-terminus and not modified
    if modified_sequence.endswith("_"):
        total_mass += MASSES["C_TERMINUS"]
    if modified_sequence.startswith("_"):
        total_mass += MASSES["N_TERMINUS"]
    # add mass of N- or C-terminus again if modification there
    # TODO change if C-terminal modifications will be present at some point
    if re.search(r"-\[UNIMOD:\d{1,4}\]$", modified_sequence) is not None:
        total_mass += MASSES["C_TERMINUS"]
    if re.search(r"^\[UNIMOD:\d{1,4}\]-", modified_sequence) is not None:
        total_mass += MASSES["N_TERMINUS"]

    return total_mass


def handle_old_mq_mods(seq: str) -> str:
    phospho_sites = ["S", "T", "Y", "D", "H", "C", "R", "K", "E"]
    for phospho_site in phospho_sites:
        seq = seq.replace(f"p{phospho_site}", f"{phospho_site}[UNIMOD:21]")

    return seq


def mq_to_dict(p: PSM) -> dict:
    # ADJUSTED from Gorshkov et al., 2024

    # p is a
    # this uses the available properties of the psm_utils peptidoform object & the PSM object
    return {
        # ------ from the peptidoform obj. (part of the PSM obj.):
        "proforma": re.sub(
            r"/\d+$", "", handle_old_mq_mods(p.peptidoform.proforma)
        ),  # added handling of old MQ mods here, TODO this needs testing
        "sequence": p.peptidoform.sequence,
        #'phospho_prob': p.metadata['Phospho (STY) Probabilities'],
        #'theor_mz': p.peptidoform.theoretical_mz,   # Noah out-commented, likely cause mods are not yet considered
        #'theor_mass': p.peptidoform.theoretical_mass,   # Noah out-commented, likely cause mods are not yet considered
        "evidence": int(p.metadata["Evidence ID"]) if "Evidence ID" in p.metadata.keys() and p.metadata["Evidence ID"] != "None"
        else int(p.metadata[""]) if "" in p.metadata.keys() else None, # Evidence ID is either named correctly or column with name ""
        "charge": p.peptidoform.precursor_charge,  # this is the precursor charge
        # ------ from PSM obj.:
        "spectrum_id": p.spectrum_id,
        "run": p.run,
        "score": p.score,
        #'qvalue': p.qvalue,
        "pep": p.pep,
        "precursor_mz": p.precursor_mz,  # observed
        #'protein_list': p.protein_list,
        #'rank': p.rank,
        "source": p.source,
        "rt": p.retention_time,
        "decoy": p.is_decoy,
        "modifications": p.metadata["Modifications"],
    }


def pick_unimod_for_ambiguous(start_pos: int, mods: dict, mod: str) -> list:
    """
    This method returns the UNIMOD ID of the modification that is present at the amino acid.
    For annotations in the MaxQuant output that are ambiguous (e.g. ('gl')), the information 
    given in the 'Modifications' column of the msms.txt file is used to identify the modification.

    :param start_pos: The index of the '[' in the modified sequence.
    :param mods: A dictionary that takes the start position of a modification as key and the value is the 
        corresponding Match object of the modification annotation in the sequence.
    :param mod: The MaxQuant modification annotation in the 'Modifications' column of the msms.txt file.
    :raise ValueError: If not the known modifications are annotated in the 'Modifications' column for ambiguous annotations in the sequence.

    :return: A list with the possible UNIMOD ID that could be present at the amino acid at a certain start_pos.
    
    Author: Annette Seitz
    """
    mq_mod = mods[start_pos].group()[1:-1] # get MaxQuant annotation of modification
    match mq_mod:
        case 'di':
            if 'Dimethyl' in mod and 'Dioxidation' not in mod:
                return modification_mapping['Dimethyl']
            elif 'Dioxidation' in mod and 'Dimethyl' not in mod:
                return modification_mapping['Dioxidation']
            else:
                raise ValueError(f'Modification with MaxQuant abbreviation {mods[start_pos]} cannot be parsed from {mod}.')
        case 'gl':
            if 'GlcNAc' in mod and 'Gln->pyro-Glu' not in mod and 'Glu->pyro-Glu' not in mod and 'Pro->pyro-Glu' not in mod and 'GlyGly' not in mod and 'Glutaryl' not in mod:
                return modification_mapping['GlcNAc']
            elif 'Gln->pyro-Glu' in mod and 'GlcNAc' not in mod and 'Glu->pyro-Glu' not in mod and 'Pro->pyro-Glu' not in mod and 'GlyGly' not in mod and 'Glutaryl' not in mod:
                return modification_mapping['Gln->pyro-Glu'] # only at N-term
            elif 'Glu->pyro-Glu' in mod and 'Gln->pyro-Glu' not in mod and 'GlcNAc' not in mod and 'Pro->pyro-Glu' not in mod and 'GlyGly' not in mod and 'Glutaryl' not in mod:
                return modification_mapping['Glu->pyro-Glu'] # only at N-term
            elif 'Pro->pyro-Glu' in mod and 'Gln->pyro-Glu' not in mod and 'Glu->pyro-Glu' not in mod and 'GlcNAc' not in mod and 'GlyGly' not in mod and 'Glutaryl' not in mod:
                return modification_mapping['Pro->pyro-Glu']
            elif 'GlyGly' in mod and 'Gln->pyro-Glu' not in mod and 'Glu->pyro-Glu' not in mod and 'Pro->pyro-Glu' not in mod and 'GlcNAc' not in mod and 'Glutaryl' not in mod:
                return modification_mapping['GlyGly']
            elif 'Glutaryl' in mod and 'GlyGly' not in mod and 'Gln->pyro-Glu' not in mod and 'Glu->pyro-Glu' not in mod and 'Pro->pyro-Glu' not in mod and 'GlcNAc' not in mod:
                return modification_mapping['Glutaryl']
            else:
                raise ValueError(f'Modification with MaxQuant abbreviation {mods[start_pos]} cannot be parsed from {mod}.')
        case 'hy':
            if "Hydroxyisobutyryl" in mod and "Hydroxyproline manuell (M)" not in mod:
                return modification_mapping['Hydroxyisobutyryl']
            elif "Hydroxyproline manuell (M)" in mod and "Hydroxyisobutyryl" not in mod:
                return modification_mapping['Hydroxyproline manuell (M)']
            else:
                raise ValueError(f'Modification with MaxQuant abbreviation {mods[start_pos]} cannot be parsed from {mod}.')
        case _:
            return modification_mapping[mq_mod]


def parse_modifications(psm_frame: pd.DataFrame) -> dict:
    """
    The MaxQuant annotated modifications in the precursor sequences are parsed to UNIMOD annotation.
    The final sequences start and end with '[]-', '-[]', or a modification contained in the brackets.

    :param psm_frame: A DataFrame that was generated from a PSMList using the mq_to_dict method.
    
    :return: A dict using the sequence before parsing as key and a dict as value. The inner dict uses the m/z of the 
            precursor as key in case multiple charge states were measured and a list of the parsed possible sequence as value.
    
    Author: Annette Seitz
    """
    parsed_seqs = {}
    for index, orig_seq in enumerate(psm_frame['proforma']):
        seq = deepcopy(orig_seq)
        if re.search(r'\[[^\d\]]*\]', seq) is not None:
            # add empty brackets at start and end of sequences for correct mass calculation
            if not seq.endswith('[]-') and re.search(r'\[[^\d\]]*\]-', seq) is None:
                seq = f'[]-{seq}'
            if not seq.endswith('-[]') and re.search(r'-\[[^\d\]]*\]', seq) is None:
                seq = f'{seq}-[]'
            # which modifications annotated in sequence and in 'Modifications' column
            mods_annotated = psm_frame.loc[index, 'modifications']
            mods_seq = {}
            for mod in re.finditer(r'\[[^\d\]]+\]', seq):
                mods_seq[mod.span()[0]] = mod
            poss_unimods = {}
            for start_pos in mods_seq.keys():
                # N-terminal modification or modification of first amino acid
                if start_pos == 0:
                    # check if annotation for N-term or if first amino acid is modified
                    mods_annotated_split = mods_annotated.split(',')
                    nterm_mod = [mod for mod in mods_annotated_split if 'Nterm' in mod or 'N-term' in mod or 'Glu->pyro-Glu' in mod or 'Gln->pyro-Glu' in mod]
                    mods_annotated = ','.join([mod for mod in mods_annotated_split if mod == nterm_mod[0]]) # directly remove N-term annotation
                    # N-terminal modification present
                    if len(nterm_mod) > 0:
                        poss_unimods[start_pos] = pick_unimod_for_ambiguous(start_pos, mods_seq, nterm_mod[0])
                    # first amino acid modified (not N-term)
                    else:
                        logging.info('No N-term annotated, so modification present at first amino acid.')
                        # change sequence, generate new index for mod + for all other mods (shift by 2 because not present in sequence anymore)
                        psm_frame.loc[index, 'proforma'] = f'[]-{seq[seq.index('-') + 1]}[{mod}]{seq[seq.index('-') + 2:]}'
                        new_mod_index = psm_frame.loc[index, 'proforma'].index('-') + 3 # new start position of modification annotation in sequence
                        for mod_index in poss_unimods.keys():
                            poss_unimods[mod_index + 2] = poss_unimods.pop(mod_index) # all other modifications are shifted to right by 2
                        poss_unimods[new_mod_index] = poss_unimods.pop(start_pos + 2)
                        # parse modification to UNIMOD format
                        poss_unimods[new_mod_index] = pick_unimod_for_ambiguous(new_mod_index, mods_seq, mods_annotated)
                # modifiation in sequence
                else:
                    # no ambiguous modification
                    if len(modification_mapping[mods_seq[start_pos].group()[1:-1]]) == 1:
                        poss_unimods[start_pos] = modification_mapping[mods_seq[start_pos].group()[1:-1]]
                    # need to pick UNIMOD ID using 'Modifications' column
                    else:
                        poss_unimods[start_pos] = pick_unimod_for_ambiguous(start_pos, mods_seq, mods_annotated)
            # generate all sequences that are possible (various UNIMOD IDs for one MQ abbreviation!)
            poss_seqs = [seq]
            for start_pos in mods_seq.keys():
                new_seqs = []
                # generate a new sequence for each UNIMOD modification possible at one position
                for old_seq in poss_seqs:
                    for unimod in poss_unimods[start_pos]:
                        new_seqs.append(old_seq.replace(mods_seq[start_pos].group()[1:-1], unimod, 1))
                poss_seqs = new_seqs
            matches = []
            measured_mass = psm_frame.loc[index, 'precursor_mz'] * psm_frame.loc[index, 'charge'] - psm_frame.loc[index, 'charge'] * ATOM_MASSES['H']
            # check which monoisotopic masses of possible parsed sequences match with the mass of the sequence
            for poss_seq in poss_seqs:
                theoretical_mass = compute_monoisotopic_mass(poss_seq)
                # check if mass of parsed sequence equal to measured mass of precursor
                if theoretical_mass - 0.5 <= measured_mass and theoretical_mass + 0.5 >= measured_mass:
                    matches.append(poss_seq)
            # exactly one solution for sequence?
            if len(matches) == 0:
                logging.info(f'{psm_frame.loc[index, 'run']}: {seq} ({measured_mass}) had no matches despite following possible sequences: {poss_seqs}')
            if orig_seq in parsed_seqs.keys():
                parsed_seqs[orig_seq][str(psm_frame.loc[index, 'precursor_mz'])] = matches
            else:
                parsed_seqs[orig_seq] = {str(psm_frame.loc[index, 'precursor_mz']): matches}
    return parsed_seqs


def check_for_unannotated_fixed_mod(data: PSMList, amino_acid: str, unimod_id: int, fixed_mod_tuples: List[Tuple]) -> bool:
    """
    Check if the given modification needs to be present in the data based on the 
    introduced mass difference. One sequence containing the amino acid is searched and
    the mass without and with the modification is calculated and compared to the measured
    mass.
    
    :param PSMList data: The sequences for which the presence of the fixed modification
            is checked.
    :param str amino_acid: The amino acid at which the fixed modification would be located.
    :param int unimod_id: The UNIMOD ID of the fixed modification.
    :param List[Tuple] fixed_mod_tuples: So far found fixed modifications.

    :return: True if the modification must be present and False if not.
    """
    seq_w_cys = None
    # search for sequence containing C to test whether measured mass equals to mass w/ or w/o CAM
    for psm in data:
        if amino_acid in psm.peptidoform.sequence:
            seq_w_cys = psm
            break
        
    if seq_w_cys is not None:
        number_cys = seq_w_cys.peptidoform.sequence.count('C')
        # add fixed modifications to sequence
        seq_w_cys_list = PSMList(psm_list=[deepcopy(seq_w_cys)])
        seq_w_cys_list.add_fixed_modifications(fixed_mod_tuples)
        seq_w_cys_list.apply_fixed_modifications()
        seq_w_cys = seq_w_cys_list[0]

        # format modified sequence correctly with '[]-' at start and '-[]' at end
        modified_sequence = seq_w_cys.peptidoform.modified_sequence
        modified_sequence = f'[]-{modified_sequence}' if not modified_sequence.startswith('[') else modified_sequence
        modified_sequence = f'{modified_sequence}-[]' if not modified_sequence.endswith(']') else modified_sequence
        sequence = re.sub(r'\[\w+\]', '[]', modified_sequence)
        # compute theoretical monoisotopic mass of sequence when CAM present
        theoretical_mass = compute_monoisotopic_mass(sequence) + MOD_MASSES['[UNIMOD:4]'] * number_cys
        # add mass of modifications
        for mod in re.finditer(r'\[\w+\]', modified_sequence):
            if mod.group()[1:-1] in ['di', 'gl', 'hy']:
                unimod_id = pick_unimod_for_ambiguous(mod.span()[0], {mod.span()[0]: mod}, seq_w_cys.metadata['Modifications'])
                theoretical_mass += MOD_MASSES[f'[{unimod_id[0]}]']
            else:
                    heoretical_mass += MOD_MASSES[f'[{modification_mapping[mod.group()[1:-1]][0]}]']
        # measured_mass of sequence
        measured_mass = seq_w_cys.precursor_mz * seq_w_cys.get_precursor_charge() - seq_w_cys.get_precursor_charge() * ATOM_MASSES["H"]

        # CAM in sequence? yes then add to fixed_mod_tuples, else not
        if measured_mass >= theoretical_mass - 1.0 and measured_mass <= theoretical_mass + 1.0:
            return True
        else:
            return False
    return False


def read_MQ(
    msms_file: Path,
    fixed_mods: list,
    # min_loc_prob: float=0.95
) -> pd.DataFrame:
    # ADJUSTED from Gorshkov et al., 2024
    # Read MaxQuant search results and filter with location probability

    # kept (& out-commented) original Gorshkov code, in case modifications are planned to be integrated again later on
    # returns Andromeda score-filtered table, decoys removed

    logging.info(f"Reading PSMs from {msms_file}.")

    raw_file = str(msms_file).split('/')[-3]

    # from compomics psm_utils repo
    try:
        # if have already read once but did not work, don't try again but read reduced file
        less_columns_msms = str(msms_file).replace('.txt', '_less_columns.txt')
        if os.path.isfile(less_columns_msms):
            print('Less columns')
            psms = read_file(
                str(less_columns_msms), filetype="msms"
            )  # this returns a PSMList object (a list of PSM obj., each w/ extracted info from MQ file); expects filepath as string
        else:
            print('Normal')
            psms = read_file(
                str(msms_file)
            )  # this returns a PSMList object (a list of PSM obj., each w/ extracted info from MQ file); expects filepath as string
    except UnicodeDecodeError:
        try:
            msms_helper = pd.read_csv(msms_file, sep='\t')
            msms_helper = msms_helper.drop(columns='Matches') # problem in some files with character '°'
            new_file = str(msms_file).replace('.txt', '')
            msms_helper.to_csv(f'{new_file}_less_columns.txt', sep='\t')
            psms = read_file(
                str(f'{new_file}_less_columns.txt'), filetype="msms"
            )
        except UnicodeDecodeError as e:
            logging.err(f'Could not read {msms_file}. {e}')
            return None
        except Exception:
            logging.err(f'Any other error than UnicodeDecodeError occurred. Could not read {msms_file}. {e}')
            return None

    # for logging purposes
    logging.info(f"{raw_file}: creating psms worked.")
    psm_frame = pd.DataFrame(
        [mq_to_dict(psm) for psm in psms]
    )
    logger.info(psm_frame, extra={"header": f"psm_frame (parsed MQ output from {raw_file}), shape={psm_frame.shape}"})

    # TODO might want to handle TMT later (?)

    # fixed modifications specific for each raw file contained in summary.txt
    fixed_mod_tuples_raw = [
        (modification_mapping[p], [p.split()[-1].strip("()")]) for p in fixed_mods
    ]
    fixed_mod_tuples = []
    # make list of all fixed mods so that each entry equals ("UNIMOD:4", ['C']) or (["UNIMOD:4"], ['C'])
    for mod_tuple in fixed_mod_tuples_raw:
        # if multiple amino acids can be modified by modification:
        # split string up and make separate entry for ech amino acid
        if len(mod_tuple[1]) > 1:
            for amino_acid in mod_tuple[1]:
                fixed_mod_tuples.append(tuple(mod_tuple[0], [amino_acid]))
        else:
            fixed_mod_tuples.append(mod_tuple)
    # in TUM_Cys_CBM files with DDA: no annotation that Carboxymethyl as fixed modification
    if 'TUM_Cys_CBM' in str(msms_file) and (['UNIMOD:6'], ['C']) not in fixed_mod_tuples and check_for_unannotated_fixed_mod(data=psms,
                                                                                                                             amino_acid='C',
                                                                                                                             unimod_id=6):
        fixed_mod_tuples.append((['UNIMOD:6'], ['C']))
    # check if CAM is present in dataset and only then add to fixed modifications
    if (["UNIMOD:4"], ["C"]) not in fixed_mod_tuples and ("UNIMOD:4", ["C"]) not in fixed_mod_tuples and check_for_unannotated_fixed_mod(data=psms,
                                                                                                                             amino_acid='C',
                                                                                                                             unimod_id=4):
        fixed_mod_tuples.append((['UNIMOD:4'], ['C']))

    # this combo of 2 commands adds so-far-missing annotations for fixed mods --> changed to Unimod
    psms.add_fixed_modifications(fixed_mod_tuples)
    psms.apply_fixed_modifications()

    logging.info(f"{raw_file}: Converting to DataFrame.")
    psm_frame = pd.DataFrame(
        [mq_to_dict(psm) for psm in psms]
    )  # tried psm_frame = psms.to_dataframe()  but it returns strange output
    # psm_frame['nr_phospho'] = psm_frame['proforma'].str.count('\[Phosphorylation\]')
    # psm_frame['nr_sites'] = psm_frame['sequence'].str.count('[STY]')
    # psm_frame['nr_located_sites'] = psm_frame['phospho_prob'].str.findall('\(([0-9\.]+)\)').apply(lambda l: np.sum([float(x) >= min_loc_prob for x in l])).astype(int) #parsing located sites
    

    # transform variable modifications to UNIMOD notation
    # for (mq_mod, unimod) in modification_mapping.items():
    #     psm_frame['proforma'] = psm_frame['proforma'].apply(lambda s: s.replace(mq_mod, unimod))
    # TODO on datasets where mods are not annotated in [] in MQ sequence, but maybe in (), check how to integrate this
    #psms.rename_modifications(
        #modification_mapping
    #)  # based on a dict (modification_mapping), renames mods in every PSM of the psms dict
    parsed_seqs = parse_modifications(psm_frame) # parse modifications to UNIMOD
    logging.info(f'{raw_file}: Finished parsing.')
    # add first parsed match to psm_frame
    # -> TODO what if multiple solutions stored (so far not happened)? -> duplicate entry if multiple??
    psm_seqs = [parsed_seqs[seq][str(mz)][0] if seq in parsed_seqs.keys() and str(mz) in parsed_seqs[seq].keys() else seq
                for seq, mz in zip(psm_frame['proforma'], psm_frame['precursor_mz'])]
    # check that only one possible mass stored -> good if output is {1}
    logging.info(f'{raw_file}: {set([len(seqs[mass]) for seqs in parsed_seqs.values() for mass in seqs.keys()])}')
    psm_seqs = [seq[:-3] if seq.endswith('-[]') else seq for seq in psm_seqs]
    psm_frame['proforma'] = psm_seqs
    
    psm_frame["proforma"] = psm_frame["proforma"].str.replace(
        "-[", "[", regex=False
    )  # converting c-term modifications to modifications of the last AA # FIXME correct with methylation and oxidation as C-terminal modifications??
    # add unmodified C- and N-termini
    psm_frame["proforma"] = psm_frame["proforma"].apply(
        lambda s: s + "-[]" if not s.endswith("-[]") else s
    )
    psm_frame["proforma"] = psm_frame["proforma"].apply(
        lambda s: "[]-" + s if not s.startswith("[") else s
    )
    psm_frame["theor_mass"] = psm_frame["proforma"].apply(
        compute_monoisotopic_mass
    )  # done here w/ Method by Noah, cause value of psm_utils didn't cover mods in same way (?)

    # correcting masses to match non calibrated features
    evidence = pd.read_csv(
        msms_file.parent / "evidence.txt", sep="\t", index_col="id", low_memory=False
    )
    ppm_shift = (
        evidence.rename(lambda s: s.lower(), axis=1)
        .reindex(psm_frame["evidence"])["uncalibrated mass error [ppm]"]
        .values
    )
    ppm_shift = np.nan_to_num(ppm_shift, np.nanmedian(ppm_shift))
    psm_frame["ppm_shift"] = ppm_shift  # added by Noah
    # if is_tmt:     # moved code here for putative later use
    #     # the ppm shifts for tmt datasets are huge -> masses wouldn't make any sense
    #     # apparently there are also more PFMs when adding a hydrogen mass, >6 fold more for PXD042217...
    #     # empirically, these numbers are in line with the non-tmt data
    #     psm_frame['mass'] = psm_frame['theor_mass'] + 1.007825035
    # else:
    psm_frame["mass"] = psm_frame["theor_mass"] * (1 + psm_frame["ppm_shift"] * 1e-6)
    logging.info(f"Median mass shift: {np.median(ppm_shift):.3f} ppm")

    # high quality index
    hq = np.logical_and(
        # np.logical_and(psm_frame['nr_phospho'] == psm_frame['nr_located_sites'], ~psm_frame['decoy']),
        # np.logical_and(psm_frame['score'] > 50, psm_frame['nr_phospho'] > 0))
        psm_frame["score"] >= 70,
        ~psm_frame["decoy"],  # filter for andromeda score >= 70 & not being a decoy
    )

    logging.info(f"{raw_file}: {hq.sum()} of {psm_frame.shape[0]} PSMs pass the quality filter")

    return psm_frame[hq].copy()


def find_raw_dir(msms_file_path: Path, rf_name: str) -> Tuple[Path, Path]:
    # Author: Ayla

    # TODO consider using find_filepaths & root dir --> if raw files are in subdirs!
    relative_paths = [
        f"{rf_name}.RAW",
        f"{rf_name}.raw",
    ]
    # msms.txt file is usually in a sub-dir, raw files are 1 dir level above - that that has not to be the case ...
    # try up to 2 levels up
    # TODO later: maybe use parameter to define how far up to look for raw file
    for rel_path in relative_paths:
        # look for raw file next to msms.txt
        rawfile_path = msms_file_path.parent / rel_path
        if rawfile_path.exists():
            break

        # look for raw file 1 level up
        rawfile_path = msms_file_path.parent.parent / rel_path
        if rawfile_path.exists():
            break

        # look for raw file 2 levels up
        rawfile_path = msms_file_path.parent.parent.parent / rel_path
        if rawfile_path.exists():
            break

    if not rawfile_path.exists():
        logging.info(
            f"Could not find rawfile {rf_name} in {msms_file_path} or up to 2 levels up, skipping rawfile"
        )
        # partial processing for only some raw files per msms.txt is a thing here (already for Gorshkov)
        return None, None

    base_path = rawfile_path.parent
    # logging.info(f"base path: {base_path}")

    return rawfile_path, base_path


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
    """_summary_

    # 3, 4 or 5 criteria are checked depending on the mode
    created for reusability

    Args:
        df (pd.DataFrame): _description_
        single_entry (pd.Series): _description_
        se_rt_start (str): column name to access RT start in single entry.
        se_rt_end (str): column name to access RT end in single entry.
        se_mass (str): column name to access mass in single entry.
        faims_mode (bool, optional): _description_. Defaults to False.
        se_cv (str, optional): column name to access CV in single entry. Defaults to None.
        use_charge (bool, optional): _description_. Defaults to False.
        se_charge (str, optional): column name to access charge in single entry. Defaults to None.

    Returns:
        pd.Index: index object, subset of df.index following the criteria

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
    # ADJUSTED from Gorshkov et al., 2024
    # 1 MS2-based PSM entry is compared to all features
    # --> features that are matched to a PSM, save the respective peptide seq. in a separate column called "match" & save it's Andromeda score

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
    # ADJUSTED from Gorshkov et al., 2024
    """
    Group peptide feature matches based on similar mass & RT - across charges
    CAUTION!! this limits to cases w/ all charges eluting at similar RTs!
    different RTs for a peptide are currently only considered, if at least 1 peptide of another RT is identified in MS2 --> different feature_group_ids
    """
    features["feature_group_id"] = -1
    feature_group_id = 1

    # only start from features where a match to an MS2-based peptide seq. could be established,
    # but integrates also unmatched features (no peptide seq. assigned) into feature groups
    for index in features.index[features["match_count"] > 0]:
        # import pdb; pdb.set_trace()
        # breakpoint()
        current_feature = features.loc[index]
        # if current_feature['feature_group_id'] == -1:  # == curr. feat. not assigned to a group so far
        if features.at[index, "feature_group_id"] == -1:  # == not assigned so far
            mass = features.at[index, "massCalib"]
            start = features.at[index, "rtStart"]
            end = features.at[index, "rtEnd"]
            cv = features.at[index, "FAIMS"]

            # select other features based on similar mass and overlapping elution to current feature
            # TODO look for other criteria in addition, e.g. feature shape (spectral angle) to match feature groups
            # TODO use this & find error - because of the <= & start & end being assigned the other way around! (overlap, not 1:1)
            # match_index = matching_idx(
            #     df=features,
            #     single_entry=current_feature,
            #     se_rt_start='rtStart',
            #     se_rt_end='rtEnd',
            #     se_mass='massCalib',
            #     faims_mode=faims_mode,
            #     se_cv='FAIMS',
            #     use_charge=False,
            # )
            # join_candidates = features[match_index]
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
            )  # features are already assigned to other feat. groups())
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
                    # best_delta = current_feature.at[index, 'massCalib'] * mzTol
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
                        # delta = np.abs(current_feature.at[index, 'massCalib'] - np.mean(features.loc[features['feature_group_id'] == i, 'massCalib']))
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
    # features.drop(features.index[features['feature_group_id'] == -1], axis=0, inplace=True)

    logging.info("Solving multiple assignments if needed")
    features_mapped = features.drop(
        features.index[features["feature_group_id"] == -1], axis=0
    )
    # try solving multiple assignment cases (in quite a simple way)
    # also geting some stats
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
            # feature can be merged - all scan numbers are consequtive with max 1 gap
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


def extract_feature_properties(group, faims_mode=False):
    # taken from Gorshkov et al., 2024

    # this method is used to prepare query input for XIC
    # method applied per feature group assigned to a particular feature_group_id
    # get 1 representative value per feature group for those properties:
    # 'massCalib': 'mean', 'rtApex': 'mean', 'rtStart': 'min', 'rtEnd': 'max’
    # charge is ignored, cause more charges are tried to be extracted based on this

    # this is a check to only process feature groups that have a peptide sequence assigned
    group["sequence"] = group["match"].str.replace(r"\/\d+?", "", regex=True)
    sequence_vect = (
        group.loc[group["match"].astype(str) != "", "sequence"]
        .str.split(";", expand=True)
        .values.flatten()
    )
    sequence_vect = np.unique(sequence_vect[sequence_vect != None])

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
    # taken from Gorshkov et al., 2024

    # applied to a single feature_group_id w/ agg. mass & RT values
    # for a defined range of charges creates m/z values
    # result is df with several rows for the particular feature_group_id

    charge = np.arange(min_charge, max_charge + 1).reshape(-1, 1)  # creates a 2D array
    mz = row["mass"] / charge + PROTON * mode  # 2D array
    index = [f'{row["feature_group_id"]}_{z[0]}' for z in charge]
    result = pd.DataFrame(mz, columns=["mz"], index=index)
    result["z"] = charge
    result["mass"] = row["mass"]  # mean of feature group
    result["rt_start"] = row["rtStart"]  # min RT of feature group
    result["rt_end"] = row["rtEnd"]  # max RT of feature group
    result["rt"] = row["rtApex"]  # mean rtApex of feature group
    result["proforma"] = row["proforma"]
    result["feature_group_id"] = row["feature_group_id"]
    if "FAIMS" in row.keys():
        result["scan_filter"] = f'ms cv={row["FAIMS"]}'

    return result


def AUC(x, y):
    # taken from Gorshkov et al., 2024

    # x = RTs, y = intensities
    # element-wise addition / subtraction operation
    # TODO check what exactly is done here --> literature

    return (0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])).sum()


def second_trfp_xics_mode(features, rawfile_path, xic_input_json, xic_output_json):
    # per PFM group (feature_group_id) extract mass & RT value ranges
    # there can still be several entries for the same peptide seq., but then with diff. e.g. RT values each time
    # --> different starting points for subsequent TRFP XIC
    agg_feature_groups = (
        features[features.feature_group_id != -1]
        .groupby("feature_group_id")
        .apply(extract_feature_properties)
    )
    agg_feature_groups.index.names = ["feature_group_id", "proforma"]
    agg_feature_groups.reset_index(inplace=True)

    # making mz-table with all theoretical m/z values, args: row, min_charge, max_charge, mode
    mz_table_raw = pd.concat(
        agg_feature_groups.apply(
            expand_charges, axis=1, args=(min_charge, max_charge, 1)
        ).tolist()
    )  # agg_feature_groups table, but exploded across range of CSs --> calc. all putative m/z
    # reduce mz_table to the actually measured m/z range
    mz_table = mz_table_raw[
        (mz_table_raw.mz >= np.floor(features["mz"].min()))
        & (mz_table_raw.mz <= np.ceil(features["mz"].max()))
    ].copy()  # w/o copy, get SettingWithCopyWarning

    mz_table["tolerance"] = 5
    mz_table["tolerance_unit"] = "ppm"
    mz_table[
        "comment"
    ] = (
        mz_table.index
    )  # this is the feature_group_id, based on which the calc. was started & the charge
    logging.info(
        f"mz_table (agg. PFM groups w/ all hypothetical CS + m/zs) | all calc. m/z: {mz_table_raw.shape}, reduced to measured m/z range: {mz_table.shape} | total # PFM groups: {agg_feature_groups.shape[0]}"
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

    # run TRFP in xic mode: returns chromatogram data based on JSON filter input, specifying neither output dir or file, writes to the input directory.
    try:
        # try HPC slurm module
        logging.info(
            f"Using TRFP to extract data for {mz_table.shape[0]} candidate XICs"
        )
        process = subprocess.run(
            [
                "bash",
                "-c",
                f"""module load thermorawfileparser/1.4.3 && mono ThermoRawFileParser.exe xic -i={rawfile_path} -j={xic_input_json} && module unload thermorawfileparser/1.4.3""",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except CalledProcessError as e:
        logging.info(
            f"TRFP execution via HPC slurm module failed --> Calling ThermoRawFileParser.exe directly (expecting it in home folder)"
        )
        # TODO in proper method, using verbose, add print of warning with error message e, too
        # try local install
        try:
            process = subprocess.run(
                [
                    "bash",
                    "-c",
                    f"mono ~/ThermoRawFileParser1.4.5/ThermoRawFileParser.exe xic -i {rawfile_path} -j {xic_input_json}",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
        except CalledProcessError as ex:
            logging.warning(
                f"TRFP execution via ~/ThermoRawFileParser1.4.5/ThermoRawFileParser.exe also failed.\n{ex}"
            )
            raise Exception("TRFP XIC extraction failed")

    # reading TRFP xic output
    """ TRFP xic data has following structure:
    chromatograms.keys() > dict_keys(['OutputMeta', 'Content'])
    chromatograms['OutputMeta'] > {'base64': False, 'timeunit': 'minutes'}
    chromatograms['Content'] > list of dicts like the following:

        {'Meta':
            {'MzStart': 377.5270677699096, 'MzEnd': 377.53084305946373, 'RtStart': 14.6846118442667, 'RtEnd': 15.0878532621333, 'Comment': '725_3'},
            'RetentionTimes': [14.684611844266668, 14.718002039466667, 14.751485913066666, 14.784717992, 14.819194054399999, 14.852729885333334, 14.885959831466666, 14.9191609616, 14.952982055733335, 14.986495130666666, 15.021114705333334, 15.055632289866667, 15.087853262133333],
            'Intensities': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 41378.09765625]
        }
    """
    with open(xic_output_json, "r") as xic_output:
        chromatograms = json.load(xic_output)

    # integrity check
    if not np.all(
        mz_table["comment"]
        == [cr["Meta"]["Comment"] for cr in chromatograms["Content"]]
    ):
        logging.critical("Misalignment between XICs and mz_table!")
        raise Exception("Misalignment; processing failed")
    # calculating areas - the following 2 operations ASSUME the ORDER is PRESERVED
    mz_table["area"] = [
        AUC(np.array(cr["RetentionTimes"]), np.array(cr["Intensities"]))
        for cr in chromatograms["Content"]
    ]
    mz_table["intensity_lists"] = [cr["Intensities"] for cr in chromatograms["Content"]]
    mz_table["rt_lists"] = [cr["RetentionTimes"] for cr in chromatograms["Content"]]
    # reduce to those entries that contain a signal
    mz_table = mz_table[~(mz_table.area.isna() | (mz_table.area == 0))]
    # prepare some columns in preparation for later merging w/ TRFP results
    mz_table["source"] = "TRFP"
    mz_table["feature_group_id"] = (
        mz_table["comment"].str.split("_", expand=True).iloc[:, 0]
    )  # .astype(int)
    mz_table.insert(0, "feature_id", range(1, 1 + len(mz_table)))
    mz_table.loc[:, "feature_id"] = mz_table.feature_id.astype(str)
    mz_table["label"] = mz_table[["feature_group_id", "feature_id"]].agg(
        "|".join, axis=1
    )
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
    mz_table.loc[:, "charge"] = mz_table.charge.astype(str)
    mz_table.loc[:, "mz_rounded"] = mz_table.mz_rounded.astype(str)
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
    mz_table["datasource_featureID_z_mz"] = mz_table[
        ["source", "label", "charge", "mz_rounded"]
    ].agg("_".join, axis=1)

    logging.info(f"Retrieved MS1 TRFP XICs: {mz_table.shape}")
    return mz_table


def aggregate_csd(g):
    # ADJUSTED from Gorshkov et al., 2024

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


def select_best_row(group: pd.DataFrame) -> pd.Series:
    """
    Select the best row for one modified sequence depending on the highest number
    of different observed charge states or, if ambiguous, on the highest minimal
    Andromeda score.
    
    :param pd.DataFrame group: The data containing only one modified sequence from
            one raw file derived from different MS1 features.
    
    :return: A pd.Series with the best row.
    """
    if len(group) == 1:
        return group
    max_cs = group["number_diff_cs"].max()
    best_group = group[group["number_diff_cs"] == max_cs]
    if len(best_group) == 1:
        return best_group
    return best_group.loc[[best_group["min_andromeda_score"].idxmax()]]


def extract_csd_of_1mq_file_per_raw(msms_file_path: Path):
    # modified from Gorshkov et al., 2024 extract_CSD_phospho.py main()

    # extract fixed modifications from summary.txt --> assumption: all raw files of a search share the same fixed mods
    # TODO later: might want to differentiate raw files, look at commit 7bc647c90ce088ef38a5cecbd5f95a5585e9c222 (but needs some more work)
    #logging.info(f'{msms_file_path.parent}/summary.txt')
    summary = pd.read_csv(msms_file_path.parent / "summary.txt", sep="\t")
    fixed_mod_cols = [
        col
        for col in ["Fixed modifications", "Multi modifications"]
        if col in summary.columns and summary[col].any()
    ]
    fixed_mods = []
    if fixed_mod_cols:
        for col in fixed_mod_cols:
            fixed_mods.extend(list(set(summary[col].dropna().values)))

    psm_frame = read_MQ(msms_file_path, fixed_mods)
    if psm_frame is None:
        return

    # iterate over all rawfiles in the msms.txt
    for rf_name, psms in psm_frame.groupby("run"):
        # logging.info(f'Processing {rf_name}')

        # prepare all the needed paths here
        # the dir where the raw file(s) lie is the base_path variable - this dir will then hold all the intermediate files
        rawfile_path, base_path = find_raw_dir(msms_file_path, rf_name)
        if rawfile_path is None and base_path is None:
            continue

        features_path = base_path / f"{rf_name}.features.tsv"
        if not features_path.exists():
            logging.warning(
                f"biosaur2 features file not found for {rf_name}, the rest of the steps will be skipped for this raw file"
            )
            continue

        # this is the processing result per raw file ("wide" format table w/ csd per feature group) - check for its existence to optimize runtime
        csd_output = base_path / f"{rf_name}_csd_fg.parquet"  # save in a central place!
        if csd_output.exists() and not overwrite:
            logging.info(
                f"{csd_output} file already exists, moving on to the next raw file"
            )
            continue

        id_features_output = (
            base_path / f"{rf_name}_identified_features_biosaur.parquet"
        )
        if run_trfp_xic:
            xic_input_json = base_path / f"{rf_name}_mz.json"
            xic_output_json = base_path / f"{rf_name}.json"
            id_features_output = (
                base_path / f"{rf_name}_identified_features_biosaur_n_trfp.parquet"
            )

        # load features extracted by biosaur2
        features = pd.read_csv(
            features_path,
            sep="\t",
            converters={
                "mono_hills_intensity_list": literal_eval
            },  # parse the content of these columns to lists - are otherwise a string
        )
        logging.info(f"Read {features.shape[0]} features")
        # logger.info(features, extra={"header": f"biosaur2 features table for raw file {rf_name}, shape={features.shape}"})

        logging.info(f"Mapping {psms.shape[0]} MQ-PSMs to {features.shape[0]} biosaur2 features")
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
        features["andromeda_score"] = features["andromeda_score"].apply(
            lambda s: set(s.strip(";").split(";"))
        )
        features["match_count"] = features["match"].str.count(";") + 1
        features.loc[features["match"] == "", "match_count"] = 0
        logging.info(
            f'{features.shape} | Found PFMs (= matches between biosaur2 features & parsed MQ-results): {Counter(features["match_count"])}  <-- displayed features counts are split by # of matches to unique peptide seq.)'
        )
        # logger.info(features.columns)
        # logger.info(features, extra={"header": f"biosaur2 features table incl. indicated matches, shape={features.shape}"})
        # features.to_csv(base_path / "tmp_biosaur_PFM.csv")

        logging.info("Grouping PFMs")
        groupPFMs(
            features
        )  # modifies in-place --> removes features that couldn't be matched to a peptide seq., groups features w/ matching mass & RT, removes the rest
        # introduces unique feature_group_id column: each entry in the resulting table has a unique combo of feature_group_id + charge
        # a unique peptide sequence (match) + charge combo can be assigned several feature_group_id's --> different RT ranges per creation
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
                features.loc[
                    feat_df[(feat_df["match_count"] == 0)].index, "modified_sequence"
                ] = list(filter(bool, feat_df["match"].unique()))[0]
        # prepare some columns in preparation for later merging w/ TRFP results
        features["source"] = "biosaur2"
        features["level1_biosaur"] = ""
        features.loc[features.match_count > 0, "level1_biosaur"] = "x"
        features["level2_biosaur"] = ""
        features.loc[
            ((features.match_count == 0) & (features.feature_group_id != -1)),
            "level2_biosaur",
        ] = "x"
        features.loc[:, "feature_group_id"] = features.feature_group_id.astype(str)
        features.loc[:, "feature_id"] = features.feature_id.astype(str)
        features["label"] = features[
            ["feature_group_id", "feature_id", "level1_biosaur"]
        ].agg("|".join, axis=1)
        features["mz_rounded"] = features["mz"].round(3)
        features.loc[:, "charge"] = features.charge.astype(str)
        features.loc[:, "mz_rounded"] = features.mz_rounded.astype(str)
        features["datasource_featureID_z_mz"] = features[
            ["source", "label", "charge", "mz_rounded"]
        ].agg("_".join, axis=1)
        features["intensity_lists"] = features["mono_hills_intensity_list"]
        # calc. individual RT values - assumption: equally spaced
        features["rt_lists"] = features.apply(
            lambda row: np.linspace(row.rtStart, row.rtEnd, row.nScans), axis=1
        )
        features["area"] = features.apply(
            lambda row: AUC(
                np.array(row["rt_lists"]), np.array(row["mono_hills_intensity_list"])
            ),
            axis=1,
        )

        logging.info(
            f"biosaur2 features table w/ grouped PFMs, shape={features.shape}, # features assigned to a group={len(features[features.feature_group_id != -1])}, # unique feature_group_ids={len(features.feature_group_id.drop_duplicates())}, # unique peptide seq (incl. mods)={len(features.match.drop_duplicates())}, # of feature groups with peptide ID transfer={counter}"
        )

        if features.shape[0] == 0:
            logging.warning(
                f"{rf_name} - no features left after grouping, the rest will be skipped"
            )
            continue

        if run_trfp_xic:
            # TRFP can be run a second time - this time in XIC mode - on a query of rt start & end & masses, build from features table
            mz_table = second_trfp_xics_mode(
                features, rawfile_path, xic_input_json, xic_output_json
            )

            # concat biosaur & TRFP tables below each other
            feat_biosaur_trfp = pd.concat([features, mz_table], axis=0)
            feature_out_df = feat_biosaur_trfp
        else:
            # only biosaur, no TRFP XIC
            feature_out_df = features

        # reduce to those entries w/ identification
        feature_out_df_filt = feature_out_df[
            feature_out_df.modified_sequence.str.len() > 0
        ]
        feature_out_df_filt["raw_file"] = rf_name
        # logger.info(f"all features: {feature_out_df.shape}, features w/ identification: {feature_out_df_filt.shape}")
        feature_out_df_filt.to_parquet(id_features_output, index=False)

        # transform feature-centric table /w separate CS to CSD format per feature_group_id ("wide" table), using area as intensity measure - can have several occurences per modified_sequence!
        csd_table = pd.DataFrame(
            feature_out_df_filt.groupby("feature_group_id")
            .apply(aggregate_csd)
            .tolist()
        )  # basically a pivot transformation, bringing charges into wide format
        csd_table.rename(
            columns={
                k: v for k, v in zip(csd_table.columns, csd_table.columns.astype(str))
            },
            inplace=True,
        )

        # formatting and sanity checks of csd_table (previously 4_combine_proj_csd_per_raw.ipynb)
        # additional columns
        # need to have a second column like this, cause proforma column (or whatever seq. column used) in overwritten in hugginface dataset class of dlomix
        csd_table["proforma"] = csd_table["modified_sequence"]

        # add missing charges to csd_table
        cols_charge_states = ['1', '2', '3', '4', '5', '6']
        for charge in cols_charge_states:
            if charge not in csd_table.columns:
                csd_table[charge] = np.nan
        csd_table = create_csd_vector_columns(csd_table, charge_cols = ["1", "2", "3", "4", "5", "6"])
        
        # delete old CSD vector columns
        #csd_table = csd_table.drop(["most_abundant_charge_state", "observed_charge_states", "charge_state_dist"], axis=1) # some error when activated and columns not present

        csd_table["peptide_length"] = csd_table["proforma"].apply(peptide_length_unimod)
        csd_table["number_of_basic_sites"] = csd_table["proforma"].apply(number_of_basic_sites)

        # drop rows where all values of the columns 1 2	3 4	5 6 are NaN or zero
        csd_table = csd_table.dropna(subset=cols_charge_states, how='all')  
        csd_table = csd_table[~(csd_table[cols_charge_states] == 0).all(axis=1)]

        # drop rows with ambiguous sequences ";" in seq. column
        csd_table = csd_table[~csd_table['modified_sequence'].str.contains(';')]

        csd_table = csd_table.reindex(columns=sorted(csd_table.columns))

        # if wanted: combine csd feature groups so that each peptide sequence only once per raw file
        #if combine_csd_fg:
            # create CSD columns
            #csd_table = create_csd_vector_columns(csd_table)
            # select best row
            #csd_table = csd_table.groupby("modified_sequence", group_keys=False).apply(select_best_row)
        
        csd_table.to_parquet(
            csd_output, index=False
        )  # save the CSD per feature groups - not yet aggregated to peptides & with abs. intensity values
        logging.info(f'Wrote {csd_output} after completion of parsing.')

    logging.info(f"CSD processing of all raw files of {msms_file_path} completed")


def runner(args: argparse.Namespace):
    """runs the ThermoRawFileParser & biosaur2 calls & the subsequent CSD preparation

    Args:
        args (argparse.Namespace): parsed commandline arguments
    """
    # global scope
    # global minprob
    global run_trfp_xic
    global overwrite
    global min_charge
    global max_charge
    #global combine_csd_fg

    root_dir = Path(args.root)
    run_trfp = args.run_trfp
    run_bs = args.run_bs
    overwrite = args.overwrite
    run_trfp_xic = args.run_trfp_xic
    # minprob = args.minprob
    min_charge = args.min_charge
    max_charge = args.max_charge
    #combine_csd_fg = args.combine_csd_fg

    # optionally run ThermoRawFileParser
    # ----------------------------------
    if run_trfp:
        logging.info(
            "transform raw to mzML files - this uses the ThermoRawFileParser module on the HPC cluster!"
        )

        rawfile_paths = find_filepaths(root_dir, ".raw")
        logging.info(f"first 2 files to be processed: {rawfile_paths[:2]}")

        if not overwrite:
            # only run for files that don't already have the output
            rawfile_paths = [
                raw_path
                for raw_path in rawfile_paths
                if not raw_path.with_suffix(".mzML").exists()
            ]

        with ProcessPoolExecutor(max_workers=20) as executor:
            executor.map(
                raw_to_mzml,  # has internal check to not repeat for existing mzML files
                rawfile_paths,
            )

    # optionally run biosaur2
    # -----------------------
    if run_bs:
        logging.info("extract features from mzML files using biosaur2")

        mzml_file_paths = find_filepaths(root_dir, ".mzML")
        logging.info(f"first 2 files to be processed: {mzml_file_paths[:2]}")

        if not overwrite:
            # only run for files that don't already have the output
            mzml_file_paths = [
                mzml_path
                for mzml_path in mzml_file_paths
                if not mzml_path.with_suffix(".features.tsv").exists()
            ]

        # check if biosaur2 is installed by calling its help page
        try:
            subprocess.run(
                ["biosaur2", "-h"],
                check=True,
            )
        except (CalledProcessError, FileNotFoundError) as e:
            logging.warning(
                f"biosaur2 is not installed in your conda environment. Do so by running: `pip install biosaur2`\n{e}"
            )
            sys.exit(1)  # exiting with a non zero value for returning from an error
        
        with ProcessPoolExecutor(max_workers=10) as executor:
            executor.map(extract_biosaur2_features, mzml_file_paths)

    # do CSD extraction
    # -----------------
    # extract abs. intensities (feature areas) & group to CSD per feature group - can have several occurences per modified sequence!
    # NO aggregation across raw files!

    logging.info("extract CSDs")

    # get all MQ msms.txt file paths
    msms_files = find_filepaths(root_dir, "msms.txt")

    # removes non-"msms.txt" files (like aifMsms.txt or .msms.txt) from the list
    msms_files = [ms_path for ms_path in msms_files if ms_path.name == "msms.txt"]
    logging.info(f"first 2 files to be processed: {msms_files[:2]}")

    # run CSD extraction per msms.txt file
    with ProcessPoolExecutor(max_workers=20) as executor:
        executor.map(extract_csd_of_1mq_file_per_raw, msms_files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__
    )

    parser.add_argument(
        "-r",
        "--root",
        help="root directory to start recursive searches for files from, intermediate outputs will be stored inplace, defaults to .",
        type=str,
        default=".",
    )
    parser.add_argument(
        "-t",
        "--run_trfp",
        help="flag to run ThermoRawFileParser for creation of mzML files from raw files",
        action="store_true",  # stores the value True to the variable run_trfp if -t is an CL argument
    )
    parser.add_argument(
        "-b",
        "--run_bs",
        help="flag to run biosaur2 for creation of feature tables from mzML files",
        action="store_true",  # stores the value True to the variable run_bs if -b is an CL argument
    )
    parser.add_argument(
        "-w",
        "--overwrite",
        help="flag to overwrite existing TRFP mzML files, biosaur2 feature tables & created CSD tables in parquet format",
        action="store_true",  # stores the value True to the variable overwrite if -w is an CL argument
    )
    parser.add_argument(
        "-x",
        "--run_trfp_xic",
        help="flag to run TRFP a second time, this time in xic mode, based on the biosaur2 features to extract more XICs from raw data - contains no QC criteria!",
        action="store_true",  # stores the value True to the variable run_trfp_xic if -x is an CL argument
    )
    # TODO does not work for some reason
    #parser.add_argument(
        #"-c",
        #"--combine_csd_fg",
        #help="flag to directly select one one measurement per sequence for each raw file",
        #action="store-true",  # stores the value True to the variable run_trfp_xic if -c is an CL argument
    #)

    # for ORIGIN, modifications are not relevant atm --> no support integrated rn
    # parser.add_argument('-p', '--minprob',
    #     help="Minimal probability of modification-sites, defaults to 0.95",
    #     default=0.95, type=float
    #     # TODO check this value (I know localization prob. of > 0.75, combined with delta score >= 5 filter for phospho - and not for other PTMs)
    # )
    parser.add_argument(
        "-s",
        "--min_charge",
        help="minimum charge state to be considered for Charge State Distribution (CSD). Defaults to 1",
        type=int,
        default=1,
    )
    parser.add_argument(
        "-e",
        "--max_charge",
        help="maximum charge state to be considered for Charge State Distribution (CSD). Defaults to 6",
        type=int,
        default=6,
    )

    # TODO add optional parameter verbose (w/ default value)

    args = parser.parse_args()
    logging.info(f"all passed arguments: {args}")

    runner(args)
