"""Shared constants, UNIMOD modification mapping, and logging configuration used across the CSD extraction pipeline."""

import logging

import pandas as pd

mzTol = 5e-6
index_max = 2
PROTON = 1.00727646677

modification_mapping = {
    "ac": "UNIMOD:1",
    "Acetyl": "UNIMOD:1",
    "Acetyl (Protein N-term)": "UNIMOD:1",
    "ca": "UNIMOD:4",
    "cam": "UNIMOD:4",
    "cy": "UNIMOD:312",
    "Carbamidomethyl (C)": "UNIMOD:4",
    "Carbamidomethyl": "UNIMOD:4",
    "di": "UNIMOD:425",
    "de": "UNIMOD:7",
    "Deamidation (NQ)": "UNIMOD:7",
    "gl": "UNIMOD:27",
    "ph": "UNIMOD:21",
    "Phospho (STY)": "UNIMOD:21",
    "Phospho": "UNIMOD:21",
    "ox": "UNIMOD:35",
    "Oxidation (M)": "UNIMOD:35",
}


class DataFrameFormatter(logging.Formatter):
    """Logging formatter that renders pandas DataFrames row-by-row rather than as an opaque string.

    When a log record's message is a DataFrame the standard formatter would
    produce a single unreadable string. This subclass splits it into one log
    line per row so the output remains human-readable in console and SLURM .err
    files. An optional ``header`` extra attribute is printed as a heading line
    before the rows.

    Source: https://stackoverflow.com/questions/77747229
    """

    def __init__(self, fmt: str, n_rows: int = 4) -> None:
        """
        Args:
            fmt: Format string passed to the parent ``logging.Formatter``.
            n_rows: Maximum number of DataFrame rows to include in the output. Defaults to 4.
        """
        self.n_rows = n_rows
        super().__init__(fmt)

    def format(self, record: logging.LogRecord) -> str:
        """Format *record*, expanding DataFrame messages into individual log lines.

        Non-DataFrame messages are handled by the parent formatter unchanged.
        """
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
