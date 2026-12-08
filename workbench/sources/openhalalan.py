"""Adapter for OpenHalalan's National and Local Elections vote-count extract.

Expected file: NLE_Vote_Counts_2007-2025.csv.gz (or a CSV with the same columns).
One row is one candidate's tally in one locality's race in one election year.

The column names below come from a third-party analysis of this file, not from
OpenHalalan's own documentation. If your copy differs, the loader stops and
prints the columns it found, so the mapping can be fixed here.

Known issues in this file, reported by that analysis and handled here:
- Names escaped twice as HTML and then uppercased ("PEOPLE&AMP;APOS;S").
  Fixed by workbench.text.clean_text.
- Overseas and absentee posts ("AMERICAS") are not real localities. They are
  kept, flagged by is_geographic, so national totals still include them.
- City names repeat across provinces, so a locality is always (province, city).
- Some 2025 BARMM races have zero votes for every candidate (the election was
  postponed). They are kept and reported by the validation step.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from workbench.sources import STANDARD_COLUMNS
from workbench.text import clean_series, last_name_of

ADAPTER = "openhalalan"
LICENCE = "ODbL (check the copy you received)"
REQUIRED = ["year", "position", "province", "city", "candidate_name", "votes"]
OPTIONAL = ["region", "district", "party", "is_geographic", "last_name"]

_TRUE = {"TRUE", "T", "1", "YES", "Y"}
_FALSE = {"FALSE", "F", "0", "NO", "N"}


def _to_bool(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.upper()
    out = pd.Series(pd.NA, index=series.index, dtype="boolean")
    out[text.isin(_TRUE)] = True
    out[text.isin(_FALSE)] = False
    return out


def read(path: str | Path) -> pd.DataFrame:
    """Read the file and return the standard results table."""
    wanted = set(REQUIRED + OPTIONAL)
    raw = pd.read_csv(path, compression="infer", low_memory=False, dtype=str,
                      usecols=lambda c: c.strip().lower() in wanted)
    raw.columns = [c.strip().lower() for c in raw.columns]

    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        header = pd.read_csv(path, compression="infer", nrows=0).columns.tolist()
        raise ValueError(
            f"{Path(path).name} is missing columns {missing}. "
            f"Columns in the file: {header}. Update REQUIRED/OPTIONAL in "
            f"workbench/sources/openhalalan.py to match."
        )

    out = pd.DataFrame(index=raw.index)
    out["year"] = pd.to_numeric(raw["year"], errors="coerce").astype("Int64")
    for column in ["position", "region", "province", "city", "district", "party"]:
        out[column] = (clean_series(raw[column]) if column in raw.columns
                       else pd.Series(pd.NA, index=raw.index, dtype="string"))
    out["is_geographic"] = (_to_bool(raw["is_geographic"]) if "is_geographic" in raw.columns
                            else pd.Series(pd.NA, index=raw.index, dtype="boolean"))
    out["candidate"] = clean_series(raw["candidate_name"])
    from_candidate = out["candidate"].map(last_name_of).astype("string")
    if "last_name" in raw.columns:
        out["last_name"] = clean_series(raw["last_name"]).fillna(from_candidate)
    else:
        out["last_name"] = from_candidate
    out["votes"] = pd.to_numeric(raw["votes"], errors="coerce").astype("Int64")
    return out[STANDARD_COLUMNS]
