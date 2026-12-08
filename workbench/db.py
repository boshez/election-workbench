"""The results database: one DuckDB file holding every loaded source.

Tables
    sources         one row per loaded file: where it came from and its checksum
    results         the standard results table, tagged with source_id
    position_scope  how far each position's race reaches (national, province, ...)
    pageviews       daily Wikipedia pageviews per article (the attention signal)
    pageviews_meta  the file the pageviews came from, with its checksum

A reload of the same source_id replaces that source's rows in one transaction,
so a failed load never leaves half a source behind.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from workbench.sources import STANDARD_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "workbench.duckdb"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id   VARCHAR PRIMARY KEY,
    adapter     VARCHAR NOT NULL,
    file_name   VARCHAR NOT NULL,
    file_sha256 VARCHAR NOT NULL,
    row_count   BIGINT  NOT NULL,
    loaded_at   TIMESTAMP NOT NULL,
    licence     VARCHAR,
    notes       VARCHAR
);
CREATE TABLE IF NOT EXISTS results (
    source_id     VARCHAR NOT NULL,
    year          INTEGER,
    position      VARCHAR,
    region        VARCHAR,
    province      VARCHAR,
    city          VARCHAR,
    district      VARCHAR,
    is_geographic BOOLEAN,
    candidate     VARCHAR,
    last_name     VARCHAR,
    party         VARCHAR,
    votes         BIGINT
);
CREATE TABLE IF NOT EXISTS position_scope (
    position   VARCHAR PRIMARY KEY,
    scope      VARCHAR NOT NULL,
    multi_seat VARCHAR,
    note       VARCHAR
);
"""

SCOPES = ("national", "region", "province", "district", "city")


def connect(path: str | Path = DEFAULT_DB, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = Path(path)
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    if not read_only:
        con.execute(SCHEMA)
    return con


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_results(
    con: duckdb.DuckDBPyConnection,
    table: pd.DataFrame,
    *,
    source_id: str,
    adapter: str,
    file_path: str | Path,
    licence: str | None = None,
    notes: str | None = None,
) -> int:
    """Replace one source's rows with `table` (already in the standard shape)."""
    if list(table.columns) != STANDARD_COLUMNS:
        raise ValueError(f"table columns must be {STANDARD_COLUMNS}, got {list(table.columns)}")
    staged = table.assign(source_id=source_id)[["source_id", *STANDARD_COLUMNS]]
    checksum = sha256_of(file_path)
    loaded_at = datetime.now(timezone.utc).replace(tzinfo=None)

    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("DELETE FROM results WHERE source_id = ?", [source_id])
        con.register("staged_results", staged)
        con.execute("INSERT INTO results SELECT * FROM staged_results")
        con.unregister("staged_results")
        con.execute("DELETE FROM sources WHERE source_id = ?", [source_id])
        con.execute(
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [source_id, adapter, Path(file_path).name, checksum, len(staged),
             loaded_at, licence, notes],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(staged)


PAGEVIEWS_SCHEMA = """
CREATE TABLE IF NOT EXISTS pageviews (
    date      DATE,
    project   VARCHAR,
    article   VARCHAR,
    country   VARCHAR,
    sub_index VARCHAR,
    views     BIGINT,
    pulled_at VARCHAR
);
CREATE TABLE IF NOT EXISTS pageviews_meta (
    file_name   VARCHAR,
    file_sha256 VARCHAR,
    row_count   BIGINT,
    loaded_at   TIMESTAMP,
    licence     VARCHAR
);
"""
PAGEVIEWS_COLUMNS = ["date", "project", "article", "country", "sub_index", "views", "pulled_at"]


def load_pageviews(con: duckdb.DuckDBPyConnection, path: str | Path) -> int:
    """Replace the pageviews table with one fetch file (from workbench.fetch_pageviews)."""
    frame = pd.read_csv(path, dtype={"views": "int64"}, keep_default_na=False)
    missing = [c for c in PAGEVIEWS_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    frame = frame[PAGEVIEWS_COLUMNS].assign(date=pd.to_datetime(frame["date"]).dt.date)
    con.execute(PAGEVIEWS_SCHEMA)
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("DELETE FROM pageviews")
        con.register("staged_pageviews", frame)
        con.execute("INSERT INTO pageviews SELECT * FROM staged_pageviews")
        con.unregister("staged_pageviews")
        con.execute("DELETE FROM pageviews_meta")
        con.execute("INSERT INTO pageviews_meta VALUES (?, ?, ?, ?, ?)",
                    [Path(path).name, sha256_of(path), len(frame),
                     datetime.now(timezone.utc).replace(tzinfo=None),
                     "CC0 (Wikimedia pageviews, human traffic only)"])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(frame)


def load_position_scope(con: duckdb.DuckDBPyConnection, path: str | Path) -> None:
    scope = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = sorted(set(scope["scope"]) - set(SCOPES))
    if bad:
        raise ValueError(f"Unknown scope values in {path}: {bad}. Use one of {SCOPES}.")
    con.execute("DELETE FROM position_scope")
    con.register("staged_scope", scope[["position", "scope", "multi_seat", "note"]])
    con.execute("INSERT INTO position_scope SELECT * FROM staged_scope")
    con.unregister("staged_scope")
