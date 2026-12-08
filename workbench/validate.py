"""Checks on a loaded source, and the Gate 1 decision.

Gate 1 (from the plan): two past cycles load cleanly and their totals match
official figures. Here that means:
  1. no check with severity "error" fails, and
  2. in at least two election years, every official total in
     config/official_totals.csv is matched within the tolerance.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass

import duckdb
import pandas as pd

from workbench.text import last_name_of, name_key


def _count(con, sql: str, params: list) -> int:
    return int(con.execute(sql, params).fetchone()[0])


def coverage_table(con: duckdb.DuckDBPyConnection, source_id: str) -> pd.DataFrame:
    """Localities reporting each (year, position), against that position's best year."""
    table = con.execute(
        """
        SELECT year, position,
               COUNT(DISTINCT coalesce(province, '') || '|' || coalesce(city, '')) AS localities
        FROM results
        WHERE source_id = ? AND is_geographic IS NOT FALSE
        GROUP BY year, position
        ORDER BY position, year
        """,
        [source_id],
    ).df()
    table["best_year_localities"] = table.groupby("position")["localities"].transform("max")
    table["coverage"] = table["localities"] / table["best_year_localities"]
    return table


def structural_checks(con: duckdb.DuckDBPyConnection, source_id: str,
                      min_coverage: float = 0.5) -> pd.DataFrame:
    p = [source_id]
    rows = []

    def add(check, severity, count, detail=""):
        rows.append({"check": check, "severity": severity, "count": int(count),
                     "passed": count == 0 or severity == "info", "detail": detail})

    add("rows loaded", "info", _count(con, "SELECT COUNT(*) FROM results WHERE source_id = ?", p))
    add("missing year, position or candidate", "error", _count(con, """
        SELECT COUNT(*) FROM results WHERE source_id = ?
        AND (year IS NULL OR position IS NULL OR candidate IS NULL)""", p))
    add("missing or non-numeric votes", "error", _count(con, """
        SELECT COUNT(*) FROM results WHERE source_id = ? AND votes IS NULL""", p))
    add("negative votes", "error", _count(con, """
        SELECT COUNT(*) FROM results WHERE source_id = ? AND votes < 0""", p))

    dupes = con.execute("""
        SELECT year, position, province, city, district, candidate, COUNT(*) AS n
        FROM results WHERE source_id = ?
        GROUP BY ALL HAVING COUNT(*) > 1
        ORDER BY n DESC LIMIT 5""", p).df()
    dupe_count = _count(con, """
        SELECT COUNT(*) FROM (
            SELECT 1 FROM results WHERE source_id = ?
            GROUP BY year, position, province, city, district, candidate
            HAVING COUNT(*) > 1)""", p)
    add("duplicate candidate rows in one locality", "error", dupe_count,
        "; ".join(f"{r.year} {r.position} {r.city}, {r.province}: {r.candidate} x{r.n}"
                  for r in dupes.itertuples()))

    unscoped = con.execute("""
        SELECT DISTINCT r.position FROM results r
        LEFT JOIN position_scope s USING (position)
        WHERE r.source_id = ? AND s.position IS NULL ORDER BY 1""", p).df()["position"].tolist()
    add("positions with no scope in config/position_scope.csv", "warning", len(unscoped),
        "; ".join(map(str, unscoped)))

    add("rows with unknown is_geographic", "warning", _count(con, """
        SELECT COUNT(*) FROM results WHERE source_id = ? AND is_geographic IS NULL""", p))

    zero = con.execute("""
        SELECT year, position, province, city, SUM(votes) AS total
        FROM results WHERE source_id = ?
        GROUP BY year, position, province, city HAVING SUM(votes) = 0""", p).df()
    examples = zero.groupby(["year", "position"]).size().sort_values(ascending=False).head(5)
    add("locality races with zero total votes", "warning", len(zero),
        "; ".join(f"{year} {position}: {n}" for (year, position), n in examples.items()))

    coverage = coverage_table(con, source_id)
    low = coverage[coverage["coverage"] < min_coverage]
    add(f"(year, position) pairs under {min_coverage:.0%} of best-year coverage", "warning",
        len(low), "; ".join(f"{r.year} {r.position} ({r.coverage:.0%})" for r in low.itertuples()))

    return pd.DataFrame(rows)


def official_totals_check(con: duckdb.DuckDBPyConnection, source_id: str,
                          reference: pd.DataFrame, tolerance_pct: float = 1.0) -> pd.DataFrame:
    """Compare national sums (overseas posts included) with official totals."""
    out = []
    for (year, position), ref_group in reference.groupby(["year", "position"], sort=True):
        data = con.execute("""
            SELECT candidate, any_value(last_name) AS last_name, SUM(votes) AS votes
            FROM results WHERE source_id = ? AND year = ? AND position = ?
            GROUP BY candidate""", [source_id, int(year), position]).df()
        if not data.empty:
            data["key"] = [name_key(ln or last_name_of(c))
                           for ln, c in zip(data["last_name"], data["candidate"])]

        for ref in ref_group.itertuples(index=False):
            row = {"year": int(year), "position": position, "last_name": ref.last_name,
                   "official_votes": int(ref.official_votes), "matched_candidate": None,
                   "data_votes": None, "diff": None, "diff_pct": None, "status": None,
                   "suggestions": "", "source_url": ref.source_url}
            if data.empty:
                row["status"] = "no data for this contest"
                out.append(row)
                continue
            hits = data[data["key"] == name_key(ref.last_name)]
            if len(hits) > 1 and isinstance(ref.first_name_hint, str) and ref.first_name_hint:
                hint = name_key(ref.first_name_hint)
                hits = hits[[hint in name_key(c.split(",", 1)[-1]) for c in hits["candidate"]]]
            if len(hits) == 0:
                row["status"] = "unmatched"
                row["suggestions"] = "; ".join(difflib.get_close_matches(
                    ref.last_name.upper(), data["candidate"].tolist(), n=3, cutoff=0.3))
            elif len(hits) > 1:
                row["status"] = "ambiguous"
                row["suggestions"] = "; ".join(hits["candidate"])
            else:
                hit = hits.iloc[0]
                diff = int(hit["votes"]) - int(ref.official_votes)
                pct = 100 * diff / int(ref.official_votes)
                row.update(matched_candidate=hit["candidate"], data_votes=int(hit["votes"]),
                           diff=diff, diff_pct=round(pct, 3),
                           status="match" if abs(pct) <= tolerance_pct else "mismatch")
            out.append(row)
    frame = pd.DataFrame(out)
    for column in ["data_votes", "diff"]:
        if column in frame:
            frame[column] = frame[column].astype("Int64")
    return frame


@dataclass
class GateResult:
    passed: bool
    years_matched: list[int]
    reasons: list[str]


def gate1(checks: pd.DataFrame, totals: pd.DataFrame) -> GateResult:
    reasons = []
    errors = checks[(checks["severity"] == "error") & ~checks["passed"]]
    for row in errors.itertuples():
        reasons.append(f"error check failed: {row.check} ({row.count})")
    years_matched = sorted(
        int(year) for year, group in totals.groupby("year") if (group["status"] == "match").all()
    ) if not totals.empty else []
    if len(years_matched) < 2:
        reasons.append(f"official totals matched in {len(years_matched)} year(s); need 2")
    return GateResult(passed=not reasons, years_matched=years_matched, reasons=reasons)
