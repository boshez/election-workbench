"""Load a results file into the database and run the Gate 1 checks.

Run from the project folder:
    uv run python -m workbench.build_db --file data/raw/NLE_Vote_Counts_2007-2025.csv.gz

Re-run only the checks (after editing config/official_totals.csv, say):
    uv run python -m workbench.build_db --check-only

Add or replace the Wikipedia pageviews (the attention signal) without touching results:
    uv run python -m workbench.build_db --pageviews data/raw/pageviews_<timestamp>.csv

Writes:
    data/workbench.duckdb
    outputs/validation/checks.csv, coverage.csv, official_totals.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from workbench import db, validate
from workbench.sources import openhalalan

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = {"openhalalan": openhalalan}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, help="results file to load")
    parser.add_argument("--adapter", choices=sorted(ADAPTERS), default="openhalalan")
    parser.add_argument("--source-id", help="default: <adapter>:<file name without extensions>")
    parser.add_argument("--check-only", action="store_true",
                        help="skip loading; re-run the checks on what is already loaded")
    parser.add_argument("--pageviews", type=Path, help="pageviews file to load (then stop)")
    parser.add_argument("--db", type=Path, default=db.DEFAULT_DB)
    parser.add_argument("--scope", type=Path, default=ROOT / "config" / "position_scope.csv")
    parser.add_argument("--official", type=Path, default=ROOT / "config" / "official_totals.csv")
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="allowed gap from official totals, in percent (default 1.0)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "validation")
    args = parser.parse_args(argv)

    con = db.connect(args.db)
    if args.pageviews:
        rows = db.load_pageviews(con, args.pageviews)
        print(f"Loaded {rows:,} pageview rows from {args.pageviews.name} into {args.db}")
        con.close()
        return 0
    db.load_position_scope(con, args.scope)

    if args.check_only:
        loaded = [r[0] for r in con.execute("SELECT source_id FROM sources").fetchall()]
        if len(loaded) != 1 and not args.source_id:
            parser.error(f"pass --source-id; loaded sources: {loaded}")
        source_id = args.source_id or loaded[0]
    else:
        if not args.file:
            parser.error("--file is required unless --check-only is given")
        adapter = ADAPTERS[args.adapter]
        source_id = args.source_id or f"{args.adapter}:{args.file.name.split('.')[0]}"
        started = time.perf_counter()
        print(f"Reading {args.file.name} with the {args.adapter} adapter ...")
        table = adapter.read(args.file)
        print(f"  {len(table):,} rows read in {time.perf_counter() - started:.0f}s")
        rows = db.load_results(con, table, source_id=source_id, adapter=args.adapter,
                               file_path=args.file, licence=adapter.LICENCE)
        print(f"  loaded {rows:,} rows into {args.db} as source_id {source_id!r}\n")

    checks = validate.structural_checks(con, source_id)
    coverage = validate.coverage_table(con, source_id)
    reference = pd.read_csv(args.official)
    totals = validate.official_totals_check(con, source_id, reference, args.tolerance)
    gate = validate.gate1(checks, totals)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checks.to_csv(args.out_dir / "checks.csv", index=False)
    coverage.to_csv(args.out_dir / "coverage.csv", index=False)
    totals.to_csv(args.out_dir / "official_totals.csv", index=False)

    pd.set_option("display.width", 180)
    pd.set_option("display.max_colwidth", 70)
    print("Checks:")
    print(checks[["severity", "check", "count", "passed", "detail"]].to_string(index=False))
    print(f"\nOfficial totals (tolerance {args.tolerance}%):")
    shown = ["year", "position", "last_name", "matched_candidate", "official_votes",
             "data_votes", "diff_pct", "status", "suggestions"]
    print(totals[shown].to_string(index=False))
    print(f"\nGATE 1: {'PASS' if gate.passed else 'NOT YET'}")
    print(f"  years matching official totals: {gate.years_matched or 'none'}")
    for reason in gate.reasons:
        print(f"  - {reason}")
    print(f"\nDetails saved in {args.out_dir}")
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
