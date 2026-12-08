"""Call the query tools from the terminal, the same way the copilot will.

Examples, from the project folder:
    uv run python -m workbench.query list-contests --year 2022
    uv run python -m workbench.query contest-results --year 2022 --position PRESIDENT
    uv run python -m workbench.query contest-results --year 2022 --position PRESIDENT --level province --top-n 2
    uv run python -m workbench.query winners-by-area --year 2022 --position GOVERNOR --level province
    uv run python -m workbench.query candidate-history --last-name ROBREDO
    uv run python -m workbench.query find-areas --query cebu
Add --json to see exactly what the copilot will receive.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from workbench import db
from workbench.tools import ResultsTools, ToolError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(db.DEFAULT_DB))
    parser.add_argument("--source-id")
    parser.add_argument("--json", action="store_true", help="print the tool's JSON output")
    sub = parser.add_subparsers(dest="tool", required=True)

    p = sub.add_parser("list-contests")
    p.add_argument("--year", type=int)

    for name in ("contest-results", "winners-by-area"):
        p = sub.add_parser(name)
        p.add_argument("--year", type=int, required=True)
        p.add_argument("--position", required=True)
        p.add_argument("--level", default="national" if name == "contest-results" else "province")
        p.add_argument("--region")
        p.add_argument("--province")
        if name == "contest-results":
            p.add_argument("--city")
            p.add_argument("--top-n", type=int, default=10)

    p = sub.add_parser("candidate-history")
    p.add_argument("--last-name", required=True)
    p.add_argument("--first-name")

    p = sub.add_parser("find-areas")
    p.add_argument("--query", required=True)
    p.add_argument("--year", type=int)

    args = parser.parse_args(argv)
    con = db.connect(args.db, read_only=True)
    try:
        tools = ResultsTools(con, args.source_id)
        if args.tool == "list-contests":
            result = tools.list_contests(args.year)
        elif args.tool == "contest-results":
            result = tools.contest_results(args.year, args.position, args.level, args.region,
                                           args.province, args.city, args.top_n)
        elif args.tool == "winners-by-area":
            result = tools.winners_by_area(args.year, args.position, args.level, args.region,
                                           args.province)
        elif args.tool == "candidate-history":
            result = tools.candidate_history(args.last_name, args.first_name)
        else:
            result = tools.find_areas(args.query, args.year)
    except ToolError as error:
        print(f"Tool refused: {error}", file=sys.stderr)
        return 2
    finally:
        con.close()

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
        return 0
    pd.set_option("display.width", 180)
    pd.set_option("display.max_rows", 200)
    print(result.data.to_string(index=False) if not result.data.empty else "(no rows)")
    for note in result.notes:
        print(f"note: {note}")
    for source in result.provenance:
        print(f"source: {source['source_id']} ({source['file_name']}, "
              f"sha256 {source['file_sha256'][:12]}, loaded {source['loaded_at']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
