"""Pull daily pageviews for every article in config/articles.csv.

Run from the project folder:
    uv run python -m workbench.fetch_pageviews --contact you@example.com

Each run writes two new files and never overwrites an older pull:
    data/raw/pageviews_<UTC time>.csv     one row per article per day
    data/raw/fetch_status_<UTC time>.csv  one row per article: ok, not_found or error
"""

from __future__ import annotations

import argparse
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from workbench.pageviews import FetchResult, fetch_many, load_articles

ROOT = Path(__file__).resolve().parents[1]


def _parse_day(text: str) -> date:
    return datetime.strptime(text, "%Y-%m-%d").date()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--articles", type=Path, default=ROOT / "config" / "articles.csv")
    parser.add_argument("--start", type=_parse_day, default=date(2018, 1, 1),
                        help="first day, YYYY-MM-DD (default 2018-01-01)")
    parser.add_argument("--end", type=_parse_day, default=None,
                        help="last day, YYYY-MM-DD (default: yesterday, UTC)")
    parser.add_argument("--contact", default=os.environ.get("WIKIMEDIA_CONTACT"),
                        help="email or URL for the User-Agent (or set WIKIMEDIA_CONTACT)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args(argv)

    if not args.contact:
        parser.error("Wikimedia asks every client to identify itself. "
                     "Pass --contact you@example.com or set WIKIMEDIA_CONTACT.")

    now = datetime.now(timezone.utc)
    end = args.end or (now.date() - timedelta(days=1))
    articles = load_articles(args.articles)
    user_agent = (f"ElectionWorkbench/0.1 (contact: {args.contact}) "
                  f"python-requests/{requests.__version__}")

    print(f"Pulling {len(articles)} articles, {args.start} to {end} (UTC days)")

    def show(result: FetchResult) -> None:
        detail = f"{len(result.points)} days" if result.status == "ok" else result.message
        print(f"  {result.status:<9} {result.article:<40} {detail}")

    data, status = fetch_many(articles, args.start, end, user_agent=user_agent,
                              pulled_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"), progress=show)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    data_path = args.out_dir / f"pageviews_{stamp}.csv"
    status_path = args.out_dir / f"fetch_status_{stamp}.csv"
    data.to_csv(data_path, index=False)
    status.to_csv(status_path, index=False)

    counts = status["status"].value_counts().to_dict()
    print(f"\nWrote {len(data):,} rows to {data_path}")
    print(f"Wrote status to {status_path}")
    print(f"Summary: {counts}")
    if counts.get("not_found"):
        print("Check the not_found titles: open each on Wikipedia and copy the exact title "
              "from the address bar (it may have been renamed).")
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
