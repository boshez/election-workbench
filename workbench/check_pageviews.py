"""Check the latest pageviews pull: gaps, election spikes, and one plot per article.

Run from the project folder after a pull:
    uv run python -m workbench.check_pageviews

Writes:
    outputs/gap_report.csv
    outputs/spike_check.csv
    outputs/plots/<country>_<article>.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from workbench.checks import gap_report, plot_article, spike_check
from workbench.pageviews import load_articles

ROOT = Path(__file__).resolve().parents[1]


def latest(folder: Path, pattern: str) -> Path:
    files = sorted(folder.glob(pattern))
    if not files:
        raise SystemExit(f"No files matching {pattern} in {folder}. Run the fetch first.")
    return files[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=None,
                        help="pageviews CSV (default: the newest in data/raw)")
    parser.add_argument("--articles", type=Path, default=ROOT / "config" / "articles.csv")
    parser.add_argument("--events", type=Path, default=ROOT / "config" / "events.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args(argv)

    data_path = args.data or latest(ROOT / "data" / "raw", "pageviews_*.csv")
    status_path = data_path.with_name(data_path.name.replace("pageviews_", "fetch_status_"))
    data = pd.read_csv(data_path, parse_dates=["date"])
    articles = load_articles(args.articles)
    events = pd.read_csv(args.events, dtype=str, keep_default_na=False)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)

    print(f"Checking {data_path.name}: {len(data):,} rows, "
          f"{data['article'].nunique()} articles with data\n")

    if status_path.exists():
        status = pd.read_csv(status_path, dtype=str, keep_default_na=False)
        start = pd.Timestamp(status["requested_start"].iloc[0]).date()
        end = pd.Timestamp(status["requested_end"].iloc[0]).date()
        problems = status[status["status"] != "ok"]
        if not problems.empty:
            print("Articles with no data:")
            print(problems[["article", "status", "http_status", "message"]].to_string(index=False))
            print()
    else:
        start, end = data["date"].min().date(), data["date"].max().date()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    gaps = gap_report(data, start, end)
    gaps.to_csv(args.out_dir / "gap_report.csv", index=False)
    print(f"Gap report, {start} to {end}:")
    print(gaps[["article", "first_date", "days_present", "missing_before_first",
                "missing_after_first", "longest_gap_after_first",
                "zero_view_days", "duplicate_dates"]].to_string(index=False))

    spikes = spike_check(data, articles, events)
    spikes.to_csv(args.out_dir / "spike_check.csv", index=False)
    print("\nElection spike check (peak within 7 days / median of the 60 days before):")
    if spikes.empty:
        print("  no election falls inside the data range")
    else:
        print(spikes[["event", "article", "sub_index", "baseline_median",
                      "peak_near_event", "ratio", "note"]]
              .to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    plot_dir = args.out_dir / "plots"
    for (project, article), group in data.groupby(["project", "article"]):
        country = group["country"].iloc[0]
        series = group.set_index("date")["views"]
        plot_article(series, f"{article} ({project})", events[events["country"] == country],
                     plot_dir / f"{country}_{article}.png")
    print(f"\nPlots saved to {plot_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
