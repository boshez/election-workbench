"""Sanity checks on a pageviews pull: gaps, election spikes, and plots.

None of these prove the signal is useful. They prove the pipeline is not broken:
the data has no silent holes, and attention articles move when elections happen.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd


def longest_true_run(mask: pd.Series) -> int:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def gap_report(data: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Per article: how many days in the range have no row at all.

    Days before an article's first row are counted apart, because an article
    created mid-range (for example May_9_riots, created in 2023) is not a gap.
    """
    calendar = pd.date_range(start, end, freq="D")
    rows = []
    for (project, article), group in data.groupby(["project", "article"], sort=True):
        dated = group.assign(date=pd.to_datetime(group["date"]))
        duplicate_dates = int(dated["date"].duplicated().sum())
        series = dated.drop_duplicates("date").set_index("date")["views"].reindex(calendar)
        present = series.notna()
        first_pos = int(present.to_numpy().argmax()) if present.any() else len(calendar)
        after_first = ~present.iloc[first_pos:]
        rows.append({
            "project": project,
            "article": article,
            "first_date": series.first_valid_index().date() if present.any() else None,
            "last_date": series.last_valid_index().date() if present.any() else None,
            "days_in_range": len(calendar),
            "days_present": int(present.sum()),
            "missing_before_first": first_pos,
            "missing_after_first": int(after_first.sum()),
            "longest_gap_after_first": longest_true_run(after_first),
            "zero_view_days": int((series == 0).sum()),
            "duplicate_dates": duplicate_dates,
        })
    return pd.DataFrame(rows)


def spike_check(
    data: pd.DataFrame,
    articles: pd.DataFrame,
    events: pd.DataFrame,
    *,
    window_days: int = 7,
    baseline_days: int = 60,
) -> pd.DataFrame:
    """Peak views within +/- window_days of each election, divided by the median
    of the baseline_days before that window. A ratio well above 1 for the
    attention articles is what a working pipeline should show."""
    dated = data.assign(date=pd.to_datetime(data["date"]))
    window = pd.Timedelta(days=window_days)
    rows = []
    for event in events[events["type"] == "election"].itertuples(index=False):
        event_day = pd.Timestamp(event.date)
        for article in articles[articles["country"] == event.country].itertuples(index=False):
            series = dated[(dated["project"] == article.project)
                           & (dated["article"] == article.article)].set_index("date")["views"]
            near = series[event_day - window: event_day + window]
            base = series[event_day - window - pd.Timedelta(days=baseline_days):
                          event_day - window - pd.Timedelta(days=1)]
            enough = len(near) > 0 and len(base) >= baseline_days // 2
            median = float(base.median()) if enough else float("nan")
            peak = float(near.max()) if enough else float("nan")
            rows.append({
                "event": event.event,
                "event_date": event_day.date(),
                "country": event.country,
                "article": article.article,
                "sub_index": article.sub_index,
                "baseline_median": median,
                "peak_near_event": peak,
                "ratio": peak / median if enough and median > 0 else float("nan"),
                "note": "" if enough else "not enough data around this date",
            })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["event_date", "ratio"], ascending=[True, False],
                              na_position="last").reset_index(drop=True)


def plot_article(series: pd.Series, title: str, events: pd.DataFrame, path: Path) -> None:
    """Daily views (faint) and a 7-day mean on a log scale, with event markers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = series.sort_index()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(series.index, series.to_numpy(), lw=0.6, alpha=0.35, label="daily")
    ax.plot(series.rolling(7, min_periods=4).mean(), lw=1.4, label="7-day mean")
    ax.set_yscale("log")

    lo, hi = series.index.min(), series.index.max()
    for event in events.itertuples(index=False):
        start = pd.Timestamp(event.date)
        if not lo <= start <= hi:
            continue
        if event.type == "data_outage" and isinstance(event.end_date, str) and event.end_date:
            ax.axvspan(start, pd.Timestamp(event.end_date), color="red", alpha=0.15)
        else:
            ax.axvline(start, ls="--", lw=1, color="0.3")
        ax.text(start, 0.98, event.event, transform=ax.get_xaxis_transform(),
                rotation=90, va="top", ha="right", fontsize=7)

    ax.set_title(title)
    ax.set_ylabel("views per day (log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
