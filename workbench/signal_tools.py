"""Query tools over the attention signal: daily Wikipedia pageviews per article.

Same contract as the results tools: typed arguments checked against what is loaded,
fixed SQL with bound parameters, and a ToolResult with notes and provenance. Load the
data with `python -m workbench.build_db --pageviews data/raw/pageviews_<timestamp>.csv`.
"""

from __future__ import annotations

import difflib
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from workbench.tools import ToolError, ToolResult

ROOT = Path(__file__).resolve().parents[1]
EVENTS_PATH = ROOT / "config" / "events.csv"
PERIODS = ("day", "week", "month")


class SignalTools:
    def __init__(self, con: duckdb.DuckDBPyConnection, events_path: Path = EVENTS_PATH):
        self.con = con
        has_table = con.execute("SELECT COUNT(*) FROM information_schema.tables "
                                "WHERE table_name = 'pageviews'").fetchone()[0]
        if not has_table or not con.execute("SELECT COUNT(*) FROM pageviews").fetchone()[0]:
            raise ToolError("No signals are loaded yet. Run: python -m workbench.build_db "
                            "--pageviews data/raw/pageviews_<timestamp>.csv")
        self.events = (pd.read_csv(events_path, dtype=str, keep_default_na=False)
                       if Path(events_path).exists() else pd.DataFrame())

    def _provenance(self) -> list[dict]:
        frame = self.con.execute("SELECT file_name, file_sha256, row_count, loaded_at, licence "
                                 "FROM pageviews_meta").df()
        frame["loaded_at"] = frame["loaded_at"].astype(str)
        return frame.to_dict("records")

    def list_signals(self) -> ToolResult:
        """List the attention signals loaded: Wikipedia articles with country, sub-index and dates.

        Use it before attention to get an article's exact name.
        """
        frame = self.con.execute("""
            SELECT article, country, sub_index, MIN(date) AS first_date, MAX(date) AS last_date,
                   COUNT(*) AS days
            FROM pageviews GROUP BY ALL ORDER BY country, sub_index, article""").df()
        for column in ("first_date", "last_date"):
            frame[column] = frame[column].astype(str)
        notes = ["Pageviews measure attention, not approval: a spike can be good or bad news.",
                 "Days are UTC days, from English Wikipedia, human traffic only."]
        return ToolResult("list_signals", {}, frame, notes, self._provenance())

    def _article(self, article: str) -> str:
        wanted = article.strip().replace(" ", "_")
        names = [r[0] for r in self.con.execute("SELECT DISTINCT article FROM pageviews").fetchall()]
        for name in names:
            if name.lower() == wanted.lower():
                return name
        close = difflib.get_close_matches(wanted, names, n=5, cutoff=0.5)
        raise ToolError(f"No signal for {article!r}. Closest: {close}. Use list_signals for the list.")

    def attention(self, article: str, start: str | None = None, end: str | None = None,
                  period: str = "auto") -> ToolResult:
        """Wikipedia pageviews for one article, added up by day, week or month.

        article: the name from list_signals (spaces or underscores both work).
        start, end: YYYY-MM-DD; by default the last 12 months of data.
        period: day, week, month, or auto (picked from the length of the range).
        The notes give the peak period and any elections or data outages in the range.
        """
        name = self._article(article)
        first, last = self.con.execute("SELECT MIN(date), MAX(date) FROM pageviews WHERE article = ?",
                                       [name]).fetchone()
        try:
            end_day = date.fromisoformat(end) if end else last
            start_day = date.fromisoformat(start) if start else max(first, end_day - timedelta(days=365))
        except ValueError as error:
            raise ToolError(f"Dates must look like 2022-05-09 ({error}).") from None
        if start_day > end_day:
            raise ToolError(f"start {start_day} is after end {end_day}.")
        if period == "auto":
            span = (end_day - start_day).days
            period = "day" if span <= 62 else "week" if span <= 400 else "month"
        if period not in PERIODS:
            raise ToolError(f"period must be one of {list(PERIODS)} or auto")

        frame = self.con.execute(f"""
            SELECT date_trunc('{period}', date)::DATE AS period_start, SUM(views) AS views,
                   COUNT(*) AS days
            FROM pageviews WHERE article = ? AND date BETWEEN ? AND ?
            GROUP BY 1 ORDER BY 1""", [name, start_day, end_day]).df()
        if frame.empty:
            raise ToolError(f"No pageviews for {name} between {start_day} and {end_day}. "
                            f"Data runs from {first} to {last}.")
        frame["period_start"] = frame["period_start"].astype(str)
        frame["views"] = frame["views"].astype("int64")

        peak = frame.loc[frame["views"].idxmax()]
        notes = [f"{name}, {start_day} to {end_day}, by {period}.",
                 f"Peak {period}: starting {peak['period_start']}, with {int(peak['views']):,} views.",
                 "Pageviews measure attention, not approval: a spike can be good or bad news."]
        if (frame["days"] < frame["days"].max()).any() and period != "day":
            notes.append("The first or last period may be partial; the days column says how many "
                         "days each period holds.")
        notes += self._events(name, start_day, end_day)
        args = {"article": name, "start": str(start_day), "end": str(end_day), "period": period}
        return ToolResult("attention", args, frame, notes, self._provenance())

    def _events(self, article: str, start: date, end: date) -> list[str]:
        if self.events.empty:
            return []
        country = self.con.execute("SELECT MIN(country) FROM pageviews WHERE article = ?",
                                   [article]).fetchone()[0]
        out = []
        for event in self.events.itertuples(index=False):
            if event.country != country:
                continue
            begins = date.fromisoformat(event.date)
            ends = date.fromisoformat(event.end_date) if event.end_date else begins
            if begins <= end and ends >= start:
                when = event.date + (f" to {event.end_date}" if event.end_date else "")
                if event.type == "data_outage":
                    out.append(f"Data outage {when}: {event.event}. Views then fall for reasons "
                               "unrelated to interest.")
                else:
                    out.append(f"In this range: {event.event} on {when}.")
        return out
