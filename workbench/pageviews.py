"""Pull daily Wikipedia pageviews from the Wikimedia Analytics API.

API docs: https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/
The data is CC0. Wikimedia requires every request to carry a User-Agent header
that identifies the caller, ideally with a contact address.

Design choices, so they can be explained later:
- agent="user" keeps human traffic and drops known spiders and automated traffic.
- Days are UTC days, as the API reports them. Manila is UTC+8 and Karachi UTC+5,
  so a local evening spike can land on the next UTC day.
- A 404 is recorded as "not_found", not raised: it usually means a wrong or
  renamed title, and one bad title should not stop the whole pull.
- 429 and 5xx responses are retried with exponential backoff, honouring
  Retry-After when the server sends it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import pandas as pd
import requests

API_ROOT = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
EARLIEST_DATE = date(2015, 7, 1)  # daily per-article data starts here
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

ARTICLE_COLUMNS = ["project", "article", "country", "sub_index"]
DATA_COLUMNS = ["date", "project", "article", "country", "sub_index", "views", "pulled_at"]
STATUS_COLUMNS = [
    "project", "article", "country", "sub_index", "status", "http_status",
    "days_returned", "first_date", "last_date", "requested_start", "requested_end",
    "message",
]


def normalise_title(title: str) -> str:
    """Wikipedia titles use underscores where the page shows spaces."""
    return title.strip().replace(" ", "_")


def build_url(
    project: str,
    title: str,
    start: date,
    end: date,
    *,
    access: str = "all-access",
    agent: str = "user",
    granularity: str = "daily",
) -> str:
    # safe="" also encodes "/", so a title such as "AC/DC" stays one path segment.
    encoded = quote(normalise_title(title), safe="")
    return (
        f"{API_ROOT}/{project}/{access}/{agent}/{encoded}/"
        f"{granularity}/{start:%Y%m%d}/{end:%Y%m%d}"
    )


def parse_items(payload: dict) -> list[tuple[date, int]]:
    """Turn the API's items into (day, views) pairs. Timestamps look like 2025050100."""
    points = []
    for item in payload.get("items", []):
        day = datetime.strptime(item["timestamp"][:8], "%Y%m%d").date()
        points.append((day, int(item["views"])))
    return points


@dataclass
class FetchResult:
    project: str
    article: str
    status: str  # "ok", "not_found" or "error"
    http_status: int | None
    points: list[tuple[date, int]] = field(default_factory=list)
    message: str = ""


def _error_detail(resp) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:200]
    if isinstance(body, dict):
        return str(body.get("detail") or body.get("title") or body)[:200]
    return str(body)[:200]


def _retry_after_seconds(resp) -> float | None:
    value = resp.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def fetch_article(
    session,
    project: str,
    title: str,
    start: date,
    end: date,
    *,
    user_agent: str,
    timeout: float = 30.0,
    max_retries: int = 3,
    backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> FetchResult:
    """Fetch one article's daily views. Never raises for HTTP errors."""
    article = normalise_title(title)
    url = build_url(project, article, start, end)
    headers = {"User-Agent": user_agent, "Accept": "application/json"}

    for attempt in range(max_retries + 1):
        last_try = attempt == max_retries
        try:
            resp = session.get(url, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            if last_try:
                return FetchResult(project, article, "error", None,
                                   message=f"{type(exc).__name__}: {exc}")
            sleep(backoff * 2**attempt)
            continue

        if resp.status_code == 200:
            return FetchResult(project, article, "ok", 200, parse_items(resp.json()))
        if resp.status_code == 404:
            return FetchResult(project, article, "not_found", 404, message=_error_detail(resp))
        if resp.status_code in RETRY_STATUSES and not last_try:
            sleep(_retry_after_seconds(resp) or backoff * 2**attempt)
            continue
        return FetchResult(project, article, "error", resp.status_code,
                           message=_error_detail(resp))

    raise AssertionError("unreachable: the loop always returns")


def load_articles(path: str | Path) -> pd.DataFrame:
    """Read the article list and fail early on missing columns or duplicates."""
    articles = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ARTICLE_COLUMNS if c not in articles.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    articles["project"] = articles["project"].str.strip()
    articles["article"] = articles["article"].map(normalise_title)
    articles = articles[articles["article"] != ""]
    dupes = articles[articles.duplicated(["project", "article"], keep=False)]
    if not dupes.empty:
        raise ValueError(f"Duplicate articles in {path}: {dupes['article'].tolist()}")
    return articles.reset_index(drop=True)


def fetch_many(
    articles: pd.DataFrame,
    start: date,
    end: date,
    *,
    user_agent: str,
    session=None,
    pause: float = 0.2,
    sleep: Callable[[float], None] = time.sleep,
    pulled_at: str | None = None,
    progress: Callable[[FetchResult], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch every article. Returns (tidy daily data, one status row per article)."""
    if start < EARLIEST_DATE:
        raise ValueError(f"start {start} is before the earliest daily data ({EARLIEST_DATE})")
    if end < start:
        raise ValueError(f"end {end} is before start {start}")

    session = session or requests.Session()
    pulled_at = pulled_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data_rows: list[dict] = []
    status_rows: list[dict] = []

    for i, row in enumerate(articles.itertuples(index=False)):
        if i:
            sleep(pause)  # be polite: one request at a time, with a short gap
        result = fetch_article(session, row.project, row.article, start, end,
                               user_agent=user_agent, sleep=sleep)
        meta = {"project": row.project, "article": result.article,
                "country": row.country, "sub_index": row.sub_index}
        for day, views in result.points:
            data_rows.append({"date": day, **meta, "views": views, "pulled_at": pulled_at})

        days = [day for day, _ in result.points]
        status_rows.append({
            **meta,
            "status": result.status,
            "http_status": result.http_status,
            "days_returned": len(days),
            "first_date": min(days) if days else None,
            "last_date": max(days) if days else None,
            "requested_start": start,
            "requested_end": end,
            "message": result.message,
        })
        if progress:
            progress(result)

    return (pd.DataFrame(data_rows, columns=DATA_COLUMNS),
            pd.DataFrame(status_rows, columns=STATUS_COLUMNS))
