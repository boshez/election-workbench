"""Offline tests: no network. A fake session stands in for requests."""

from datetime import date

import pandas as pd
import pytest
import requests

from workbench.checks import gap_report, longest_true_run, spike_check
from workbench.pageviews import (
    build_url,
    fetch_article,
    fetch_many,
    load_articles,
    normalise_title,
    parse_items,
)

UA = "ElectionWorkbench/test (contact: test@example.com)"


class FakeResponse:
    def __init__(self, status_code, payload=None, headers=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """Returns queued responses in order and records every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "timeout": timeout})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def items(*pairs):
    return {"items": [{"timestamp": f"{d:%Y%m%d}00", "views": v} for d, v in pairs]}


def test_normalise_title():
    assert normalise_title("  Imran Khan ") == "Imran_Khan"


def test_build_url_encodes_spaces_slashes_and_brackets():
    url = build_url("en.wikipedia", "AC/DC (band)", date(2024, 1, 1), date(2024, 1, 31))
    assert url.endswith("/en.wikipedia/all-access/user/AC%2FDC_%28band%29/daily/20240101/20240131")


def test_parse_items():
    assert parse_items(items((date(2025, 5, 1), 10))) == [(date(2025, 5, 1), 10)]
    assert parse_items({}) == []


def test_fetch_ok_sends_user_agent():
    session = FakeSession([FakeResponse(200, items((date(2025, 5, 1), 7)))])
    result = fetch_article(session, "en.wikipedia", "Imran Khan", date(2025, 5, 1),
                           date(2025, 5, 1), user_agent=UA)
    assert result.status == "ok"
    assert result.article == "Imran_Khan"
    assert result.points == [(date(2025, 5, 1), 7)]
    assert session.calls[0]["headers"]["User-Agent"] == UA


def test_fetch_404_is_not_found_not_an_exception():
    session = FakeSession([FakeResponse(404, {"detail": "no data"})])
    result = fetch_article(session, "en.wikipedia", "No_Such_Page", date(2025, 1, 1),
                           date(2025, 1, 2), user_agent=UA)
    assert result.status == "not_found"
    assert result.message == "no data"


def test_fetch_retries_429_and_honours_retry_after():
    waits = []
    session = FakeSession([
        FakeResponse(429, headers={"Retry-After": "5"}),
        FakeResponse(200, items((date(2025, 1, 1), 1))),
    ])
    result = fetch_article(session, "en.wikipedia", "X", date(2025, 1, 1), date(2025, 1, 1),
                           user_agent=UA, sleep=waits.append)
    assert result.status == "ok"
    assert waits == [5.0]


def test_fetch_gives_up_after_max_retries():
    waits = []
    session = FakeSession([FakeResponse(503, text="down")] * 4)
    result = fetch_article(session, "en.wikipedia", "X", date(2025, 1, 1), date(2025, 1, 1),
                           user_agent=UA, max_retries=3, backoff=1.0, sleep=waits.append)
    assert result.status == "error"
    assert result.http_status == 503
    assert waits == [1.0, 2.0, 4.0]
    assert len(session.calls) == 4


def test_fetch_network_error_is_retried():
    session = FakeSession([requests.ConnectionError("reset"),
                           FakeResponse(200, items((date(2025, 1, 1), 3)))])
    result = fetch_article(session, "en.wikipedia", "X", date(2025, 1, 1), date(2025, 1, 1),
                           user_agent=UA, sleep=lambda s: None)
    assert result.status == "ok"


def test_fetch_many_builds_tidy_data_and_status():
    articles = pd.DataFrame({
        "project": ["en.wikipedia", "en.wikipedia"],
        "article": ["Good_Page", "Missing_Page"],
        "country": ["PK", "PH"],
        "sub_index": ["attention", "escapism"],
    })
    session = FakeSession([
        FakeResponse(200, items((date(2025, 1, 1), 5), (date(2025, 1, 2), 6))),
        FakeResponse(404, {"detail": "not found"}),
    ])
    data, status = fetch_many(articles, date(2025, 1, 1), date(2025, 1, 2), user_agent=UA,
                              session=session, sleep=lambda s: None,
                              pulled_at="2025-01-03T00:00:00Z")
    assert list(data.columns) == ["date", "project", "article", "country", "sub_index",
                                  "views", "pulled_at"]
    assert len(data) == 2
    assert data["country"].unique().tolist() == ["PK"]
    assert status.set_index("article")["status"].to_dict() == {
        "Good_Page": "ok", "Missing_Page": "not_found"}


def test_fetch_many_rejects_dates_before_2015_07_01():
    articles = pd.DataFrame(columns=["project", "article", "country", "sub_index"])
    with pytest.raises(ValueError):
        fetch_many(articles, date(2015, 6, 30), date(2015, 7, 5), user_agent=UA)


def test_load_articles_rejects_duplicates(tmp_path):
    path = tmp_path / "articles.csv"
    path.write_text("project,article,country,sub_index\n"
                    "en.wikipedia,Imran Khan,PK,attention\n"
                    "en.wikipedia,Imran_Khan,PK,attention\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_articles(path)


def test_shipped_article_list_loads():
    articles = load_articles("config/articles.csv")
    assert set(articles["country"]) == {"PH", "PK"}
    assert set(articles["sub_index"]) == {"attention", "civic_friction",
                                          "economic_stress", "escapism"}


def test_longest_true_run():
    assert longest_true_run(pd.Series([True, True, False, True, True, True])) == 3
    assert longest_true_run(pd.Series([], dtype=bool)) == 0


def test_gap_report_separates_late_start_from_real_gaps():
    days = pd.date_range("2025-01-03", "2025-01-10")
    days = days.delete([2, 3, 4])  # drop 5, 6 and 7 January
    data = pd.DataFrame({"date": days, "project": "en.wikipedia", "article": "A", "views": 1})
    report = gap_report(data, date(2025, 1, 1), date(2025, 1, 10)).iloc[0]
    assert report["missing_before_first"] == 2
    assert report["missing_after_first"] == 3
    assert report["longest_gap_after_first"] == 3
    assert report["days_present"] == 5


def test_spike_check_ratio():
    days = pd.date_range("2024-11-01", "2025-02-20")
    views = [100] * len(days)
    election = pd.Timestamp("2025-02-08")
    views[days.get_loc(election)] = 1000
    data = pd.DataFrame({"date": days, "project": "en.wikipedia", "article": "A",
                         "views": views})
    articles = pd.DataFrame({"project": ["en.wikipedia"], "article": ["A"],
                             "country": ["PK"], "sub_index": ["attention"]})
    events = pd.DataFrame({"date": ["2025-02-08"], "end_date": [""], "country": ["PK"],
                           "event": ["test election"], "type": ["election"], "source": [""]})
    result = spike_check(data, articles, events).iloc[0]
    assert result["ratio"] == pytest.approx(10.0)
