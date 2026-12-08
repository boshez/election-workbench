"""The log store: local files by default, a database when one is configured (SQLite here; the
same SQLAlchemy code talks to Postgres), and a fallback when the database is unreachable."""

import json

from workbench.logstore import LogStore, normalise_url


def lines(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def test_local_files_by_default(tmp_path):
    store = LogStore(None, tmp_path)
    assert store.add("answer", {"question": "q1"}) == "copilot_log.jsonl"
    store.add("feedback", {"rating": "up"})
    assert [r["question"] for r in lines(store.export("answer"))] == ["q1"]
    assert store.count("feedback") == 1 and "local files" in store.describe()


def test_database_keeps_both_kinds_apart(tmp_path):
    store = LogStore(f"sqlite:///{tmp_path / 'logs.db'}", tmp_path / "files")
    assert store.add("answer", {"question": "q1"}) == "database"
    store.add("answer", {"question": "q2"})
    store.add("feedback", {"rating": "down"})
    assert [r["question"] for r in lines(store.export("answer"))] == ["q1", "q2"]
    assert lines(store.export("feedback"))[0]["rating"] == "down"
    assert not (tmp_path / "files").exists()  # nothing fell back to files
    reopened = LogStore(f"sqlite:///{tmp_path / 'logs.db'}", tmp_path / "files")
    assert reopened.count("answer") == 2  # it survives a restart


def test_an_unreachable_database_falls_back_to_files(tmp_path, capsys):
    store = LogStore("postgresql://nobody:secret@127.0.0.1:9/none", tmp_path)
    assert store.add("feedback", {"rating": "up"}) == "feedback.jsonl"
    assert "Log database write failed" in capsys.readouterr().err
    assert store.count("feedback") == 1


def test_postgres_addresses_get_the_psycopg_driver():
    assert normalise_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalise_url("postgresql://u:p@h/db?sslmode=require") == \
        "postgresql+psycopg://u:p@h/db?sslmode=require"
    assert normalise_url("sqlite:///x.db") == "sqlite:///x.db"
