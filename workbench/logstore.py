"""Where questions, answers and feedback are kept.

On the Mac they go to JSON-lines files in data/logs/. When WORKBENCH_LOG_DB holds a
database address (a free Neon Postgres, say), they go there instead, so a hosted page
that restarts keeps them. A failed database write falls back to the local file and is
reported in the logs: a logging problem never stops an answer.

One table, workbench_log: id, kind ("answer" or "feedback"), at, record (the JSON).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

FILES = {"answer": "copilot_log.jsonl", "feedback": "feedback.jsonl"}
CONNECT_TIMEOUT = 10  # seconds; a sleeping Neon database takes a moment to wake


def normalise_url(url: str) -> str:
    """Postgres addresses as Neon and others print them, made explicit for SQLAlchemy + psycopg."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


class LogStore:
    def __init__(self, url: str | None, folder: Path):
        self.url = normalise_url(url.strip()) if url and url.strip() else None
        self.folder = Path(folder)
        self._engine = None
        self._table = None

    @property
    def remote(self) -> bool:
        return self.url is not None

    def describe(self) -> str:
        if not self.remote:
            return "local files (a hosted app loses them when it restarts)"
        from sqlalchemy.engine import make_url
        return f"database at {make_url(self.url).host or 'a local file'}"

    def _db(self):
        if self._engine is None:
            from sqlalchemy import (Column, DateTime, Integer, MetaData, String, Table, Text,
                                    create_engine)
            connect_args = {"connect_timeout": CONNECT_TIMEOUT} if self.url.startswith("postgresql") else {}
            engine = create_engine(self.url, pool_pre_ping=True, connect_args=connect_args)
            metadata = MetaData()
            table = Table("workbench_log", metadata,
                          Column("id", Integer, primary_key=True, autoincrement=True),
                          Column("kind", String(20), nullable=False, index=True),
                          Column("at", DateTime, nullable=False),
                          Column("record", Text, nullable=False))
            metadata.create_all(engine)
            self._engine, self._table = engine, table
        return self._engine, self._table

    def add(self, kind: str, record: dict) -> str:
        """Keep one record. Returns where it went: "database" or the local file's name."""
        if kind not in FILES:
            raise ValueError(f"kind must be one of {list(FILES)}")
        record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        line = json.dumps(record, ensure_ascii=False, default=str)
        if self.remote:
            try:
                engine, table = self._db()
                with engine.begin() as con:
                    con.execute(table.insert().values(
                        kind=kind, at=datetime.now(timezone.utc).replace(tzinfo=None), record=line))
                return "database"
            except Exception as error:  # noqa: BLE001  (keep it locally instead)
                print(f"Log database write failed, keeping it locally: {type(error).__name__}: "
                      f"{str(error)[:200]}", file=sys.stderr)
        path = self.folder / FILES[kind]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return path.name

    def export(self, kind: str) -> bytes:
        """Every record of one kind as JSON lines, oldest first (the database's, when there is one,
        plus anything that had to be kept locally)."""
        lines = []
        if self.remote:
            try:
                engine, table = self._db()
                with engine.connect() as con:
                    rows = con.execute(table.select().where(table.c.kind == kind).order_by(table.c.id))
                    lines = [row.record for row in rows]
            except Exception as error:  # noqa: BLE001
                print(f"Log database read failed: {type(error).__name__}", file=sys.stderr)
        path = self.folder / FILES[kind]
        if path.exists():
            lines += [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return ("\n".join(lines) + "\n").encode("utf-8") if lines else b""

    def count(self, kind: str) -> int:
        return len([line for line in self.export(kind).splitlines() if line.strip()])
