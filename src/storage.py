"""One transaction per request, for either SQLite or PostgreSQL."""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import psycopg

from src.paths import ROOT


class History:
    def __init__(self):
        self.url = os.getenv("DATABASE_URL", "").strip()
        if self.url and not self.url.startswith(("postgresql://", "postgres://")):
            raise ValueError("Use a PostgreSQL URL or leave DATABASE_URL blank for SQLite")
        self.path = Path(os.getenv("SQLITE_PATH") or ROOT / "var/predictions.sqlite3")
        self.backend = "postgresql" if self.url else "sqlite"
        self.mark = "%s" if self.url else "?"

    @contextmanager
    def connection(self):
        if self.url:
            conn = psycopg.connect(self.url, connect_timeout=5)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, timeout=10)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def setup(self):
        key = "BIGSERIAL" if self.url else "INTEGER"
        with self.connection() as db:
            db.execute(f"""CREATE TABLE IF NOT EXISTS predictions (
                id {key} PRIMARY KEY, session_key TEXT NOT NULL, created_utc TEXT NOT NULL,
                model_version TEXT NOT NULL, payload TEXT NOT NULL)""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS predictions_session ON predictions(session_key,id)"
            )

    def check(self):
        with self.connection() as db:
            db.execute("SELECT 1 FROM predictions LIMIT 1")

    def append(self, session, items):
        stamp = datetime.now(timezone.utc).isoformat()
        values = [
            (session, stamp, item["version"], json.dumps(item, allow_nan=False)) for item in items
        ]
        with self.connection() as db:
            db.cursor().executemany(
                "INSERT INTO predictions(session_key,created_utc,model_version,payload)"
                + " VALUES ("
                + ",".join([self.mark] * 4)
                + ")",
                values,
            )

    def recent(self, session, limit, version=None):
        where = "session_key=" + self.mark
        params = [session]
        if version is not None:
            where += " AND model_version=" + self.mark
            params.append(version)
        query = (
            "SELECT id,created_utc,payload FROM predictions WHERE "
            + where
            + " ORDER BY id DESC LIMIT "
            + self.mark
        )
        with self.connection() as db:
            rows = db.execute(query, tuple(params + [limit])).fetchall()
        return [dict(id=i, created_utc=stamp, **json.loads(payload)) for i, stamp, payload in rows]
