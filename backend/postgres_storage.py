"""PostgreSQL adapter for the existing anonymous session-store contract."""
from __future__ import annotations

import time
from contextlib import contextmanager

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from backend.storage import SessionStore


class _Row(dict):
    def __getitem__(self, key):
        if isinstance(key, int):
            return tuple(self.values())[key]
        return super().__getitem__(key)


class _Cursor:
    def __init__(self, cursor):
        self.cursor = cursor

    def fetchone(self):
        row = self.cursor.fetchone()
        return _Row(row) if row is not None else None

    def fetchall(self):
        return [_Row(row) for row in self.cursor.fetchall()]


class _Connection:
    def __init__(self, connection):
        self.connection = connection

    def _sql(self, statement):
        if statement.startswith("PRAGMA "):
            return None
        if statement == "BEGIN IMMEDIATE":
            return "BEGIN"
        statement = statement.replace("?", "%s").replace("ORDER BY clicked_at, rowid", "ORDER BY clicked_at, created_seq")
        statement = statement.replace("INSERT INTO click_history VALUES", "INSERT INTO click_history (session_id, article_id, clicked_at) VALUES")
        return statement

    def execute(self, statement, params=()):
        sql = self._sql(statement)
        if sql is None:
            return None
        return _Cursor(self.connection.execute(sql, params))

    def executemany(self, statement, rows):
        with self.connection.cursor() as cursor:
            cursor.executemany(self._sql(statement), rows)

    def executescript(self, script):
        script = script.replace("article_id TEXT NOT NULL, clicked_at INTEGER NOT NULL,",
                                "article_id TEXT NOT NULL, clicked_at INTEGER NOT NULL, created_seq BIGSERIAL NOT NULL,")
        for statement in script.split(";"):
            if statement.strip():
                self.execute(statement)


class PostgresSessionStore(SessionStore):
    def __init__(self, database_url: str, ttl_days=30, clock=time.time):
        if ttl_days <= 0:
            raise ValueError("session TTL must be positive")
        self.database_url = database_url
        self.ttl_seconds = int(ttl_days * 86400)
        self.clock = clock
        self.pool = ConnectionPool(conninfo=database_url, min_size=0, max_size=4,
                                   kwargs={"row_factory": dict_row, "connect_timeout": 10})
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, created_at INTEGER NOT NULL,
                    last_activity_at INTEGER NOT NULL, expires_at INTEGER NOT NULL,
                    categories_json TEXT NOT NULL DEFAULT '[]');
                CREATE TABLE IF NOT EXISTS click_history (
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    article_id TEXT NOT NULL, clicked_at INTEGER NOT NULL,
                    PRIMARY KEY (session_id, article_id));
                CREATE TABLE IF NOT EXISTS impressions (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    created_at INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS impression_articles (
                    impression_id TEXT NOT NULL REFERENCES impressions(id) ON DELETE CASCADE,
                    article_id TEXT NOT NULL, position INTEGER NOT NULL,
                    PRIMARY KEY (impression_id, article_id));
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    impression_id TEXT NOT NULL REFERENCES impressions(id) ON DELETE CASCADE,
                    article_id TEXT NOT NULL, event_type TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    UNIQUE (session_id, impression_id, article_id, event_type));
                CREATE INDEX IF NOT EXISTS idx_sessions_expiry ON sessions(expires_at);
                CREATE INDEX IF NOT EXISTS idx_click_history_session ON click_history(session_id, clicked_at);
            """)

    @contextmanager
    def _connect(self):
        with self.pool.connection() as connection:
            yield _Connection(connection)

    def close(self):
        self.pool.close()
