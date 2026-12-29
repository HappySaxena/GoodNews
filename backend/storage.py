"""SQLite-backed anonymous sessions and idempotent live events."""
from __future__ import annotations

import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class SessionStore:
    def __init__(self, path: Path, ttl_days=30, clock=time.time):
        if ttl_days <= 0:
            raise ValueError("session TTL must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = int(ttl_days * 86400)
        self.clock = clock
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
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA busy_timeout=30000")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _now(self):
        return int(self.clock())

    def cleanup_expired(self):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            count = db.execute("SELECT COUNT(*) FROM sessions WHERE expires_at <= ?", (self._now(),)).fetchone()[0]
            db.execute("DELETE FROM sessions WHERE expires_at <= ?", (self._now(),))
            return count

    def create(self, categories=()):
        now = self._now()
        token = secrets.token_urlsafe(32)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
                       (token, now, now, now+self.ttl_seconds, json.dumps(list(categories))))
        return self.get(token)

    def get(self, token):
        if not token:
            return None
        with self._connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=? AND expires_at>?", (token, self._now())).fetchone()
            return dict(row) if row else None

    def resolve(self, token, *, create_missing=True, touch=True):
        now = self._now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM sessions WHERE id=?", (token,)).fetchone() if token else None
            if row and row["expires_at"] > now:
                result = dict(row)
                if touch:
                    db.execute("UPDATE sessions SET last_activity_at=?, expires_at=? WHERE id=?",
                               (now, now+self.ttl_seconds, token))
                    result["last_activity_at"] = now
                    result["expires_at"] = now+self.ttl_seconds
                return (result, False)
            if row:
                db.execute("DELETE FROM sessions WHERE id=?", (token,))
        return (self.create(), True) if create_missing else (None, False)

    def history(self, token):
        with self._connect() as db:
            rows = db.execute("SELECT article_id, clicked_at FROM click_history WHERE session_id=? ORDER BY clicked_at, rowid",
                              (token,)).fetchall()
            return [dict(row) for row in rows]

    def record_impression(self, token, impression_id, article_ids):
        if len(article_ids) != len(set(article_ids)):
            raise ValueError("duplicate returned article")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sessions WHERE id=? AND expires_at>?", (token, self._now())).fetchone():
                raise PermissionError("session expired")
            db.execute("INSERT INTO impressions VALUES (?, ?, ?)", (impression_id, token, self._now()))
            db.executemany("INSERT INTO impression_articles VALUES (?, ?, ?)",
                           [(impression_id, nid, i+1) for i, nid in enumerate(article_ids)])

    def record_event(self, token, event_id, impression_id, article_id, event_type):
        if event_type not in ("exposure", "click"):
            raise ValueError("invalid event type")
        now = self._now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sessions WHERE id=? AND expires_at>?", (token, now)).fetchone():
                raise PermissionError("session missing or expired")
            belongs = db.execute("SELECT 1 FROM impressions i JOIN impression_articles a ON a.impression_id=i.id "
                                 "WHERE i.id=? AND i.session_id=? AND a.article_id=?",
                                 (impression_id, token, article_id)).fetchone()
            if not belongs:
                raise PermissionError("article was not returned to this session in this impression")
            existing = db.execute("SELECT session_id, impression_id, article_id, event_type FROM events WHERE event_id=?", (event_id,)).fetchone()
            if existing:
                if tuple(existing[key] for key in ("session_id", "impression_id", "article_id", "event_type")) != (token, impression_id, article_id, event_type):
                    raise ValueError("event ID is already bound to another payload")
                return "duplicate"
            already = db.execute("SELECT 1 FROM events WHERE session_id=? AND impression_id=? AND article_id=? AND event_type=?",
                                 (token, impression_id, article_id, event_type)).fetchone()
            if already:
                return "duplicate"
            db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)",
                       (event_id, token, impression_id, article_id, event_type, now))
            if event_type == "click":
                db.execute("INSERT INTO click_history VALUES (?, ?, ?) ON CONFLICT(session_id, article_id) "
                           "DO UPDATE SET clicked_at=excluded.clicked_at", (token, article_id, now))
            db.execute("UPDATE sessions SET last_activity_at=?, expires_at=? WHERE id=?",
                       (now, now+self.ttl_seconds, token))
            return "recorded"

    def reset(self, token):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sessions WHERE id=? AND expires_at>?", (token, self._now())).fetchone():
                raise PermissionError("session expired")
            db.execute("DELETE FROM click_history WHERE session_id=?", (token,))
            db.execute("DELETE FROM impressions WHERE session_id=?", (token,))
            db.execute("UPDATE sessions SET categories_json='[]', last_activity_at=?, expires_at=? WHERE id=?",
                       (self._now(), self._now()+self.ttl_seconds, token))

    def live_counts(self):
        with self._connect() as db:
            return {"active_sessions": db.execute("SELECT COUNT(*) FROM sessions WHERE expires_at>?", (self._now(),)).fetchone()[0],
                    "returned_impressions": db.execute("SELECT COUNT(*) FROM impressions").fetchone()[0],
                    "returned_articles": db.execute("SELECT COUNT(*) FROM impression_articles").fetchone()[0],
                    "confirmed_exposures": db.execute("SELECT COUNT(*) FROM events WHERE event_type='exposure'").fetchone()[0],
                    "confirmed_clicks": db.execute("SELECT COUNT(*) FROM events WHERE event_type='click'").fetchone()[0]}
