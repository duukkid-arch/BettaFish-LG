"""SQLite memory for cross-run retention.

Schema change from v1: the primary key was (topic, session_id, created_at)
with second-granularity timestamps, so two runs of the same topic in the same
second collided with an IntegrityError. Rows now have a surrogate integer id,
which doubles as the run_id that claims and challenges hang off.

Existing databases migrate automatically: the old table is renamed to
reports_v0 and its rows are copied across. Nothing is deleted.
"""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("MEMORY_DB", "memory.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    session_id TEXT NOT NULL,
    report_md TEXT NOT NULL,
    summary TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_reports_topic_time
    ON reports(topic, created_at DESC);

CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    topic TEXT NOT NULL,
    aspect TEXT NOT NULL,
    claim TEXT NOT NULL,
    stance TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_claims_topic_run ON claims(topic, run_id);

CREATE TABLE IF NOT EXISTS challenges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    topic TEXT NOT NULL,
    aspect TEXT,
    target_claim TEXT NOT NULL,
    challenge TEXT,
    strength REAL NOT NULL,
    concession TEXT,
    evidence_count INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_challenges_topic_run ON challenges(topic, run_id);

CREATE TABLE IF NOT EXISTS run_usage (
    run_id INTEGER PRIMARY KEY,
    topic TEXT NOT NULL,
    total_tokens INTEGER NOT NULL,
    cost_cny REAL NOT NULL,
    detail_json TEXT
);
"""


def _normalize_topic(topic: str) -> str:
    """Exact-match key: lowercased, whitespace collapsed. Not fuzzy."""
    return " ".join(topic.lower().strip().split())


@contextmanager
def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _needs_migration(conn) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='reports'"
    ).fetchone()
    if not row:
        return False
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(reports)").fetchall()]
    return "id" not in cols


def _migrate(conn) -> None:
    conn.execute("ALTER TABLE reports RENAME TO reports_v0")
    conn.execute("DROP INDEX IF EXISTS idx_topic_normalized")
    conn.executescript(_SCHEMA)
    conn.execute(
        "INSERT INTO reports (topic, session_id, report_md, summary, created_at) "
        "SELECT topic, session_id, report_md, summary, created_at FROM reports_v0"
    )
    print("[memory] migrated legacy schema; original rows kept in reports_v0")


def init_db():
    """Idempotent — safe on every startup."""
    parent = Path(DB_PATH).parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        if _needs_migration(conn):
            _migrate(conn)
        else:
            conn.executescript(_SCHEMA)


def save_report(topic: str, session_id: str, report_md: str, summary: str = "") -> int:
    """Persist a report; returns the run_id that claims/challenges attach to."""
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO reports (topic, session_id, report_md, summary) VALUES (?, ?, ?, ?)",
            (_normalize_topic(topic), session_id, report_md, summary),
        )
        return int(cur.lastrowid)


def save_usage(run_id: int, topic: str, total_tokens: int, cost_cny: float, detail_json: str = "") -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO run_usage (run_id, topic, total_tokens, cost_cny, detail_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (run_id, _normalize_topic(topic), int(total_tokens), float(cost_cny), detail_json),
        )


def get_latest_report(topic: str, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Most recent prior report: same session first, then any session."""
    init_db()
    normalized = _normalize_topic(topic)
    cols = "id, topic, session_id, report_md, summary, created_at"
    with _connect() as conn:
        if session_id:
            row = conn.execute(
                f"SELECT {cols} FROM reports WHERE topic = ? AND session_id = ? "
                "ORDER BY id DESC LIMIT 1",
                (normalized, session_id),
            ).fetchone()
            if row:
                return dict(row)
        row = conn.execute(
            f"SELECT {cols} FROM reports WHERE topic = ? ORDER BY id DESC LIMIT 1",
            (normalized,),
        ).fetchone()
        return dict(row) if row else None


def get_report_history(topic: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Oldest-first list of the last `limit` runs. Needed for trend analysis —
    v1 could only ever answer 'last time vs this time'."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, topic, session_id, summary, created_at FROM reports "
            "WHERE topic = ? ORDER BY id DESC LIMIT ?",
            (_normalize_topic(topic), limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def list_topics() -> list:
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT topic, COUNT(*) as runs, MAX(created_at) as last_run "
            "FROM reports GROUP BY topic ORDER BY last_run DESC"
        ).fetchall()
        return [dict(r) for r in rows]


if __name__ == "__main__":
    init_db()
    print(f"DB: {DB_PATH}")
    topics = list_topics()
    if not topics:
        print("(empty)")
    for t in topics:
        print(f"  {t['topic']:30} runs={t['runs']} last={t['last_run']}")
