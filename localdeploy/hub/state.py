"""The hub's runtime state in SQLite: what is running (PID, port, last use), what was measured
(footprints, load times, speeds), and an event log. Configuration stays in config.json."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional

from . import paths

_LOCK = threading.RLock()
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    dep_id TEXT PRIMARY KEY, engine TEXT, pid INTEGER, port INTEGER, base_url TEXT,
    started_at REAL, ready_at REAL, last_used REAL, status TEXT, settings_hash TEXT,
    vram_mb INTEGER, ram_mb INTEGER, log_path TEXT, extra TEXT
);
CREATE TABLE IF NOT EXISTS measurements (
    id INTEGER PRIMARY KEY AUTOINCREMENT, dep_id TEXT, settings_hash TEXT, kind TEXT,
    value REAL, at REAL, extra TEXT
);
CREATE INDEX IF NOT EXISTS idx_meas ON measurements(dep_id, settings_hash, kind);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, kind TEXT, dep_id TEXT, message TEXT
);
CREATE TABLE IF NOT EXISTS model_headers (path TEXT PRIMARY KEY, stamp TEXT, summary TEXT);
CREATE TABLE IF NOT EXISTS questions (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, content TEXT, expect TEXT, at REAL);
CREATE TABLE IF NOT EXISTS trials (name TEXT PRIMARY KEY, trial TEXT);
"""


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    with _LOCK:
        conn = sqlite3.connect(str(paths.state_db()), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript(_SCHEMA)
            yield conn
            conn.commit()
        finally:
            conn.close()


def _row(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    out = dict(row)
    if out.get("extra"):
        try:
            out["extra"] = json.loads(out["extra"])
        except ValueError:
            pass
    return out


# --- model file headers ---------------------------------------------------------------------------

def model_header(path: str, stamp: str) -> Optional[Dict[str, Any]]:
    """The summary saved for this file, unless the file (its ``stamp``) has changed since."""
    with _db() as conn:
        row = conn.execute("SELECT summary FROM model_headers WHERE path=? AND stamp=?", (path, stamp)).fetchone()
    return json.loads(row["summary"]) if row else None


def save_model_header(path: str, stamp: str, summary: Dict[str, Any]) -> None:
    with _db() as conn:
        conn.execute("INSERT OR REPLACE INTO model_headers VALUES (?,?,?)", (path, stamp, json.dumps(summary)))


# --- the questions a model is judged by, and the last comparison for each name -----------------------

def questions(name: str) -> List[Dict[str, Any]]:
    with _db() as conn:
        rows = conn.execute("SELECT * FROM questions WHERE name=? ORDER BY id", (name,)).fetchall()
    return [{**dict(row), "content": json.loads(row["content"])} for row in rows]


def add_question(name: str, content: Any, expect: Optional[str]) -> int:
    with _db() as conn:
        done = conn.execute("INSERT INTO questions (name, content, expect, at) VALUES (?,?,?,?)", (name, json.dumps(content), expect, time.time()))
        return int(done.lastrowid or 0)


def delete_question(question_id: int) -> bool:
    with _db() as conn:
        return conn.execute("DELETE FROM questions WHERE id=?", (question_id,)).rowcount > 0


def trial(name: str) -> Optional[Dict[str, Any]]:
    with _db() as conn:
        row = conn.execute("SELECT trial FROM trials WHERE name=?", (name,)).fetchone()
    return json.loads(row["trial"]) if row else None


def save_trial(name: str, value: Dict[str, Any]) -> None:
    with _db() as conn:
        conn.execute("INSERT OR REPLACE INTO trials VALUES (?,?)", (name, json.dumps(value)))


def change_trial(name: str, change: Callable[[Dict[str, Any]], None]) -> Optional[Dict[str, Any]]:
    """Read, change and write a name's trial in one step, so two answers given at once are both kept."""
    with _LOCK:
        value = trial(name)
        if value is not None:
            change(value)
            save_trial(name, value)
        return value


# --- runs ----------------------------------------------------------------------------------------

def get_run(dep_id: str) -> Optional[Dict[str, Any]]:
    with _db() as conn:
        return _row(conn.execute("SELECT * FROM runs WHERE dep_id=?", (dep_id,)).fetchone())


def all_runs() -> List[Dict[str, Any]]:
    with _db() as conn:
        return [r for r in (_row(x) for x in conn.execute("SELECT * FROM runs ORDER BY started_at")) if r]


def save_run(dep_id: str, **fields: Any) -> Dict[str, Any]:
    current = get_run(dep_id) or {"dep_id": dep_id}
    current.update(fields)
    if isinstance(current.get("extra"), (dict, list)):
        current["extra"] = json.dumps(current["extra"])
    cols = ["dep_id", "engine", "pid", "port", "base_url", "started_at", "ready_at", "last_used", "status",
            "settings_hash", "vram_mb", "ram_mb", "log_path", "extra"]
    values = [current.get(c) for c in cols]
    with _db() as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO runs ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})", values
        )
    return get_run(dep_id) or {}


def delete_run(dep_id: str) -> None:
    with _db() as conn:
        conn.execute("DELETE FROM runs WHERE dep_id=?", (dep_id,))


def touch(dep_id: str) -> None:
    with _db() as conn:
        conn.execute("UPDATE runs SET last_used=? WHERE dep_id=?", (time.time(), dep_id))


# --- measurements -----------------------------------------------------------------------------------

def record(dep_id: str, settings_hash: str, kind: str, value: float, extra: Optional[Dict[str, Any]] = None) -> None:
    with _db() as conn:
        conn.execute(
            "INSERT INTO measurements (dep_id, settings_hash, kind, value, at, extra) VALUES (?,?,?,?,?,?)",
            (dep_id, settings_hash, kind, float(value), time.time(), json.dumps(extra) if extra else None),
        )


def latest(dep_id: str, kind: str, settings_hash: Optional[str] = None) -> Optional[Dict[str, Any]]:
    query = "SELECT * FROM measurements WHERE dep_id=? AND kind=?"
    args: List[Any] = [dep_id, kind]
    if settings_hash:
        query += " AND settings_hash=?"
        args.append(settings_hash)
    with _db() as conn:
        return _row(conn.execute(query + " ORDER BY at DESC, id DESC LIMIT 1", args).fetchone())


def count(dep_id: str, kind: str, since: float) -> int:
    with _db() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM measurements WHERE dep_id=? AND kind=? AND at>=?", (dep_id, kind, since)).fetchone()[0])


def measurements(dep_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    with _db() as conn:
        if dep_id:
            rows = conn.execute("SELECT * FROM measurements WHERE dep_id=? ORDER BY at DESC LIMIT ?", (dep_id, limit))
        else:
            rows = conn.execute("SELECT * FROM measurements ORDER BY at DESC LIMIT ?", (limit,))
        return [r for r in (_row(x) for x in rows) if r]


# --- events -------------------------------------------------------------------------------------

def event(kind: str, message: str, dep_id: Optional[str] = None) -> None:
    with _db() as conn:
        conn.execute("INSERT INTO events (at, kind, dep_id, message) VALUES (?,?,?,?)", (time.time(), kind, dep_id, message[:2000]))
        conn.execute("DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 1000)")


def events(limit: int = 100) -> List[Dict[str, Any]]:
    with _db() as conn:
        return [r for r in (_row(x) for x in conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))) if r]
