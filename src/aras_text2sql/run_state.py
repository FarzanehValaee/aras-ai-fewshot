"""Per-job SQLite checkpoints and a single writer lock for each run."""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def run_lock(folder: Path):
    with (folder / ".writer.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process is writing this run.") from exc
        yield


class RunState:
    def __init__(self, folder, signature=None):
        self.path = folder / "state.sqlite3"
        with closing(sqlite3.connect(self.path, autocommit=True)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                stage TEXT, name TEXT, item TEXT, status TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (stage, name, item))""")
            stored = db.execute("SELECT value FROM metadata WHERE key = 'signature'").fetchone()
            if stored and signature is not None:
                previous = json.loads(stored[0])
                differences = [key for key in sorted(signature.keys() | previous.keys())
                               if signature.get(key) != previous.get(key)]
                if differences:
                    raise ValueError("Resume settings changed: " + ", ".join(differences) + ". Start a new run.")
            elif not stored and signature is not None:
                db.execute("INSERT INTO metadata VALUES ('signature', ?)", (json.dumps(signature),))

    def get(self, stage, name, item):
        with closing(sqlite3.connect(self.path, autocommit=True)) as db:
            row = db.execute(
                "SELECT status, payload FROM jobs WHERE stage = ? AND name = ? AND item = ?",
                (stage, name, item),
            ).fetchone()
        return (row[0], json.loads(row[1])) if row else (None, None)

    def schedule(self, stage, items):
        """Register pending work in one transaction without resetting completed records."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(
                "INSERT OR IGNORE INTO jobs VALUES (?, ?, ?, 'pending', 'null')",
                ((stage, name, item) for name, item in items),
            )

    def save(self, stage, name, item, payload, *, status="done"):
        with closing(sqlite3.connect(self.path, autocommit=True)) as db:
            db.execute("PRAGMA synchronous = FULL")
            db.execute(
                "INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?)",
                (stage, name, item, status, json.dumps(payload, ensure_ascii=False)),
            )

    def counts(self):
        with closing(sqlite3.connect(self.path, autocommit=True)) as db:
            rows = db.execute("SELECT stage, status, COUNT(*) FROM jobs GROUP BY stage, status").fetchall()
        return {f"{stage}:{status}": count for stage, status, count in rows}
