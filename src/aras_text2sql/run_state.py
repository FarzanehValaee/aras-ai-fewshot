"""
Per-job SQLite checkpoints and a single writer lock for each run.
"""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from time import perf_counter


@contextmanager
def run_lock(folder: Path):
    with (folder / ".writer.lock").open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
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
        self._timers = {}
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

    @contextmanager
    def track_time(self, name, *, started=None):
        """Accumulate monotonic time only while this process is executing the scope."""
        previous = self.active_seconds(name)
        self._timers[name] = (previous, perf_counter() if started is None else started)
        try:
            yield
        finally:
            seconds = self.active_seconds(name)
            del self._timers[name]
            self.save("timing", name, "active", seconds)

    def active_seconds(self, name):
        if name in self._timers:
            previous, start = self._timers[name]
            return previous + (perf_counter() - start)
        _, seconds = self.get("timing", name, "active")
        return seconds or 0.0

    def get(self, stage, name, item):
        with closing(sqlite3.connect(self.path, autocommit=True)) as db:
            row = db.execute(
                "SELECT status, payload FROM jobs WHERE stage = ? AND name = ? AND item = ?",
                (stage, name, item),
            ).fetchone()
        return (row[0], json.loads(row[1])) if row else (None, None)


    def save(self, stage, name, item, payload, *, status="done"):
        rows = [(stage, name, item, status, json.dumps(payload, ensure_ascii=False, default=str))]
        # A hard stop can lose time after this commit, but cannot add downtime.
        for timer in self._timers:
            rows.append(("timing", timer, "active", "done", json.dumps(self.active_seconds(timer))))
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA synchronous = FULL")
            with db:
                db.executemany("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?)", rows)


    def records(self, stage, name):
        """Return all persisted jobs in a group, including their status."""
        with closing(sqlite3.connect(self.path)) as db:
            return [(item, status, json.loads(payload)) for item, status, payload in db.execute(
                "SELECT item,status,payload FROM jobs WHERE stage=? AND name=? ORDER BY item",
                (stage, name))]

    def groups(self, stage):
        with closing(sqlite3.connect(self.path)) as db:
            return [name for (name,) in db.execute(
                "SELECT DISTINCT name FROM jobs WHERE stage=? ORDER BY name", (stage,))]


def read_done(state, stage, name, item):
    status, payload = state.get(stage, name, item)
    return payload if status == "done" else None
