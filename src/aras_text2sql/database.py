"""
Read-only SQLite sessions for inference and evaluation.
"""

import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic


def execute(path, sql, *, timeout=30):
    deadline = monotonic() + timeout
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as conn:
        # Match the Spider Test Suite for legacy TEXT values with invalid UTF-8.
        conn.text_factory = lambda value: value.decode("utf-8", errors="ignore")
        conn.set_authorizer(lambda action, *args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        conn.set_progress_handler(lambda: int(monotonic() > deadline), 1000)
        result = conn.execute(sql)
        return [column[0] for column in result.description], [list(row) for row in result]
