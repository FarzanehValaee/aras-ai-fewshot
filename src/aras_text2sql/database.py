"""Read-only SQLite sessions for inference and evaluation."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic


def execute(path, sql, *, timeout=30, on_connected=None):
    deadline = monotonic() + timeout
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as conn:
        conn.set_authorizer(lambda action, *args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        conn.set_progress_handler(lambda: int(monotonic() > deadline), 1000)
        if on_connected:
            on_connected()
        result = conn.execute(sql)
        return [column[0] for column in result.description], [list(row) for row in result]


def execute_readonly_sql(path, sql, *, timeout=30, on_connected=None):
    columns, rows = execute(path, sql, timeout=timeout, on_connected=on_connected)
    preview = json.dumps({"columns": columns, "rows": rows[:20]}, ensure_ascii=False, default=str)
    return columns, rows, preview


def sqlite_metadata(path, db_id):
    from aras_text2sql.sql_generator import schema_from_connection

    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)) as conn:
        schema = schema_from_connection(conn)
    tables = list(schema.tables)
    columns = [[-1, "*"]]
    indices = {}
    for table_index, table in enumerate(schema.tables.values()):
        for column in table.columns:
            indices[table.name, column.name] = len(columns)
            columns.append([table_index, column.name])
    return {
        "db_id": db_id, "table_names_original": tables, "column_names_original": columns,
        "foreign_keys": [[indices[fk.child, fk.child_col], indices[fk.parent, fk.parent_col]]
                         for fk in schema.foreign_keys],
    }
