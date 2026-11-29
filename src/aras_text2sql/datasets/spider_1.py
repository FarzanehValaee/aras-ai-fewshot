"""Read Spider 1.0 split records and their evaluation references."""

from aras_text2sql.artifacts import read_json


def read_records(path):
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a Spider question list in {path}")
    return rows


def reference_sql(row):
    return str(row["query"])


def ordered(row):
    sql = row.get("sql")
    return bool(sql.get("orderBy")) if isinstance(sql, dict) else None
