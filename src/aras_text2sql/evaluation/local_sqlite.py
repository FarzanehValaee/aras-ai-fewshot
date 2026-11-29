"""Compare result rows on the local benchmark SQLite files."""

import sqlite3
from collections import Counter


from aras_text2sql.database import execute
from aras_text2sql.evaluation import predicted_sql, prediction_counts
from aras_text2sql.evaluation.bird import results_match


def sqlite_rows_equal(actual, expected, *, ordered=False):
    left = [tuple(row) for row in actual]
    right = [tuple(row) for row in expected]
    return left == right if ordered else Counter(left) == Counter(right)


def _score_row(dataset, row, ref, timeout):
    qid = row["question_id"]
    sql = predicted_sql(row)
    result = {"question_id": qid, "score": None, "error_type": "", "error": ""}
    if not sql or row.get("status") == "blocked":
        return {**result, "error_type": "no_sql" if not sql else "blocked"}
    path = dataset.database(ref["db_id"])
    try:
        expected = execute(path, ref["gold_sql"], timeout=timeout)[1]
    except sqlite3.Error as exc:
        return {**result, "error_type": "reference_execution", "error": str(exc)}
    try:
        actual = execute(path, sql, timeout=timeout)[1]
    except sqlite3.Error as exc:
        return {**result, "error_type": "prediction_execution", "error": str(exc)}
    if dataset.name == "bird":
        return {**result, "score": int(results_match(actual, expected))}
    ordered = ref["ordered"]
    if ordered is None:
        from sqlparse import parse
        ordered = any(token.normalized == "ORDER BY"
                      for stmt in parse(ref["gold_sql"]) for token in stmt.tokens)
    return {**result, "score": int(sqlite_rows_equal(actual, expected, ordered=ordered))}


def local_sqlite(dataset, rows, references, *, timeout=30, state=None, checkpoint=""):
    details = []
    for row in rows:
        qid = row["question_id"]
        detail = state.get("score", checkpoint, qid)[1] if state else None
        if detail is None:
            detail = _score_row(dataset, row, references[qid], timeout)
            if state:
                state.save("score", checkpoint, qid, detail)
        details.append(detail)
    scored = [detail["score"] for detail in details if detail["score"] is not None]
    return details, {
        **prediction_counts(rows), "evaluator": "bird_local_sqlite" if dataset.name == "bird" else "local_sqlite",
        "scored_questions": len(scored), "execution_accuracy": sum(scored) / len(scored) if scored else None,
        "end_to_end_accuracy": sum(scored) / len(rows),
        "scoring_execution_errors": sum(row["error_type"].endswith("_execution") for row in details),
    }
