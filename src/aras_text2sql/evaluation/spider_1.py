"""Spider 1.0 official Test Suite inputs and subprocess adapter."""

import os
import re
import subprocess
import sys
from pathlib import Path

from aras_text2sql.artifacts import atomic_bytes
from aras_text2sql.config import ROOT
from aras_text2sql.sql_guard import validate_sql
from aras_text2sql.evaluation import predicted_sql


def _inline_sql(sql):
    from sqlparse import tokens
    from sqlparse.lexer import tokenize

    sql = "".join(" " if kind in tokens.Whitespace or kind in tokens.Comment else value
                  for kind, value in tokenize(sql)).strip()
    if not sql or any(char in sql for char in "\r\n\t"):
        raise ValueError("The Test Suite file format requires one nonempty SQL statement per line.")
    return sql


def export_test_suite(folder, rows, references):
    folder.mkdir(parents=True, exist_ok=False)
    gold, predictions, ids = [], [], []
    for row in rows:
        qid = row["question_id"]
        ref = references[qid]
        ids.append(qid)
        gold.append(f"{_inline_sql(ref['gold_sql'])}\t{ref['db_id']}")
        sql = predicted_sql(row)
        status = row.get("status") or row.get("error_type")
        # Keep failed questions in the evaluator denominator without executing blocked SQL.
        if not sql or status in {"blocked", "error", "no_sql"}:
            sql = 'SELECT * FROM "__aras_missing_prediction__"'
        elif not validate_sql(sql, dialect="sqlite")[0]:
            raise ValueError(f"Unexpected non-read-only prediction for {qid}.")
        predictions.append(_inline_sql(sql))
    for name, lines in (("gold.txt", gold), ("pred.txt", predictions), ("question_ids.txt", ids)):
        atomic_bytes(folder / name, ("\n".join(lines) + "\n").encode())


def run_test_suite(folder, rows, references, *, suite_dir=None, databases=None, python=None):
    suite_dir = Path(suite_dir or ROOT / "data" / "evaluators" / "spider_test_suite").resolve()
    databases = Path(databases or suite_dir / "database").resolve()
    script = suite_dir / "evaluation.py"
    if not script.is_file() or not (suite_dir / "exec_eval.py").is_file():
        raise FileNotFoundError(f"Install the official Spider Test Suite in {suite_dir}, or use --export-only.")
    for db_id in {references[row["question_id"]]["db_id"] for row in rows}:
        db_dir = databases / db_id
        if not (db_dir / f"{db_id}.sqlite").is_file() or len(list(db_dir.glob("*.sqlite"))) < 2:
            raise FileNotFoundError(f"Install the distilled Test Suite databases for {db_id} in {db_dir}.")
    cmd = [python or sys.executable, str(script), "--gold", str(folder / "gold.txt"),
           "--pred", str(folder / "pred.txt"), "--db", str(databases), "--etype", "exec"]
    # Give the evaluator UTF-8 decoding on Windows without exporting router credentials.
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOME",
               "LOCALAPPDATA", "APPDATA", "NLTK_DATA"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(cmd, cwd=suite_dir, env=env, capture_output=True, encoding="utf-8", errors="replace")
    log = folder / "evaluator.txt"
    atomic_bytes(log, (result.stdout + result.stderr).encode())
    if result.returncode:
        raise RuntimeError(f"Spider Test Suite failed. Check dependencies and see {log}")
    counts = re.search(r"^count\s+([\d \t]+)$", result.stdout, re.MULTILINE)
    scores = re.search(r"^execution\s+([\d. \t]+)$", result.stdout, re.MULTILINE)
    if not counts or not scores:
        raise RuntimeError(f"Could not read Spider Test Suite metrics from {log}")
    # Spider export is a single session. The last column is the overall count.
    count = int(counts[1].split()[-1])
    if count != len(rows):
        raise RuntimeError(f"Test Suite scored {count} questions, expected {len(rows)}.")
    from aras_text2sql.evaluation import prediction_counts

    return {
        **prediction_counts(rows), "evaluator": "spider_test_suite", "scored_questions": count,
        "execution_accuracy": float(scores[1].split()[-1]), "scoring_execution_errors": None,
        "source": str(suite_dir), "databases": str(databases),
    }
