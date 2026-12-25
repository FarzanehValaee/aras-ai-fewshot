"""Run the pinned upstream SQLite and CSV evaluator functions, without cloud imports."""
import ast
from contextlib import redirect_stdout
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import pandas as pd

from lite import LITE, file_hash

EVALUATOR = LITE / "evaluation_suite/evaluate.py"
SHA = "e93624e4ffa00e51c67bdee1d9e42b534630087cb453270c0dedc0c73e618480"
GOLD = EVALUATOR.parent / "gold"
REF = GOLD / "exec_result"
RULES = GOLD / "spider2lite_eval.jsonl"


def load():
    if file_hash(EVALUATOR) != SHA:
        raise ValueError("Unrecognized Spider2-Lite evaluator")
    # Skip module-level stdout replacement, cloud SDKs and credentials.
    names = {"load_gold_csv", "resolve_gold_paths", "compare_pandas_table", "compare_multi_pandas_table",
             "evaluate_single_exec_result_instance", "get_sqlite_result", "extract_sql_query"}
    tree = ast.parse(EVALUATOR.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = dict(pd=pd, Path=Path, math=math, re=re, os=os, lru_cache=lru_cache)
    exec(compile(tree, str(EVALUATOR), "exec"), env)
    rules = {r["instance_id"]: r for r in map(json.loads, RULES.read_text().splitlines())}
    return env, rules


def evaluate(s, case, prediction, inputs):
    data, _, _, _, schemas, _, classify, (env, rules) = inputs
    db, qid = case["db_id"], case["question_id"]
    path = data.database(db)

    def connect(target):
        if target != ":memory:":
            return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        conn = sqlite3.connect(target)
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        conn.execute("PRAGMA query_only=ON")
        conn.set_progress_handler(lambda: perf_counter() - start > s["sql_timeout"], 10000)
        return conn

    env["sqlite3"] = SimpleNamespace(connect=connect)
    score = 0
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        start = perf_counter()
        ok, error = env["get_sqlite_result"](str(path), env["extract_sql_query"](prediction),
                                            tmp, qid + ".csv", instance_id=qid)
        elapsed = perf_counter() - start
        if ok:
            result = env["evaluate_single_exec_result_instance"](qid, rules, tmp, str(REF))
            score, error = result["score"], result["error_info"]
            if error == "Result Error":
                error = None
    return dict(ex=score, local_correct=score, execution_success=int(ok),
                error=error, status="error" if error else "ok", predicted_sql_execution_seconds=elapsed,
                predicted_parse_ok=classify(prediction, schemas[db][1]) is not None, gold_parse_ok=None,
                tsa=None, tsa_seconds=None, tsa_available=False)
