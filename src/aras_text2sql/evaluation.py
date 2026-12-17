"""
Local execution check and official Spider distilled Test Suite adapter.
"""

import os
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter
from .database import execute
from .artifacts import atomic_bytes
from .sql_guard import validate_sql
from .skeleton import _mask_literals

def ordered_sql(sql):
    # Only outer ORDER BY makes the order of final rows significant.
    masked = _mask_literals(sql)
    depth = 0
    for m in re.finditer(r"\(|\)|\bORDER\s+BY\b", masked, re.I):
        if m.group() == "(": depth += 1
        elif m.group() == ")": depth -= 1
        elif depth == 0: return True
    return False

def local_score(path, gold, predicted, timeout, result_rows_limit=20):
    start = perf_counter()
    result = {"local_correct":0, "status":"no_sql", "error":"",
              "gold_result":None, "predicted_result":None,
              "predicted_sql_execution_seconds":None}
    gold_start = perf_counter()
    try:
        gc, gr = execute(path, gold, timeout=timeout)
    except sqlite3.Error as exc:
        # Broken benchmark reference is not a model failure.
        raise RuntimeError(f"Gold SQL cannot execute: {path.name}: {exc}") from exc
    gold_seconds = perf_counter()-gold_start
    result["gold_sql_execution_seconds"] = gold_seconds
    def preview(columns, rows):
        return {"columns":columns,"row_count":len(rows),"rows_preview":rows[:result_rows_limit],"truncated":len(rows[:result_rows_limit])<len(rows)}
    result["gold_result"] = preview(gc,gr)
    ok, reason = validate_sql(predicted)
    if not ok:
        result.update(status="blocked" if predicted else "no_sql", error=reason)
    else:
        predicted_start = perf_counter()
        try:
            pc, pr = execute(path, predicted, timeout=timeout)
        except sqlite3.Error as exc:
            result.update(status="execution_error",error=str(exc))
        finally:
            result["predicted_sql_execution_seconds"] = perf_counter()-predicted_start
        if result["status"] != "execution_error":
            left,right = list(map(tuple,pr)),list(map(tuple,gr))
            correct = left == right if ordered_sql(gold) else Counter(left)==Counter(right)
            result.update(status="executed",local_correct=int(correct),
                          predicted_result=preview(pc,pr))
    result["evaluation_seconds"] = (
        perf_counter()-start-gold_seconds-(result["predicted_sql_execution_seconds"] or 0)
    )
    return result

def check_suite(suite, db_ids):
    suite = Path(suite).resolve()
    for filename in ("evaluation.py","exec_eval.py"):
        if not (suite/filename).is_file():
            raise FileNotFoundError(f"Official Spider evaluator missing: {suite/filename}")
    for db in db_ids:
        d=suite/"database"/db
        if not (d/(db+".sqlite")).is_file() or len(list(d.glob("*.sqlite")))<2:
            raise FileNotFoundError(f"Distilled Test Suite databases missing in {d}")
    return suite

def _inline(sql):
    from sqlparse import tokens
    from sqlparse.lexer import tokenize
    sql = "".join(" " if k in tokens.Whitespace or k in tokens.Comment else v
                  for k,v in tokenize(sql)).strip()
    if not sql or any(c in sql for c in "\r\n\t"):
        raise ValueError("SQL cannot be represented on a single official evaluator line")
    return sql


def load_spider_hardness(suite):
    """Load the Test Suite's Spider parser and official hardness classifier."""
    for name in ("evaluation.py", "process_sql.py", "exec_eval.py", "parse.py"):
        if not (suite/name).is_file():
            raise FileNotFoundError(f"Spider hardness evaluator missing: {suite/name}")
    spec = spec_from_file_location("_aras_spider_evaluator", suite/"evaluation.py")
    module = module_from_spec(spec)
    sibling_names = ("process_sql", "exec_eval", "parse")
    previous = {name: sys.modules.pop(name) for name in sibling_names if name in sys.modules}
    sys.path.insert(0, str(suite))
    try:
        spec.loader.exec_module(module)
        parser = sys.modules[module.get_sql.__module__]
    finally:
        sys.path.remove(str(suite))
        for name in sibling_names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)
    evaluator = module.Evaluator()

    def classify(draft, catalog):
        if isinstance(draft, dict):
            # Spider provides the parsed reference SQL in each training record.
            return evaluator.eval_hardness(draft)
        if not draft:
            return None
        schema = module.Schema({table.lower(): [col["name"].lower() for col in columns]
                                for table, columns in catalog.items()})
        try:
            tokens = parser.tokenize(_inline(draft))
            aliases = parser.get_tables_with_alias(schema.schema, tokens)
            end, sql = parser.parse_sql(tokens, 0, aliases, schema)
            if any(token != ";" for token in tokens[end:]):
                return None
            return evaluator.eval_hardness(sql)
        except (AssertionError, KeyError, IndexError, ValueError, TypeError, RecursionError):
            return None

    return classify

def official_score(folder, rows, suite, timeout):
    folder.mkdir(parents=True,exist_ok=True)
    missing = 'SELECT * FROM "__aras_missing_prediction__"'
    gold, pred, ids = [], [], []
    for row in rows:
        gold.append(_inline(row["gold_sql"])+"\t"+row["db_id"])
        candidate = row["predicted_sql"] if row["status"]=="executed" else missing
        try: pred.append(_inline(candidate))
        except ValueError: pred.append(missing)
        ids.append(row["question_id"])
    for name, lines in (("gold.txt",gold),("pred.txt",pred),("question_ids.txt",ids)):
        atomic_bytes(folder/name,("\n".join(lines)+"\n").encode())
    cmd=[sys.executable,str(suite/"evaluation.py"),"--gold",str(folder/"gold.txt"),
         "--pred",str(folder/"pred.txt"),"--db",str(suite/"database"),"--etype","exec"]
    allowed={"PATH","SYSTEMROOT","WINDIR","TEMP","TMP","USERPROFILE","HOME","LOCALAPPDATA","APPDATA","NLTK_DATA"}
    env={k:v for k,v in os.environ.items() if k.upper() in allowed}
    env["PYTHONUTF8"]="1"
    start=perf_counter()
    result=subprocess.run(cmd,cwd=suite,env=env,capture_output=True,encoding="utf-8",errors="replace",timeout=timeout)
    atomic_bytes(folder/"evaluator.txt",(result.stdout+result.stderr).encode())
    counts=re.search(r"^\s*count[ \t]+([\d \t]+)$",result.stdout,re.M)
    scores=re.search(r"^\s*execution[ \t]+([\d. \t]+)$",result.stdout,re.M)
    if result.returncode or not counts or not scores:
        raise RuntimeError(f"Official evaluator failed; see {folder/'evaluator.txt'}")
    if int(counts[1].split()[-1])!=len(rows):
        raise RuntimeError("Official evaluator denominator mismatch")
    value=float(scores[1].split()[-1])
    if not 0<=value<=1:
        raise RuntimeError("Unexpected official evaluator score scale")
    result = {"test_suite_accuracy":value,"test_suite_seconds":perf_counter()-start,
              "test_suite_scored_questions":len(rows)}
    count_values = [int(x) for x in counts[1].split()]
    score_values = [float(x) for x in scores[1].split()]
    if len(count_values)==len(score_values)==5:
        for band, n, acc in zip(("easy","medium","hard","extra"), count_values, score_values):
            result[f"test_suite_{band}_questions"] = n
            result[f"test_suite_{band}_accuracy"] = acc if n else None
    return result
