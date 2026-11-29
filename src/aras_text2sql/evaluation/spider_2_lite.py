"""Spider 2.0-Lite SQL submissions and official local-result evaluation."""

import csv
import re
import sqlite3
import sys
from io import StringIO
from pathlib import Path

from aras_text2sql.artifacts import atomic_bytes, file_hash
from aras_text2sql.database import execute
from aras_text2sql.datasets.spider_2_lite import dialect
from aras_text2sql.evaluation import predicted_sql, prediction_counts, run_evaluator


def export_sql(folder, rows):
    folder.mkdir(parents=True, exist_ok=False)
    seen, missing = set(), []
    for row in rows:
        instance = row["instance_id"]
        dialect(instance)
        if instance in seen:
            raise ValueError(f"Duplicate Spider 2.0-Lite instance: {instance}")
        seen.add(instance)
        sql = predicted_sql(row)
        if not sql or row.get("status") != "executed":
            missing.append(instance)
        else:
            atomic_bytes(folder / f"{instance}.sql", (sql + "\n").encode())
    return missing


def run_lite(folder, rows, dataset, suite_dir=None):
    if dataset.subset != "sqlite" or any(dialect(row["instance_id"]) != "sqlite" for row in rows):
        raise ValueError("Official execution here requires the SQLite subset.")
    suite = Path(suite_dir or dataset.root / dataset.config["evaluator_dir"]).resolve()
    script, gold = suite / "evaluate.py", suite / "gold"
    if not script.is_file() or not (gold / "spider2lite_eval.jsonl").is_file() or not (gold / "exec_result").is_dir():
        raise FileNotFoundError(f"Install the Spider 2.0-Lite evaluator and gold references in {suite}.")
    # Feed CSV results to the official comparator. All SQL execution stays in the read-only backend.
    paths = {row["db_id"]: dataset.database(row["db_id"]) for row in rows}
    results = folder / "execution_results"
    results.mkdir()
    exported = 0
    for row in rows:
        if row.get("status") != "executed" or not predicted_sql(row):
            continue
        try:
            columns, values = execute(paths[row["db_id"]], predicted_sql(row))
        except sqlite3.Error:
            continue
        buffer = StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(columns)
        writer.writerows(values)
        atomic_bytes(results / f"{row['instance_id']}.csv", buffer.getvalue().encode())
        exported += 1
    if not exported:
        raise ValueError("No SQLite results could be exported to the official evaluator.")
    stdout = run_evaluator([sys.executable, str(script), "--mode", "exec_result",
                            "--result_dir", str(results), "--gold_dir", str(gold)], folder)
    summary = re.search(r"Final score:\s*[\d.]+, Correct examples:\s*(\d+), Total examples:\s*(\d+)", stdout)
    if not summary:
        raise RuntimeError(f"The Lite evaluator did not report a subset score. See {folder / 'evaluator.txt'}.")
    correct, scored = map(int, summary.groups())
    if scored != exported:
        raise RuntimeError(f"Lite evaluator only matched {scored}/{exported} exports to the gold references.")
    return {**prediction_counts(rows), "evaluator": "spider_2_lite", "scope": "sqlite_subset",
            "scored_questions": scored, "execution_accuracy": correct / scored,
            "end_to_end_accuracy": correct / len(rows), "evaluator_sha256": file_hash(script)}
