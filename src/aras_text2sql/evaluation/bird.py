"""Export aligned BIRD Dev files and invoke the release's EX evaluator."""

import os
import re
import sys
from pathlib import Path

from aras_text2sql.artifacts import atomic_bytes, file_hash, write_json
from aras_text2sql.sql_guard import validate_sql
from aras_text2sql.evaluation import MISSING_SQL, inline_sql, predicted_sql, prediction_counts, run_evaluator


def results_match(actual, expected):
    return {tuple(row) for row in actual} == {tuple(row) for row in expected}


def export_bird(folder, rows, references):
    folder.mkdir(parents=True, exist_ok=False)
    predictions, gold, difficulties, ids = {}, [], [], []
    for row in rows:
        ref = references[row["question_id"]]
        source_id = ref["source_question_id"]
        if source_id in predictions:
            raise ValueError(f"Duplicate BIRD ID {source_id}")
        sql = predicted_sql(row) if row.get("status") == "executed" else ""
        if sql and not validate_sql(sql, dialect="sqlite")[0]:
            raise ValueError(f"Unexpected non-read-only prediction for BIRD ID {source_id}.")
        predictions[source_id] = inline_sql(sql or MISSING_SQL) + "\t----- bird -----\t" + ref["db_id"]
        gold.append(inline_sql(ref["gold_sql"]) + "\t" + ref["db_id"])
        difficulties.append({"question_id": source_id, "difficulty": ref["difficulty"]})
        ids.append(row["question_id"])
    write_json(folder / "predict_dev.json", predictions)
    write_json(folder / "difficulty.json", difficulties)
    atomic_bytes(folder / "dev_gold.sql", ("\n".join(gold) + "\n").encode())
    atomic_bytes(folder / "question_ids.txt", ("\n".join(ids) + "\n").encode())


def run_bird(folder, rows, references, dataset, suite_dir=None):
    script = (Path(suite_dir or dataset.root / dataset.config["evaluator_dir"]) / "evaluation.py").resolve()
    if not script.is_file():
        raise FileNotFoundError(f"Install the matching BIRD EX evaluator at {script}, or use --export-only.")
    bands = {references[row["question_id"]]["difficulty"] for row in rows}
    if not {"simple", "moderate", "challenging"}.issubset(bands):
        raise ValueError("The upstream BIRD EX script requires all three difficulty bands. Use export-only or local scoring for this subset.")
    root = str(folder) + os.sep
    flags = ["--predicted_sql_path", root, "--ground_truth_path", root, "--data_mode", "dev",
             "--db_root_path", str(dataset.paths.databases) + os.sep,
             "--diff_json_path", str(folder / "difficulty.json")]
    stdout = run_evaluator([sys.executable, str(script), *flags], folder)
    counts = re.search(r"^count\s+([\d \t]+)$", stdout, re.MULTILINE)
    accuracy = re.search(r"^accuracy\s+([\d. \t]+)$", stdout, re.MULTILINE)
    if not counts or not accuracy or int(counts[1].split()[-1]) != len(rows):
        raise RuntimeError(f"BIRD evaluator did not report the expected cohort. See {folder / 'evaluator.txt'}.")
    return {**prediction_counts(rows), "evaluator": "bird_execution", "scored_questions": len(rows),
            "execution_accuracy": float(accuracy[1].split()[-1]) / 100, "evaluator_sha256": file_hash(script)}
