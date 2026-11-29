"""Join saved predictions to the split and score them without a model."""

import os
import subprocess
from collections import defaultdict


from aras_text2sql.artifacts import atomic_bytes, fingerprint, read_json, read_jsonl
from aras_text2sql.datasets import ROOT, Dataset, valid_database_id


def prediction_files(run):
    canonical = {path.stem: path for path in sorted((run / "predictions").glob("*.jsonl"))}
    if canonical:
        return canonical
    files = {}
    for folder in sorted(run.iterdir()):
        if folder.is_dir():
            matches = sorted(folder.glob("predictions*.jsonl"))
            if len(matches) > 1:
                raise ValueError(f"Multiple predictions files under {folder}")
            if matches:
                files[folder.name] = matches[0]
    if not files:
        raise ValueError(f"No prediction files under {run}")
    return files


def read_prediction_cohort(run, manifest):
    """Validate the saved question coordinates and order without opening the split."""
    if manifest and manifest.get("completed") is False:
        raise ValueError("Run is incomplete. Resume prediction before scoring or reporting.")
    files = prediction_files(run)
    if manifest and set(files) != set(manifest["profiles"]):
        raise ValueError("Saved predictions disagree with the profiles listed in the run manifest.")
    predictions = {}
    baseline = None
    for profile, path in files.items():
        rows = read_jsonl(path)
        ids = []
        for row in rows:
            db = row.get("db_id")
            question = row.get("question")
            index = row.get("row_index")
            if not isinstance(db, str) or not isinstance(question, str) or not db or not question:
                raise ValueError(f"Malformed prediction in {path}")
            if manifest:
                qid = row.get("question_id")
                expected = f"{manifest['dataset']}:{manifest['split']}:{db}:{index}"
                if (qid != expected or type(index) is not int or index < 0
                        or not valid_database_id(db)):
                    raise ValueError(f"Invalid question ID {qid!r} in {path}")
                ids.append(qid)
            else:
                ids.append((db, question, index))
        if not ids or len(ids) != len(set(ids)) or (baseline is not None and ids != baseline):
            raise ValueError(f"Duplicate, empty, or different question cohort in {path}")
        if manifest:
            if manifest.get("question_ids", ids) != ids:
                raise ValueError(f"Ordered question IDs differ from the manifest: {path}")
            fields = manifest.get("case_fields", ("row_index", "db_id", "question"))
            cases = [{key: row[key] for key in fields} for row in rows]
            if fingerprint(cases) != manifest["question_set_sha256"]:
                raise ValueError(f"Prediction cohort differs from the manifest: {path}")
        baseline = ids
        predictions[profile] = rows
    return predictions


def dataset_for_run(run, dataset=None, split=None):
    manifest = run / "manifest.json"
    if not manifest.is_file():
        return Dataset(dataset or run.parent.parent.name, split or run.parent.name)
    saved = read_json(manifest)
    selected = Dataset(dataset or saved["dataset"], split or saved["split"],
                       evidence=saved.get("evidence", False), subset=saved.get("subset"),
                       root=saved.get("dataset_root", ROOT))
    if (selected.name, selected.split) != (saved["dataset"], saved["split"]):
        raise ValueError("Dataset or split differs from the run manifest.")
    return selected


def aligned_predictions(run, dataset):
    source = dataset.references()
    lookup = defaultdict(list)
    for qid, row in source.items():
        lookup[(row["db_id"], row["question"])].append(qid)
    aligned = {}
    baseline = None
    manifest_path = run / "manifest.json"
    legacy = not manifest_path.is_file()
    originals = read_prediction_cohort(run, {} if legacy else read_json(manifest_path))
    for profile, records in originals.items():
        ids = []
        seen = set()
        rows = []
        for row in records:
            qid = row.get("question_id")
            pair = row.get("db_id"), row.get("question")
            index = row.get("row_index")
            if legacy and "question_id" not in row:
                if index is not None:
                    qid = dataset.question_id(pair[0], index)
                else:
                    matches = lookup[pair]
                    if len(matches) != 1 and row.get("gold_sql"):
                        matches = [key for key in matches if source[key]["gold_sql"] == row["gold_sql"]]
                    if len(matches) != 1:
                        raise ValueError(f"Cannot uniquely identify legacy question {pair!r} in {profile}")
                    qid = matches[0]
            if not isinstance(qid, str):
                raise ValueError(f"Invalid question ID in {profile}: {qid!r}")
            entry = source.get(qid)
            if entry is None or pair != (entry["db_id"], entry["question"]):
                raise ValueError(f"Unknown or mismatched question ID {qid!r} in {profile}")
            if index is not None and dataset.question_id(pair[0], index) != qid:
                raise ValueError(f"Wrong row index for {qid!r} in {profile}")
            if qid in seen:
                raise ValueError(f"Duplicate question ID {qid!r} in {profile}")
            ids.append(qid)
            seen.add(qid)
            rows.append({**row, "question_id": qid})
        if not ids or (baseline is not None and ids != baseline):
            raise ValueError(f"Prediction files disagree on question IDs or order: {profile}")
        baseline = ids
        aligned[profile] = rows
    return aligned, source, {profile: fingerprint(rows) for profile, rows in originals.items()}


def predicted_sql(row):
    return str(row.get("pred_sql") or row.get("predicted_sql") or "").strip()


def prediction_counts(rows):
    return {
        "total_questions": len(rows),
        "generated_sql_count": sum(bool(predicted_sql(row)) for row in rows),
        "generation_errors": sum(not predicted_sql(row) or row.get("status") == "blocked" for row in rows),
        "inference_execution_errors": sum(
            bool(row.get("execution_failed") or row.get("status") == "error" or row.get("error_type") == "error")
            for row in rows
        ),
    }


MISSING_SQL = 'SELECT * FROM "__aras_missing_prediction__"'


def inline_sql(sql):
    from sqlparse import tokens
    from sqlparse.lexer import tokenize

    result = "".join(" " if kind in tokens.Whitespace or kind in tokens.Comment else value
                     for kind, value in tokenize(sql)).strip()
    if not result or any(char in result for char in "\r\n\t"):
        raise ValueError("Evaluation export requires one nonempty SQL statement per line.")
    return result


def run_evaluator(cmd, folder):
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOME",
               "LOCALAPPDATA", "APPDATA", "NLTK_DATA"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env["PYTHONUTF8"] = "1"
    output = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, encoding="utf-8", errors="replace")
    log = folder / "evaluator.txt"
    atomic_bytes(log, (output.stdout + output.stderr).encode())
    if output.returncode:
        raise RuntimeError(f"Evaluator failed. Check its dependencies and see {log}.")
    return output.stdout
