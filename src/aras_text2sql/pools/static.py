"""Read frozen demonstrations or build a provenance-labelled Spider Train pool."""

import hashlib
import json
from pathlib import Path

from ..artifacts import file_hash, fingerprint, new_run_id, write_json
from ..datasets import ROOT, Dataset, read_json
from ..run_state import RunState, run_lock


def load_frozen(path, *, snapshot=None):
    data = path.read_bytes() if snapshot is None else snapshot
    rows = json.loads(data.decode("utf-8-sig"))
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a list of demonstrations in {path}")
    return rows, data, hashlib.sha256(data).hexdigest()


def build_train_pool(dataset: Dataset, *, limit=None, output_root=ROOT / "runs", resume=None):
    if (dataset.name, dataset.split) != ("spider_1", "train"):
        raise ValueError("The labeled Train pool uses Spider 1.0 Train.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive or omitted")
    src = dataset.paths.questions
    signature = {"dataset": dataset.name, "split": dataset.split, "source_sha256": file_hash(src), "limit": limit}
    folder = Path(resume).resolve() if resume else Path(output_root).resolve() / dataset.name / dataset.split / new_run_id()
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
    if resume and not (folder / "state.sqlite3").is_file():
        raise ValueError("Resume requires a run with state.sqlite3.")
    with run_lock(folder):
        state = RunState(folder, signature)
        manifest = {**signature, "operation": "build-train-pool", "format_version": 2,
                    "dataset_root": str(dataset.root), "parameters": {"limit": limit}, "completed": False}
        write_json(folder / "manifest.json", manifest)
        _, items = state.get("pool_static", "train", "labels")
        if items is None:
            items = [
                {"id": index + 1, "db_id": row["db_id"], "user_question": row["question"],
                 "ideal_sql": row["query"], "origin": {"dataset": dataset.name, "split": "train",
                     "row_index": index, "sha256": signature["source_sha256"]}}
                for index, row in enumerate(read_json(src)[:limit])
                if row.get("query") and row.get("question")
            ]
            state.save("pool_static", "train", "labels", items)
        path = folder / "pools" / "train.json"
        write_json(path, items)
        write_json(folder / "manifest.json", {**manifest, "completed": True, "size": len(items),
                   "pool_sha256": fingerprint(items), "jobs": state.counts()})
    return folder
