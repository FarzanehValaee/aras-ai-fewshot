"""Benchmark question contracts. Prediction cases contain no reference SQL."""

import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from aras_text2sql.artifacts import read_json
from aras_text2sql.config import ROOT, dataset_config
from aras_text2sql.datasets import bird, spider_1, spider_2_lite


@dataclass(frozen=True)
class SplitPaths:
    questions: Path
    tables: Path
    databases: Path


def valid_database_id(db_id):
    return isinstance(db_id, str) and bool(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", db_id))


@dataclass(frozen=True)
class Dataset:
    name: str
    split: str
    evidence: bool | None = None
    subset: str | None = None
    root: Path = ROOT

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).resolve())
        if self.name not in {"spider_1", "bird", "spider_2_lite"} or self.split not in self.config["splits"]:
            raise ValueError(f"Unsupported dataset/split: {self.name}/{self.split}")
        if self.evidence is None:
            object.__setattr__(self, "evidence", self.config.get("evidence", False))
        if self.name == "spider_2_lite":
            object.__setattr__(self, "subset", self.subset or self.config["default_subset"])
            if self.subset not in spider_2_lite.SUBSETS:
                raise ValueError(f"Unknown Spider 2.0-Lite subset: {self.subset}")
        elif self.subset:
            raise ValueError("--subset is only supported for Spider 2.0-Lite.")
        if self.evidence and self.name != "bird":
            raise ValueError("--evidence is only supported for BIRD.")

    @cached_property
    def config(self):
        return dataset_config(self.name, self.root)

    @cached_property
    def paths(self):
        raw = self.config["splits"][self.split]
        return SplitPaths(*(self.root / raw[key] for key in ("questions", "tables", "databases")))

    def _records(self):
        path = self.paths.questions
        if self.name == "spider_2_lite":
            with path.open(encoding="utf-8-sig") as handle:
                return [json.loads(line) for line in handle if line.strip()]
        return spider_1.read_records(path) if self.name == "spider_1" else read_json(path)

    def question_id(self, db_id: str, index: int) -> str:
        if type(index) is not int or index < 0 or not valid_database_id(db_id):
            raise ValueError(f"Invalid question coordinates: {db_id!r}, {index!r}")
        return f"{self.name}:{self.split}:{db_id}:{index}"

    def cases(self, *, limit=None, db_id=None):
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive or None")
        cases = []
        for index, row in enumerate(self._records()):
            fields = {}
            if self.name == "bird":
                fields = bird.question_fields(row, evidence=self.evidence)
            elif self.name == "spider_2_lite":
                fields = spider_2_lite.question_fields(row)
                if self.subset != "all" and self.subset != fields["dialect"]:
                    continue
                fields["schema_resources"] = str(self.paths.tables / fields["dialect"] / fields["db_id"])
            database = fields.get("db_id") or row["db_id"]
            if db_id is None or database == db_id:
                cases.append({"row_index": index, "db_id": database, "question": row["question"], **fields})
        if not cases:
            raise ValueError(f"No matching questions in {self.paths.questions} for db_id={db_id!r}")
        return cases[:limit]

    def references(self):
        if self.name == "spider_2_lite":
            return {self.question_id(case["db_id"], case["row_index"]): case for case in self.cases()}
        return {
            self.question_id(row["db_id"], index): {
                "db_id": row["db_id"], "question": row["question"],
                "gold_sql": bird.reference_sql(row) if self.name == "bird" else spider_1.reference_sql(row),
                "ordered": spider_1.ordered(row),
                **({"source_question_id": row["question_id"], "difficulty": row.get("difficulty")}
                   if self.name == "bird" else {}),
            }
            for index, row in enumerate(self._records())
        }

    def database(self, db_id):
        if not valid_database_id(db_id):
            raise ValueError(f"Invalid database ID: {db_id!r}")
        path = self.paths.databases / db_id / f"{db_id}.sqlite"
        if self.name == "spider_2_lite":
            flat = self.paths.databases / f"{db_id}.sqlite"
            if flat.is_file():
                return flat
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def schemas(self, db_ids=None):
        if self.name == "spider_2_lite":
            from aras_text2sql.database import sqlite_metadata

            return {db_id: sqlite_metadata(self.database(db_id), db_id) for db_id in db_ids or ()}
        return {entry["db_id"]: entry for entry in read_json(self.paths.tables)}


def check(dataset, *, limit=None, evaluator=None, suite_dir=None, suite_databases=None):
    paths = dataset.paths
    output = {
        "dataset": dataset.name, "release": dataset.config["release"], "split": dataset.split,
        "subset": dataset.subset, "evidence": dataset.evidence, "questions_file": str(paths.questions),
        "schemas_present": paths.tables.exists(), "questions_present": paths.questions.is_file(),
        "question_count": 0, "missing_databases": [], "cloud_backends": [],
        "evaluator": evaluator or dataset.config["evaluator"],
    }
    if output["questions_present"]:
        cases = dataset.cases(limit=limit)
        output["question_count"] = len(cases)
        output["cloud_backends"] = sorted({case["dialect"] for case in cases if case.get("dialect", "sqlite") != "sqlite"})
        for db_id in dict.fromkeys(row["db_id"] for row in cases if row.get("dialect", "sqlite") == "sqlite"):
            try:
                dataset.database(db_id)
            except FileNotFoundError as exc:
                output["missing_databases"].append(str(exc))
    output["local_ready"] = all((output["questions_present"], output["schemas_present"],
                                 not output["missing_databases"], not output["cloud_backends"]))
    if dataset.name == "spider_1":
        suite = suite_dir or dataset.root / dataset.config["evaluator_dir"]
        output["official_evaluator_installed"] = (suite / "evaluation.py").is_file() and (suite / "exec_eval.py").is_file()
        output["distilled_database_directory_present"] = (suite_databases or suite / "database").is_dir()
    if dataset.name == "spider_2_lite":
        output["official_export_ready"] = output["questions_present"]
        suite = suite_dir or dataset.root / dataset.config["evaluator_dir"]
        output["official_evaluator_installed"] = (suite / "evaluate.py").is_file()
        output["official_gold_present"] = (suite / "gold" / "spider2lite_eval.jsonl").is_file() and (
            suite / "gold" / "exec_result"
        ).is_dir()
        output["cloud_execution_enabled"] = False
    if dataset.name == "bird":
        suite = suite_dir or dataset.root / dataset.config["evaluator_dir"]
        output["official_evaluator_installed"] = (suite / "evaluation.py").is_file()
    return output


def catalog_from_spider(entry: dict) -> tuple[dict, list[dict], dict[str, list[str]]]:
    names = list(entry.get("table_names_original") or entry.get("table_names") or [])
    catalog = {name: [] for name in names}
    schema_map = {name: [] for name in names}
    for table_idx, col_name in entry.get("column_names_original") or entry.get("column_names") or []:
        if int(table_idx) < 0:
            continue
        table = names[int(table_idx)]
        catalog[table].append({
            "name": col_name, "english_name": col_name, "persian_name": col_name,
            "sql_type": "", "unit": "", "format": "",
        })
        schema_map[table].append(str(col_name).lower())
    tables_meta = [{
        "table": table, "columns": [c["name"] for c in catalog[table]], "foreign_keys": [],
    } for table in names]
    col_lookup = [(int(idx), name) for idx, name in entry.get("column_names_original") or []]
    for src_i, dst_i in entry.get("foreign_keys") or []:
        if src_i >= len(col_lookup) or dst_i >= len(col_lookup):
            continue
        src_t, src_c = col_lookup[src_i]
        dst_t, dst_c = col_lookup[dst_i]
        if src_t >= 0 and dst_t >= 0:
            tables_meta[src_t]["foreign_keys"].append({
                "column": src_c, "references_table": names[dst_t], "references_column": dst_c,
            })
    return catalog, tables_meta, schema_map


def schema_description(catalog: dict) -> str:
    lines = ["Linked database tables:"]
    for table, cols in catalog.items():
        labels = [c.get("english_name") or c.get("name") or "" for c in cols]
        lines.append(f"- {table}: {', '.join(labels)}")
    return "\n".join(lines)
