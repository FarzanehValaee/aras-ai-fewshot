"""
Spider 1 reader. Gold SQL is used only by the evaluator, never in the model prompt.
"""

from pathlib import Path
import random
import re
from .artifacts import read_json

class SpiderDataset:
    def __init__(self, data_dir, split):
        if split not in {"train", "dev", "test"}:
            raise ValueError("Spider split must be train, dev or test")
        self.root = Path(data_dir).resolve()
        self.split = split
        self.questions_path = self.root / {"train":"train_spider.json","dev":"dev.json","test":"test.json"}[split]
        self.tables_path = self.root / ("test_tables.json" if split == "test" else "tables.json")
        self.db_dir = self.root / ("test_database" if split == "test" else "database")
        self.records = read_json(self.questions_path)
        self.tables = {row["db_id"]: row for row in read_json(self.tables_path)}
        if not isinstance(self.records, list) or not self.records:
            raise ValueError("Expected nonempty Spider JSON array")

    def cases(self, limit=None, seed=42):
        cases = []
        for i, row in enumerate(self.records):
            sql = row.get("query") or row.get("gold_sql")
            if not row.get("question") or not sql or not row.get("db_id"):
                raise ValueError(f"Missing annotation at row {i}")
            db = row["db_id"]
            cases.append({"question_id": f"spider_1:{self.split}:{db}:{i}", "row_index": i,
                          "db_id": db, "question": row["question"], "gold_sql": sql})
        if limit is not None:
            if not 1 <= limit <= len(cases):
                raise ValueError("limit must be between 1 and dataset size; None means all")
            cases = sorted(random.Random(seed).sample(cases, limit), key=lambda x:x["row_index"])
        return cases

    def database(self, db):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", db):
            raise ValueError(f"Invalid db_id: {db}")
        path = self.db_dir / db / (db+".sqlite")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def schema(self, db):
        entry = self.tables[db]
        names = entry["table_names_original"]
        cols = entry["column_names_original"]
        catalog = {table: [] for table in names}
        for i, col in cols:
            if i >= 0:
                catalog[names[i]].append({"name":col, "english_name":col})
        lines = ["Linked database tables:"]
        lines += [f"- {table}: {', '.join(c['name'] for c in columns)}"
                  for table, columns in catalog.items()]
        lines.append("Foreign keys:")
        for a,b in entry.get("foreign_keys", []):
            x,y = cols[a],cols[b]
            lines.append(f"{names[x[0]]}.{x[1]} = {names[y[0]]}.{y[1]}")
        return "\n".join(lines), catalog
