"""SQLite-only inputs. The pool builder needs only the local database directory."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dev_bird"))
from common import MODELS, cfg, examples, generation, private_module, SpiderDataset
from aras_text2sql.artifacts import file_hash, fingerprint

DATA = ROOT / "data/spider2"
LITE = DATA / "repo/spider2-lite"
SPECS = {alias: dict(spec, path=f"pools/spider2_lite_{alias}.json")
         for alias, spec in cfg.pool_catalog().items()
         if alias in {"deterministic_" + m for m in MODELS}}


class SQLiteData(SpiderDataset):
    def __init__(self, root=DATA, split="dev"):
        self.root, self.split = root, split
        self.db_dir = root / "db"
        self.tables = {}
        for path in sorted(self.db_dir.glob("*.sqlite")):
            with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as conn:
                names = [r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
                cols, links = [], []
                for i, table in enumerate(names):
                    cols.extend((i, r[1]) for r in conn.execute("SELECT * FROM pragma_table_info(?)", (table,)))
                    links.extend((table, r[3], r[2], r[4]) for r in conn.execute(
                        "SELECT * FROM pragma_foreign_key_list(?)", (table,)))
                index = {(names[i].lower(), col.lower()): j for j, (i, col) in enumerate(cols)}
                keys = []
                for t, c, u, d in links:
                    if c and d:
                        a, b = index.get((t.lower(), c.lower())), index.get((u.lower(), d.lower()))
                        if a is not None and b is not None:
                            keys.append((a, b))
                self.tables[path.stem] = dict(table_names_original=names, column_names_original=cols, foreign_keys=keys)
        if len(self.tables) != 30:
            raise ValueError(f"Expected 30 extracted SQLite databases, found {len(self.tables)}")
        self.records = [dict(db_id=db) for db in self.tables]

    def database(self, db):
        if db not in self.tables:
            raise KeyError(db)
        return self.db_dir / (db + ".sqlite")
