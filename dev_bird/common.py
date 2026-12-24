"""BIRD inputs. Pool construction never opens dev.json or dev.sql."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final"))
import config as cfg
from aras_text2sql.artifacts import read_json
from aras_text2sql.dataset import SpiderDataset
from aras_text2sql.examples import items_to_examples

DATA = "data/bird/dev_20240627"
MODELS = ["qwen36", "qwen38", "deepseek", "gemma4"]
SPECS = {alias: dict(spec, path=f"pools/bird_dev_{alias}.json")
         for alias, spec in cfg.pool_catalog().items()
         if alias in {"deterministic_" + m for m in MODELS}}


def private_module(name, path):
    # Bind dataset adapters only on a private instance, leaving Spider imports untouched.
    spec = spec_from_file_location(name, ROOT / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generation():
    base = runpy.run_path(str(ROOT / "experiments/00_prepare_pools.py"))["SETTINGS"]
    return dict(base, data_dir=DATA, pools=SPECS)


class BirdSchema(SpiderDataset):
    def __init__(self, root=ROOT / DATA, split="dev"):
        self.root, self.split = root.resolve(), split
        self.tables_path = self.root / "dev_tables.json"
        self.db_dir = self.root / "dev_databases"
        self.tables = {r["db_id"]: r for r in read_json(self.tables_path)}
        dbs = {p.stem for p in self.db_dir.glob("*/*.sqlite")}
        if len(dbs) != 11 or dbs != set(self.tables):
            raise ValueError("Expected 11 matching BIRD databases and schemas")
        self.records = [dict(db_id=db) for db in sorted(dbs)]
        for db in dbs:
            self.database(db)


def examples(rows, db):
    items = items_to_examples(rows)
    if len({" ".join(e.sql.split()).casefold() for e in items if e.parsed_skeleton}) < 5:
        raise ValueError(f"{db}: fewer than five distinct usable examples")
    return items
