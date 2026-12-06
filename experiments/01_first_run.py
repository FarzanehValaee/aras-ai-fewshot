"""Evaluate all six methods with the configured model and pools."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"experiments"))
from dotenv import load_dotenv
load_dotenv(ROOT/".env")
from aras_text2sql.runner import launch

from pool_catalog import QWEN, pool_catalog

SPLIT = "dev"
# The default run uses both pools. Use --pool to select a subset.
EVALUATION_POOLS = ("icrl_qwen", "deterministic_qwen")
POOL_CATALOG = pool_catalog(SPLIT)

SETTINGS = {
    "data_dir": "data/spider_1/spider_data",
    "split": SPLIT,
    "limit": 10,  # None = entire split
    "sample_seed": 42,
    "models": {"qwen": QWEN},
    "methods": ["01_zero_shot", "02_random", "03_jaccard", "04_skeleton", "05_hybrid", "06_adaptive"],
    "pools": {name: POOL_CATALOG[name] for name in EVALUATION_POOLS},
    "k": 5,
    "temperature": 0.0,
    "max_tokens": 4096,
    "repeats": 3,
    "random_seeds": [42, 123, 456],
    "evaluator": "both",
    "suite_dir": "data/evaluators/spider_test_suite",
    "sql_timeout": 30,
    "result_rows_limit": 20,
    "evaluator_timeout": 7200,
    "api_timeout": float(os.getenv("REQUEST_READ_TIMEOUT", "120")),
    "connect_timeout": float(os.getenv("REQUEST_CONNECT_TIMEOUT", "5")),
    # Full schema, same final prompt, no planner or SQL repair.
}

if __name__ == "__main__":
    launch(SETTINGS, Path(__file__).stem)
