"""One zero-shot baseline and five pool-based methods."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"experiments"))
from dotenv import load_dotenv
load_dotenv(ROOT/".env")
from aras_text2sql.runner import launch

from pool_catalog import pool_catalog

EVALUATION_POOLS = (
    "original", "icrl_qwen", "icrl_deepseek", "deterministic_qwen", "deterministic_deepseek",
)

SPLIT = "dev"
SETTINGS = {
    "data_dir": "data/spider_1/spider_data",
    "split": SPLIT,
    "limit": 10,  # None = entire split
    "sample_seed": 42,
    "models": {
        "qwen": "rayen-qwen3.6-27b",
        "deepseek": "sharif-rayen-deepseek-v4-flash",
    },
    "methods": ["01_zero_shot", "02_random", "03_jaccard", "04_skeleton", "05_hybrid", "06_adaptive"],
    "pools": {name: spec for name, spec in pool_catalog(SPLIT).items() if name in EVALUATION_POOLS},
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
    launch(SETTINGS, Path(__file__).stem, default_pools=EVALUATION_POOLS)
