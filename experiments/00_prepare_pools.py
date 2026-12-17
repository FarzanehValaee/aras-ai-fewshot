"""Prepare immutable shared pools, once per Spider split."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"experiments"))
from dotenv import load_dotenv
load_dotenv(ROOT/".env")
from aras_text2sql.pool_cli import launch_preparation

from pool_catalog import pool_catalog, DEFAULT_POOLS

SPLIT = "dev"
SETTINGS = {
    "data_dir": "data/spider_1/spider_data",
    "split": SPLIT,
    "pools": pool_catalog(SPLIT),
    # Generator model and question mode are defined per pool in pool_catalog.py.
    "question_temperature": 0.0,
    "question_max_tokens": 4096,
    # ICRL-inspired generation: per-DB target, balanced over three bands.
    "icrl_examples_per_db": 60,
    "icrl_batch_size": 4,
    "icrl_iterations": 1,
    "icrl_max_batches_per_band": 15,
    # Deterministic SQL + natural question generation.
    "question_batch_size": 8,
    "max_per_template": 6,
    "minimum_examples": 5,
    "sql_timeout": 30,
    "api_timeout": float(os.getenv("REQUEST_READ_TIMEOUT", "120")),
    "connect_timeout": float(os.getenv("REQUEST_CONNECT_TIMEOUT", "5")),
}

if __name__ == "__main__":
    launch_preparation(SETTINGS, default_pools=DEFAULT_POOLS, catalog=pool_catalog)
