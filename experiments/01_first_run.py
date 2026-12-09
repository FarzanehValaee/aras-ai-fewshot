"""Evaluate all six methods on full Spider Dev with matched model and pool generators."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"experiments"))
from dotenv import load_dotenv
load_dotenv(ROOT/".env")
from aras_text2sql.runner import launch

from pool_catalog import MATCHED_MODELS, MATCHED_POOLS, pool_catalog

SPLIT = "dev"
# Comment out any model you want to skip. Each enabled model uses its own pools.
ENABLED_MODELS = (
    "sharif-rayen-qwen3.6-27b",
    "sharif-rayen-deepseek-v4-flash",
    "sharif-rayen-gemma4-31b",
    "sharif-rayen-qwen3.8-27b",
)

MODEL_LABELS = {model_id: label for label, model_id in MATCHED_MODELS.items()}
POOL_CATALOG = pool_catalog(SPLIT)

SETTINGS = {
    "data_dir": "data/spider_1/spider_data",
    "split": SPLIT,
    "limit": None,  # Entire Dev split.
    "sample_seed": 42,
    "models": {MODEL_LABELS[model_id]: model_id for model_id in ENABLED_MODELS},
    "methods": ["01_zero_shot", "02_random", "03_jaccard", "04_skeleton", "05_hybrid", "06_adaptive"],
    "pools": {
        name: POOL_CATALOG[name]
        for name in MATCHED_POOLS
        if POOL_CATALOG[name]["model"] in ENABLED_MODELS
    },
    "match_pool_model": True,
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
