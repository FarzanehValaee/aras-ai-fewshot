"""Compare five selectors on a fixed random sample of Spider 1 Train."""
import argparse
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from aras_text2sql.runner import session
from pool_catalog import MATCHED_MODELS, pool_catalog

SPLIT = "train"
POOL = "deterministic_qwen36"
INVALID_INTERSECT = "ORDER BY clause should come after INTERSECT not before"
EXCLUSIONS = {
    "spider_1:train:assets_maintenance:3153": "no such table: Ref_Company_Types",
    "spider_1:train:document_management:4513": INVALID_INTERSECT,
    "spider_1:train:document_management:4514": INVALID_INTERSECT,
}
# Linux runner.py SHA-256 after -> before this Train-only exclusion patch.
COMPATIBLE_RUNNER = {
    "830696fa32841a401369a8e357acaed3b010048bf68501dbceeeb5751407d388":
    "9afbad65f8994fdcd250c376831d6668c8c6e21faf200383791b1a0320031d1a",
}
SETTINGS = {
    "data_dir": "data/spider_1/spider_data",
    "split": SPLIT,
    "limit": 1000,
    "sample_seed": 42,
    "models": {"qwen36": MATCHED_MODELS["qwen36"]},
    "methods": ["01_zero_shot", "02_random", "03_jaccard", "04_skeleton", "05_hybrid"],
    "pools": {POOL: pool_catalog(SPLIT)[POOL]},
    "match_pool_model": True,
    "k": 5,
    "temperature": 0.0,
    "max_tokens": 4096,
    "repeats": 1,
    "random_seeds": [42],
    "evaluator": "local",
    "record_hardness": True,
    "suite_dir": "data/evaluators/spider_test_suite",
    "sql_timeout": 30,
    "result_rows_limit": 20,
    "api_timeout": float(os.getenv("REQUEST_READ_TIMEOUT", "120")),
    "connect_timeout": float(os.getenv("REQUEST_CONNECT_TIMEOUT", "5")),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=SETTINGS["limit"])
    parser.add_argument("--check", action="store_true", help="Validate inputs without API calls")
    parser.add_argument("--new", action="store_true", help="Start a fresh run instead of resuming")
    args = parser.parse_args()
    name = Path(__file__).stem
    if args.limit != SETTINGS["limit"]:
        name += f"__limit_{args.limit}"
    session({**SETTINGS, "limit": args.limit}, experiment_name=name,
            check_only=args.check, force_new=args.new, exclusions=EXCLUSIONS,
            compatible_runner=COMPATIBLE_RUNNER if args.limit == 7000 else None)
