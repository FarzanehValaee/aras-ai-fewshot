"""Paper experiment settings. The pool catalog is shared, no previous runs are read."""
import argparse
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
load_dotenv(ROOT / ".env")
from pool_catalog import MATCHED_MODELS, pool_catalog

OUTPUT = ROOT / "results_final/01_full_run"
MODEL_ORDER = ["qwen36", "qwen38", "deepseek", "gemma4"]
POOL_ORDER = ["deterministic", "icrl"]
DEFAULTS = dict(models=MODEL_ORDER, pools=POOL_ORDER, pool_model=None, split="dev",
                repeats=3, seeds=[42, 123, 456], limit=None)
FIXED = dict(dataset="Spider 1.0", data_dir="data/spider_1/spider_data",
             suite_dir="data/evaluators/spider_test_suite", evaluator="EX + official TSA",
             sample_seed=42, k=5, temperature=0.0, max_tokens=4096,
             sql_timeout=30, result_rows_limit=20,
             api_timeout=float(os.getenv("REQUEST_READ_TIMEOUT", "120")),
             connect_timeout=float(os.getenv("REQUEST_CONNECT_TIMEOUT", "5")))
METHODS = {
    "01_zero_shot": "Zero-Shot",
    "02_random": "Random Few-Shot",
    "03_jaccard": "Jaccard",
    "04_skeleton": "Skeleton",
    "05_joint_qs": "Joint Q+S",
    "06_dar": "Difficulty-Aware Routing",
}
ZERO, RANDOM, JACCARD, SKELETON, JOINT, DAR = METHODS
ROUTES = {"easy": ZERO, "medium": SKELETON, "hard": JOINT, "extra": JACCARD}
EXCLUDE = {
    "spider_1:train:assets_maintenance:3153": "no such table: Ref_Company_Types",
    "spider_1:train:document_management:4513": "ORDER BY clause should come after INTERSECT not before",
    "spider_1:train:document_management:4514": "ORDER BY clause should come after INTERSECT not before",
}


def arguments(argv=None):
    p = argparse.ArgumentParser(description="Spider paper run with five generators and offline DAR")
    p.add_argument("--model", "--models", dest="models", nargs="+", choices=MODEL_ORDER)
    p.add_argument("--pool", "--pools", dest="pools", nargs="+", choices=POOL_ORDER)
    p.add_argument("--pool-model", choices=MATCHED_MODELS)
    p.add_argument("--split", choices=("train", "dev", "test"))
    p.add_argument("--repeats", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--check", action="store_true", help="Validate inputs without opening an API client")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--new", action="store_true", help="Force a separate run")
    mode.add_argument("--resume", nargs="?", const="latest", metavar="RUN_ID",
                      help="Continue a specified run or the latest unfinished one")
    return p.parse_args(argv)


def settings(args, previous=None):
    opts = DEFAULTS.copy()
    if previous:
        opts.update({k: previous[k] for k in DEFAULTS})
    opts.update({k: getattr(args, k) for k in DEFAULTS if getattr(args, k) is not None})
    n = opts["repeats"]
    seeds = opts["seeds"][:n]
    if n < 1 or len(set(seeds)) != n or (args.seeds and len(args.seeds) != n):
        raise ValueError("Provide one distinct --seeds value per repeat")
    opts["seeds"] = seeds
    for key, order in (("models", MODEL_ORDER), ("pools", POOL_ORDER)):
        if len(set(opts[key])) != len(opts[key]):
            raise ValueError(f"Duplicate {key}")
        opts[key] = [label for label in order if label in opts[key]]
    if opts["pool_model"] and len(opts["models"]) != 1:
        raise ValueError("--pool-model requires one explicit model")
    catalog = pool_catalog(opts["split"])
    plans = []
    for model in opts["models"]:
        for kind in opts["pools"]:
            alias = kind + "_" + (opts["pool_model"] or model)
            plans.append(dict(model=model, model_id=MATCHED_MODELS[model], pool_kind=kind,
                              pool_alias=alias, pool_spec=catalog[alias]))
    return dict(**FIXED, **opts, plans=plans, methods=METHODS, routes=ROUTES)
