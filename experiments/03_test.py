"""Spider 1 Test. Use the fixed Test pool and score official TSA where available."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from aras_text2sql.artifacts import file_hash
from aras_text2sql.dataset import SpiderDataset
from aras_text2sql.evaluation import _inline, load_spider_hardness, local_score
from aras_text2sql.runner import session
from pool_catalog import MATCHED_MODELS, pool_catalog

POOL = "deterministic_qwen36"
SETTINGS = {
    "data_dir": "data/spider_1/spider_data",
    "split": "test",
    "limit": None,
    "sample_seed": 42,
    "models": {"qwen36": MATCHED_MODELS["qwen36"]},
    "methods": ["01_zero_shot", "02_random", "03_jaccard", "04_skeleton", "05_hybrid", "06_adaptive"],
    "pools": {POOL: pool_catalog("test")[POOL]},
    "match_pool_model": True,
    "k": 5,
    "temperature": 0.0,
    "max_tokens": 4096,
    "repeats": 1,
    "random_seeds": [42],
    "evaluator": "local",  # EX for every row. Additional TSA only for covered databases.
    "record_hardness": True,
    "suite_dir": "data/evaluators/spider_test_suite",
    "sql_timeout": 30,
    "result_rows_limit": 20,
    "api_timeout": float(os.getenv("REQUEST_READ_TIMEOUT", "120")),
    "connect_timeout": float(os.getenv("REQUEST_CONNECT_TIMEOUT", "5")),
}


def suite_coverage(suite, dbs):
    covered = {}
    for db in sorted(dbs):
        folder = suite / "database" / db
        files = sorted(folder.glob("*.sqlite"))
        if (folder / f"{db}.sqlite").is_file() and len(files) >= 2:
            covered[db] = {p.name: file_hash(p) for p in files}
    return covered


def question_scorer(suite, covered):
    if covered:
        sys.path.insert(0, str(suite))
        try:
            from exec_eval import eval_exec_match
        finally:
            sys.path.pop(0)

    def score(row, local, catalog, classify):
        db = row["db_id"]
        pred = row["predicted_sql"]
        parsed = row["draft_hardness"] if pred == row["draft_sql"] else classify(pred, catalog)
        result = {
            "ex": local["local_correct"],
            "gold_parse_ok": classify(row["gold_sql"], catalog) is not None,
            "draft_parse_ok": row["draft_hardness"] is not None,
            "predicted_parse_ok": parsed is not None,
            "tsa_available": db in covered, "tsa": None, "tsa_seconds": None,
        }
        if db in covered:
            start = perf_counter()
            result["tsa"] = 0
            if local["status"] == "executed":
                result["tsa"] = eval_exec_match(
                    db=str(suite / "database" / db / f"{db}.sqlite"),
                    p_str=_inline(pred), g_str=_inline(row["gold_sql"]),
                    plug_value=False, keep_distinct=False, progress_bar_for_each_datapoint=False)
            result["tsa_seconds"] = perf_counter() - start
        return result
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Random sample size (default: all Test questions)")
    parser.add_argument("--check", action="store_true", help="Check references and coverage without model calls")
    parser.add_argument("--new", action="store_true", help="Start a fresh run instead of resuming")
    args = parser.parse_args()
    s = {**SETTINGS, "limit": args.limit, "test_script_sha256": file_hash(Path(__file__))}
    data = SpiderDataset(ROOT / s["data_dir"], s["split"])
    cases = data.cases(args.limit, s["sample_seed"])
    dbs = {c["db_id"] for c in cases}
    suite = ROOT / s["suite_dir"]
    covered = s["tsa_databases"] = suite_coverage(suite, dbs)
    print(f"Test: {len(cases)} questions, {len(dbs)} DBs. Official TSA coverage: {len(covered)}/{len(dbs)} DBs.")
    if args.check:
        classify = load_spider_hardness(suite)
        for case in cases:
            db = case["db_id"]
            data.schema(db)
            classify(data.records[case["row_index"]]["sql"], None)
            local_score(data.database(db), case["gold_sql"], "", s["sql_timeout"])
        print("Gold SQL execution and annotated hardness checked.")
        if not (ROOT / s["pools"][POOL]["path"]).is_file():
            parser.error("Test pool missing. Run 00_prepare_pools.py --split test --pool deterministic_qwen36")
    name = "03_test" if args.limit is None else f"03_test__limit_{args.limit}"
    session(s, experiment_name=name, check_only=args.check, force_new=args.new,
            question_metrics=question_scorer(suite, covered))


if __name__ == "__main__":
    main()
