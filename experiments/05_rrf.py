"""Dev RRF: validate every stored draft before allowing any final SQL request."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import zipfile

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from aras_text2sql.artifacts import file_hash, fingerprint
from aras_text2sql.evaluation import _inline
from aras_text2sql.examples import items_to_examples
from aras_text2sql.methods import adaptive_route
from aras_text2sql.prompts import PROMPT_VERSION, sql_prompt
from aras_text2sql.reporting import group_name
from aras_text2sql.retrieval import rrf_fewshot
from aras_text2sql.runner import session
from aras_text2sql.sql_guard import extract_sql
from pool_catalog import MATCHED_MODELS, pool_catalog

RUN = "20261209T161302Z_9340b06c"
SOURCE = ROOT / "results/01_first_run__icrl_qwen36-deterministic_qwen36" / RUN
POOLS = ("deterministic_qwen36", "icrl_qwen36")
SETTINGS = {
    "data_dir": "data/spider_1/spider_data", "split": "dev", "limit": None, "sample_seed": 42,
    "models": {"qwen36": MATCHED_MODELS["qwen36"]}, "methods": ["07_rrf"],
    "pools": {name: pool_catalog("dev")[name] for name in POOLS}, "match_pool_model": True,
    "k": 5, "rrf_c": 60, "temperature": 0.0, "max_tokens": 4096,
    "repeats": 3, "random_seeds": [42, 123, 456],
    "evaluator": "both", "suite_dir": "data/evaluators/spider_test_suite",
    "record_hardness": True, "sql_timeout": 30, "result_rows_limit": 20,
    "api_timeout": float(os.getenv("REQUEST_READ_TIMEOUT", "120")),
    "connect_timeout": float(os.getenv("REQUEST_CONNECT_TIMEOUT", "5")),
    "draft_run": RUN,
}


def read_drafts(source, s, data, cases, bundles, check_ranks=False):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    sig = manifest["signature"]
    config = sig["settings"]
    if not manifest["completed"] or sig["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Incomplete source run or incompatible prompt version")
    for key in ("split", "models", "temperature", "max_tokens", "repeats", "k"):
        if config[key] != s[key]:
            raise ValueError(f"Incompatible baseline setting: {key}")
    for name, bundle in bundles.items():
        if fingerprint(bundle) != sig["pool_sha256"][name]:
            raise ValueError(f"Pool differs from the original Dev run: {name}")
    schemas = {db: data.schema(db) for db in {case["db_id"] for case in cases}}
    expected = {case["question_id"]: case for case in cases}
    drafts = {}
    for rep in range(1, s["repeats"] + 1):
        group = group_name("qwen36", "01_zero_shot", rep)
        folder = source / "runs" / group
        with (folder / "api_calls.jsonl").open("r", encoding="utf-8-sig") as f:
            calls = {}
            for call in map(json.loads, f):
                if call["state"] == "done":
                    if call["key"] in calls:
                        raise ValueError(f"Duplicate call in {group}: {call['key']}")
                    calls[call["key"]] = call
        with (folder / "predictions.jsonl").open("r", encoding="utf-8-sig") as f:
            for row in map(json.loads, f):
                qid = row["question_id"]
                if qid not in expected:
                    continue
                case = expected[qid]
                key = qid + ":final"
                call = calls.get(key)
                prompt = sql_prompt(case["question"], schemas[case["db_id"]][0])
                if (not call or (group, key) in drafts or row["repeat"] != rep
                        or row["method"] != "01_zero_shot" or row["pool"] != "none"
                        or row["db_id"] != case["db_id"] or row["question"] != case["question"]
                        or row["model"] != s["models"]["qwen36"] or call["model"] != row["model"]
                        or call["prompt"] != prompt or row["final_prompt"] != prompt
                        or call["temperature"] != s["temperature"] or call["max_tokens"] != s["max_tokens"]
                        or not row["predicted_sql"] or row["predicted_sql"] != extract_sql(call["answer"])
                        or row["raw_answer"] != call["answer"]):
                    raise ValueError(f"Incompatible zero-shot draft: {group}/{qid}")
                drafts[group, key] = {k: call[k] for k in (
                    "answer", "prompt", "model", "temperature", "max_tokens", "duration_seconds", "usage")}
        for qid in expected:
            if (group, qid + ":final") not in drafts:
                raise ValueError(f"Missing zero-shot draft: {group}/{qid}")
    print(f"Verified {len(drafts)} zero-shot drafts from {RUN}", flush=True)
    if check_ranks:
        for name, bundle in bundles.items():
            pools = {db: items_to_examples(bundle["pools"][db]["rows"]) for db in schemas}
            for (_, key), call in drafts.items():
                case = expected[key.removesuffix(":final")]
                db = case["db_id"]
                rrf_fewshot(case["question"], pools[db], s["k"], extract_sql(call["answer"]),
                            schemas[db][1], s["rrf_c"])
            print(f"{name}: verified {len(drafts)} full rankings", flush=True)
    return drafts


def load_drafts(s, data, cases, bundles):
    if SOURCE.is_dir():
        return read_drafts(SOURCE, s, data, cases, bundles, s.get("check_ranks", False))
    archive = ROOT / "results" / (RUN + ".zip")
    if not archive.is_file():
        raise FileNotFoundError(f"Missing baseline {SOURCE} or {archive}")
    with zipfile.ZipFile(archive) as z:
        return read_drafts(zipfile.Path(z) / RUN, s, data, cases, bundles, s.get("check_ranks", False))


def scorer(suite):
    sys.path.insert(0, str(suite))
    try:
        from exec_eval import eval_exec_match
    finally:
        sys.path.pop(0)

    def score(row, local, catalog, classify):
        db = row["db_id"]
        parsed = row["draft_hardness"]
        fallback = None
        if parsed is None:
            _, fallback = adaptive_route(row["question"], row["draft_sql"])
        start = perf_counter()
        tsa = 0
        if local["status"] == "executed":
            # Use the same CLI preprocessing as the original official Spider scorer.
            tsa = eval_exec_match(str(suite / "database" / db / (db + ".sqlite")),
                                  _inline(row["predicted_sql"]).replace("value", "1"),
                                  _inline(row["gold_sql"]), False, False, False)
        return {"ex": local["local_correct"], "tsa": tsa, "tsa_seconds": perf_counter() - start,
                "gold_parse_ok": classify(row["gold_sql"], catalog) is not None,
                "draft_parse_ok": parsed is not None, "heuristic_fallback": parsed is None,
                "fallback_hardness": fallback, "effective_draft_hardness": parsed or fallback,
                "predicted_parse_ok": classify(row["predicted_sql"], catalog) is not None}
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rrf-c", type=int, default=SETTINGS["rrf_c"])
    parser.add_argument("--check", action="store_true", help="Validate drafts and rankings without model calls")
    parser.add_argument("--new", action="store_true")
    args = parser.parse_args()
    if args.rrf_c < 0:
        parser.error("--rrf-c must be nonnegative")
    s = dict(SETTINGS, limit=args.limit, rrf_c=args.rrf_c, script_sha256=file_hash(Path(__file__)))
    name = "05_rrf"
    if args.limit is not None:
        name += f"/limit_{args.limit}"
    if args.rrf_c != SETTINGS["rrf_c"]:
        name += f"/c_{args.rrf_c}"
    if args.check:
        s["check_ranks"] = True
    session(s, experiment_name=name, force_new=args.new, check_only=args.check,
            draft_loader=load_drafts, question_metrics=scorer(ROOT / s["suite_dir"]))
