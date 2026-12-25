"""Spider2-Lite SQLite only. Share Final policies, BIRD evidence handling and reports."""
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3

from lite import DATA, LITE, ROOT, SPECS, cfg, examples, SQLiteData, private_module, file_hash, fingerprint
from official import EVALUATOR, SHA, REF, RULES, evaluate, load
from aras_text2sql.evaluation import load_spider_hardness
from aras_text2sql.pool_cli import validate_variant
from aras_text2sql.prompts import sql_prompt

OUTPUT = ROOT / "results_spider2"
driver = private_module("lite_driver", "dev_bird/01_full_run.py")
reports = private_module("lite_reports", "dev_bird/bird_reports.py")
reports.GOLD = ("unavailable",)
base_runner = driver.runner
base_settings = driver.settings


def settings(args, previous=None):
    s = base_settings(args, previous)
    s.update(dataset="Spider 2.0-Lite SQLite", data_dir="data/spider2", evaluator="Official Spider2-Lite EX",
             evaluator_sha256=SHA, gold_difficulty_available=False)
    return s


def prepare(s, check=False):
    data = SQLiteData()
    data.questions_path = LITE / "spider2-lite.jsonl"
    data.tables_path = data.questions_path  # Final hashes a file; replace schema hash in identity below.
    records = [r for r in map(json.loads, data.questions_path.read_text().splitlines())
               if r["instance_id"].startswith("local")]
    if (len(records) != 135 or len({r["instance_id"] for r in records}) != 135
            or {r["db"] for r in records} != set(data.tables)):
        raise ValueError("Unexpected SQLite split or database coverage")
    if s["limit"] is not None:
        if not 1 <= s["limit"] <= len(records):
            raise ValueError("Use --limit 1..135")
        records = random.Random(s["sample_seed"]).sample(records, s["limit"])
    env, rules = load()
    cases, files = [], {RULES}
    for r in records:
        qid, doc = r["instance_id"], r["external_knowledge"]
        refs, _ = env["resolve_gold_paths"](qid, REF)
        if not refs or qid not in rules or not r["question"]:
            raise ValueError(f"Incomplete input: {qid}")
        files.update(refs)
        evidence = (LITE / "resource/documents" / doc).read_text(encoding="utf-8") if doc else ""
        cases.append(dict(question_id=qid, db_id=r["db"], question=r["question"], evidence=evidence,
                          document=doc, gold_difficulty="unavailable"))
    data.references = files
    schemas = {db: data.schema(db) for db in data.tables}
    pools = {}
    for plan in s["plans"]:
        spec, alias = plan["pool_spec"], plan["pool_alias"]
        path = ROOT / spec["path"]
        if check and not path.exists():
            print("Build before inference:", path)
            continue
        bundle = validate_variant(path, spec, data, sorted(schemas), s["k"])
        pools[alias] = {db: examples(bundle["pools"][db]["rows"], db) for db in schemas}
    classify = load_spider_hardness(ROOT / s["suite_dir"])
    print(len(cases), "SQLite questions,", len(schemas), "DBs,", sum(bool(c["document"]) for c in cases), "with docs")
    return data, cases, [], pools, schemas, {}, classify, (env, rules)


def audit(inputs):
    data, cases, _, pools, schemas, _, classify, (env, rules) = inputs
    for db in schemas:
        with closing(sqlite3.connect(data.database(db).as_uri()+"?mode=ro", uri=True)) as conn:
            if conn.execute("pragma quick_check").fetchall() != [("ok",)]:
                raise ValueError(db)
    sizes = []
    for c in cases:
        qid, db = c["question_id"], c["db_id"]
        refs, single = env["resolve_gold_paths"](qid, REF)
        gold = [env["load_gold_csv"](str(f)) for f in refs]
        standard = rules[qid]
        fn = env["compare_pandas_table" if single else "compare_multi_pandas_table"]
        if not fn(gold[0], gold[0] if single else gold, standard.get("condition_cols"), standard.get("ignore_order", False)):
            raise ValueError(f"Reference self-check failed: {qid}")
        prompt = sql_prompt(c["question"], schemas[db][0]).replace("Benchmark evidence:\n(none)",
                    "Benchmark evidence:\n" + (c["evidence"] or "(none)"), 1)
        extra = max((sum(sorted((len(f"Q: {e.question}\nSQL: {e.sql}\n".encode()) for e in pool[db]),
                                reverse=True)[:5]) for pool in pools.values()), default=0)
        sizes.append((len(prompt.encode()) + extra, qid))
    print("Verified reference sets:", len(cases), "Max prompt bytes (including available demos):", max(sizes))
    print("Parser probe:", classify("SELECT * FROM " + next(iter(schemas["chinook"][1])), schemas["chinook"][1]))


def export(folder, records, **kwargs):
    reports.export(folder, records, **kwargs)
    for path in folder.glob("bird_evaluation_errors.*"):
        path.replace(folder / ("spider2_evaluation_errors" + path.suffix))


def runner():
    run = base_runner()
    original = run.identity

    def identity(s, data, cases, covered):
        sig = original(s, data, cases, covered)
        sig["schema_sha256"] = fingerprint(data.tables)
        sig["references"] = {str(p.relative_to(LITE)): file_hash(p) for p in sorted(data.references)}
        for path in Path(__file__).resolve().parent.glob("*.py"):
            sig["source_sha256"][path.relative_to(ROOT).as_posix()] = file_hash(path)
        return sig

    run.identity = identity
    return run


driver.SPECS, driver.EVALUATOR = SPECS, EVALUATOR
driver.settings, driver.prepare, driver.audit = settings, prepare, audit
driver.evaluate, driver.export, driver.runner = evaluate, export, runner


def main(argv=None, *, output=OUTPUT, router=None):
    return driver.main(argv, output=output, router=router)


if __name__ == "__main__":
    main()
