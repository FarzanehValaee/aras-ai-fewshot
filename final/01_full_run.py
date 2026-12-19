"""Independent paper experiment. Run final/01_full_run.py --check before inference."""
from collections import defaultdict
from contextlib import closing
from datetime import timedelta
from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

from config import (ROOT, OUTPUT, METHODS, ZERO, SKELETON, JOINT, DAR, ROUTES, EXCLUDE,
                    arguments, settings)
from reports import export
from aras_text2sql.artifacts import (file_hash, fingerprint, new_run_id, read_json,
                                    write_json, atomic_bytes)
from aras_text2sql.dataset import SpiderDataset
from aras_text2sql.evaluation import load_spider_hardness, local_score, _inline
from aras_text2sql.examples import items_to_examples
from aras_text2sql.llm import RouterClient
from aras_text2sql.methods import retrieve
from aras_text2sql.pool_cli import validate_variant
from aras_text2sql.prompts import sql_prompt, PROMPT_VERSION
from aras_text2sql.run_state import RunState, read_done, run_lock
from aras_text2sql.runner import get_call, git_commit, now
from aras_text2sql.skeleton import sql_skeleton, hard_markers
from aras_text2sql.sql_guard import extract_sql


class FinalClient(RouterClient):
    """Keep the text answer and usage, not the provider's full response envelope."""
    def request(self, *args):
        response = super().request(*args)
        return {key: response[key] for key in ("answer", "usage", "duration_seconds", "finish_reason")}


def route(draft, question, catalog, classify):
    start = perf_counter()
    parsed = classify(draft, catalog)
    band, source = parsed, "spider"
    if not parsed:
        skeleton = sql_skeleton(draft or "")
        if skeleton:
            band, source = skeleton.band4, "skeleton"
        else:
            band, source = ("hard" if hard_markers(question) else "medium"), "question"
    selected = ROUTES[band]
    return dict(draft_difficulty=parsed, effective_draft_difficulty=band,
                draft_parse_ok=parsed is not None, heuristic_fallback=parsed is None,
                difficulty_source=source, dar_method=selected, decision_seconds=perf_counter() - start)


def prepare(s):
    path = ROOT / s["pool_spec"]["path"]
    if not path.is_file():
        raise FileNotFoundError(f"No prepared {s['pool_alias']} pool for {s['split']}: {path}")
    data = SpiderDataset(ROOT / s["data_dir"], s["split"])
    sample = data.cases(s["limit"], s["sample_seed"])
    excluded = [dict(**c, reason=EXCLUDE[c["question_id"]]) for c in sample if c["question_id"] in EXCLUDE]
    cases = [c for c in sample if c["question_id"] not in EXCLUDE]
    if not cases:
        raise ValueError("No valid questions in sample")
    if s["limit"] is None and s["split"] == "dev" and len(cases) != 1034:
        raise ValueError("Expected the complete 1034-question Spider 1.0 Dev split")
    dbs = sorted({c["db_id"] for c in cases})
    bundle = validate_variant(path, s["pool_spec"], data, dbs, s["k"])
    pools = {db: items_to_examples(bundle["pools"][db]["rows"]) for db in dbs}
    schemas = {db: data.schema(db) for db in dbs}
    for db, examples in pools.items():
        valid = [e for e in examples if e.parsed_skeleton]
        if len({" ".join(e.sql.split()).casefold() for e in valid}) < s["k"]:
            raise ValueError(f"{db}: fewer than K usable distinct pool examples")
    suite = ROOT / s["suite_dir"]
    covered = {}
    for db in dbs:
        folder = suite / "database" / db
        files = sorted(folder.glob("*.sqlite"))
        if (folder / (db + ".sqlite")).is_file() and len(files) >= 2:
            covered[db] = files
    n = sum(c["db_id"] in covered for c in cases)
    print(f"{s['split']} | {len(cases)} questions | {len(dbs)} DBs | {len(excluded)} excluded | "
          f"TSA: {n}/{len(cases)} questions, {len(covered)}/{len(dbs)} DBs", flush=True)
    if s["split"] == "dev" and n != len(cases):
        raise ValueError(f"Missing official Dev TSA coverage: {sorted(set(dbs)-covered.keys())}")
    classify = load_spider_hardness(suite)
    from nltk.tokenize import word_tokenize
    word_tokenize("SELECT name FROM employee")
    sys.path.insert(0, str(suite))
    try:
        from exec_eval import eval_exec_match
    finally:
        sys.path.pop(0)
    return data, cases, excluded, pools, schemas, covered, classify, eval_exec_match


def identity(s, data, cases, covered):
    suite = ROOT / s["suite_dir"]
    files = [*Path(__file__).resolve().parent.glob("*.py"), *(ROOT/"src/aras_text2sql").glob("*.py"),
             ROOT/"experiments/pool_catalog.py", *suite.glob("*.py")]
    sources = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}
    return dict(settings=s, prompt_version=PROMPT_VERSION, source_sha256=sources,
                python=sys.version.split()[0], sqlite=sqlite3.sqlite_version,
                dependencies={name: version(name) for name in ("nltk", "sqlparse", "httpx", "func_timeout")},
                pool_sha256=file_hash(ROOT / s["pool_spec"]["path"]),
                dataset_sha256=file_hash(data.questions_path), schema_sha256=file_hash(data.tables_path),
                cases_sha256=fingerprint(cases),
                databases={db: file_hash(data.database(db)) for db in sorted({c["db_id"] for c in cases})},
                tsa_files={f"{db}/{p.name}": file_hash(p) for db, files in covered.items() for p in files},
                router_hash=fingerprint(os.getenv("ROUTER_BASE_URL", "http://127.0.0.1:8101")))


def evaluate(s, case, prediction, inputs):
    data, _, _, _, schemas, covered, classify, match = inputs
    db, gold = case["db_id"], case["gold_sql"]
    catalog = schemas[db][1]
    result = local_score(data.database(db), gold, prediction, s["sql_timeout"], s["result_rows_limit"])
    ok = result["status"] == "executed"
    tsa = tsa_seconds = None
    if db in covered:
        start = perf_counter()
        path = ROOT / s["suite_dir"] / "database" / db / (db + ".sqlite")
        # Same preprocessing and flags as the project's official CLI evaluator.
        tsa = match(str(path), _inline(prediction).replace("value", "1"), _inline(gold),
                    False, False, False) if ok else 0
        tsa_seconds = perf_counter() - start
    return dict(**result, ex=result["local_correct"], execution_success=int(ok),
                tsa=tsa, tsa_seconds=tsa_seconds, tsa_available=db in covered,
                gold_difficulty=classify(data.records[case["row_index"]]["sql"], catalog),
                gold_parse_ok=classify(gold, catalog) is not None,
                predicted_parse_ok=classify(prediction, catalog) is not None)


def add(a, b):
    return None if a is None or b is None else a + b


def account(row, zero, method):
    """Charge the draft once. On easy DAR the draft itself is the only final call."""
    dar = method == DAR
    separate = row["selected_method"] != ZERO and (dar or method in (SKELETON, JOINT))
    decision = row["decision_seconds"] if dar else 0
    for side in ("input", "output"):
        row[f"draft_{side}_tokens"] = zero[f"final_{side}_tokens"] if separate else 0
    row["draft_generation_seconds"] = zero["final_generation_seconds"] if separate else 0
    final = add(row["final_input_tokens"], row["final_output_tokens"])
    row.update(logical_tokens=add(final, add(row["draft_input_tokens"], row["draft_output_tokens"])),
               actual_tokens=0 if dar else final, logical_llm_calls=1 + int(separate),
               actual_api_calls=0 if dar else 1 + row["retry_count"], routing_seconds=decision,
               logical_latency_seconds=row["final_latency_seconds"] + decision +
               (zero["final_latency_seconds"] if separate else 0))


def process(s, inputs, case, rep, seed, method, state, router, rows, errors):
    start = perf_counter()
    qid, db = case["question_id"], case["db_id"]
    group = f"{rep}/{method}"
    _, _, _, pools, schemas, _, classify, _ = inputs
    schema, catalog = schemas[db]
    if method == DAR:
        # Prediction, selected examples and both evaluation results are already durable.
        row = rows[rows[ZERO]["dar_method"]].copy()
        row.update(method=DAR, label=METHODS[DAR], retry_count=0, api_errors=[], reused_prediction=True)
    else:
        draft = rows[ZERO]["draft_sql"] if method in (SKELETON, JOINT) else None
        picked, meta = retrieve("05_hybrid" if method == JOINT else method, case["question"], pools[db],
                                k=s["k"], seed=seed, draft=draft, catalog=catalog)
        retrieval = perf_counter() - start
        prompt = sql_prompt(case["question"], schema, picked)
        call, cached = get_call(state, router, s, group, qid + ":final", s["model_id"], prompt)
        prediction = extract_sql(call["answer"])
        latency = perf_counter() - start + (call["duration_seconds"] if cached else 0)
        if method == ZERO:
            decision = route(prediction, case["question"], catalog, classify)
        else:
            decision = {key: rows[ZERO][key] for key in ("draft_difficulty", "effective_draft_difficulty",
                        "draft_parse_ok", "heuristic_fallback", "difficulty_source", "dar_method", "decision_seconds")}
        usage = call.get("usage") or {}
        row = dict(**case, **decision, method=method, label=METHODS[method], selected_method=method,
                   repeat=rep, seed=seed, model=s["model_id"], pool=s["pool_alias"],
                   pool_model=s["pool_spec"]["model"], split=s["split"], k=s["k"], actual_k=len(picked),
                   draft_sql=prediction if method == ZERO else rows[ZERO]["predicted_sql"],
                   draft_prompt=prompt if method == ZERO else rows[ZERO]["final_prompt"],
                   draft_raw_answer=call["answer"] if method == ZERO else rows[ZERO]["raw_answer"],
                   predicted_sql=prediction, final_prompt=prompt, raw_answer=call["answer"],
                   fewshots=[dict(id=e.id, db_id=e.db_id, question=e.question, sql=e.sql) for e in picked],
                   retrieval=meta, retrieval_seconds=retrieval, final_latency_seconds=latency,
                   final_generation_seconds=call["duration_seconds"], final_input_tokens=usage.get("prompt_tokens"),
                   final_output_tokens=usage.get("completion_tokens"), retry_count=len(errors), api_errors=errors,
                   reused_prediction=False, **evaluate(s, case, prediction, inputs))
    account(row, rows.get(ZERO, row), method)
    row["actual_processing_seconds"] = perf_counter() - start
    state.save("prediction", group, qid, row)
    return row


def execute(s, inputs, folder, state, router):
    cases = inputs[1]
    total = len(cases) * s["repeats"] * 5
    with closing(sqlite3.connect(state.path)) as db:
        done = db.execute("SELECT COUNT(*) FROM jobs WHERE stage='call' AND status='done'").fetchone()[0]
        errors = defaultdict(list)
        for group, key, payload in db.execute("SELECT name,item,payload FROM jobs WHERE stage='failure'"):
            errors[group, key.rsplit(":final:", 1)[0]].append(json.loads(payload)["error"])
    for rep, seed in enumerate(s["seeds"], 1):
        for i, case in enumerate(cases, 1):
            rows = {}
            for method in METHODS:
                group, qid = f"{rep}/{method}", case["question_id"]
                row = read_done(state, "prediction", group, qid)
                if row is None:
                    if method != DAR and read_done(state, "call", group, qid + ":final") is None:
                        done += 1
                    row = process(s, inputs, case, rep, seed, method, state, router, rows, errors[group, qid])
                rows[method] = row
            if i == 1 or i % 10 == 0 or i == len(cases):
                eta = timedelta(seconds=round(state.active_seconds("run") * (total-done) / max(done, 1)))
                print(f"Repeat {rep}: {i}/{len(cases)} | {done}/{total} ({done/total:.1%}) | "
                      f"{total-done} requests left | ETA {eta}", flush=True)
    if done != total:
        raise RuntimeError("Unexpected successful call count")
    with closing(sqlite3.connect(state.path)) as db:
        cursor = db.execute("SELECT payload FROM jobs WHERE stage='prediction' AND status='done' ORDER BY rowid")
        export(folder, (json.loads(row[0]) for row in cursor))


def main(argv=None, *, output=OUTPUT, router=None):
    args = arguments(argv)
    previous = None
    if args.resume:
        paths = sorted(output.glob("*/manifest.json"), reverse=True)
        path = next((p for p in paths if (args.resume == "latest" or p.parent.name == args.resume)
                     and not read_json(p)["completed"]), None)
        if path is None:
            raise ValueError("No matching unfinished run")
        folder, previous = path.parent, read_json(path)
        if not (folder / "state.sqlite3").is_file():
            raise FileNotFoundError(f"Cannot resume without the original checkpoint: {folder}")
    s = settings(args, previous["signature"]["settings"] if previous else None)
    inputs = prepare(s)
    data, cases, excluded, _, _, covered, _, _ = inputs
    total = len(cases) * s["repeats"] * 5
    print(s["model_id"], s["pool_alias"], s["seeds"], "| planned model requests:", total, flush=True)
    if args.check:
        for case in cases:
            try:
                local_score(data.database(case["db_id"]), case["gold_sql"], "", s["sql_timeout"], 0)
                inputs[6](data.records[case["row_index"]]["sql"], None)
            except Exception as exc:
                raise RuntimeError(f"Invalid reference: {case['question_id']}") from exc
        print("Gold SQL and annotated difficulty checked. No API calls.")
        if not previous:
            return
    sig = identity(s, data, cases, covered)
    if previous and sig != previous["signature"]:
        raise ValueError("Settings, data, source, router or evaluator changed. Restore them or use --new.")
    if args.check:
        return
    own = router is None
    if own:
        token = os.getenv("ROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not token:
            raise RuntimeError("Missing router credentials")
        router = FinalClient(os.getenv("ROUTER_BASE_URL", "http://127.0.0.1:8101"), token,
                              timeout=s["api_timeout"], connect_timeout=s["connect_timeout"])
    output.mkdir(parents=True, exist_ok=True)
    try:
        with run_lock(output):
            if previous:
                if read_json(folder/"manifest.json")["completed"]:
                    raise ValueError("Already completed")
                print("Resuming:", folder)
            else:
                if not args.new and any(not read_json(p)["completed"] and read_json(p)["signature"] == sig
                                        for p in output.glob("*/manifest.json")):
                    raise ValueError("Matching run unfinished. Use --resume or --new.")
                folder = output / new_run_id()
                folder.mkdir()
                print("Starting:", folder, flush=True)
            manifest = previous or dict(signature=sig, git_commit=git_commit(), started_at=now(),
                                        completed=False, questions=len(cases), planned_calls=total,
                                        tsa_questions=sum(c["db_id"] in covered for c in cases))
            write_json(folder/"manifest.json", manifest)
            state = RunState(folder, sig)
            try:
                write_json(folder/"config.json", s)
                write_json(folder/"excluded_questions.json", excluded)
                write_json(folder/"evaluation_questions.json", cases)
                for rel in sig["source_sha256"]:
                    atomic_bytes(folder/"source_snapshot"/rel, (ROOT/rel).read_bytes())
                with state.track_time("run"):
                    execute(s, inputs, folder, state, router)
                manifest.update(completed=True, finished_at=now(), active_seconds=state.active_seconds("run"))
                return folder
            except BaseException as exc:
                manifest.update(interrupted_at=now(), last_error_type=type(exc).__name__)
                print("Paused:", folder, "Resume with --resume", folder.name, flush=True)
                raise
            finally:
                write_json(folder/"manifest.json", manifest)
                if manifest["completed"]:
                    print("Completed:", folder, flush=True)
    finally:
        if own:
            router.close()


if __name__ == "__main__":
    main()
