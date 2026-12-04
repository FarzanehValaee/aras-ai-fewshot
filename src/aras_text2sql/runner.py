"""
One experiment session, many independent model/method/repeat runs.

SQLite commits each successful call and prediction. The newest incomplete session is resumed only if all settings, dataset/pool inputs and source code match.
"""

import argparse
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from .artifacts import file_hash, fingerprint, atomic_bytes, write_json, new_run_id, read_json, write_jsonl
from .dataset import SpiderDataset
from .evaluation import check_suite, local_score, official_score
from .llm import RouterClient, DownstreamError
from .methods import METHODS, DRAFT_METHODS, retrieve
from .pools import conventional_pool, synthesize, rewrite, pool_identity, load_synthetic_pool
from .examples import items_to_examples
from .prompts import sql_prompt, PROMPT_VERSION
from .run_state import RunState, run_lock, read_done
from .reporting import (group_name, calls_for, failed_calls, export_group,
                        export_auxiliary_calls, summaries, stats, tokens)
from .sql_guard import extract_sql

ROOT = Path(__file__).resolve().parents[2]

def now():
    return datetime.now(timezone.utc).isoformat()

def elapsed_seconds(start, finish):
    return (datetime.fromisoformat(finish)-datetime.fromisoformat(start)).total_seconds()


def git_commit():
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        return None

def prepare(settings):
    s=dict(settings)
    s.setdefault("synthetic_pool_json", None)
    if s.get("strategy_overrides"):
        raise ValueError("Legacy strategy_overrides are no longer supported; use the five named methods.")
    s.pop("strategy_overrides", None)
    if s["k"]<1 or s["repeats"]<1 or len(s["random_seeds"])<s["repeats"]:
        raise ValueError("K and repeats must be positive, with one retrieval seed per repeat")
    if len(set(s["random_seeds"][:s["repeats"]]))!=s["repeats"]:
        raise ValueError("Random repetition seeds must be distinct")
    if not s["models"] or len(set(s["models"].values()))!=len(s["models"]):
        raise ValueError("Supply distinct exact model IDs")
    if not s["methods"] or len(set(s["methods"]))!=len(s["methods"]) or set(s["methods"])-METHODS.keys():
        raise ValueError("Unknown or duplicate methods")
    import re
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in s["models"]):
        raise ValueError("Use safe model labels (letters, digits, '_' or '-')")
    if s.get("result_rows_limit",20) is not None and s.get("result_rows_limit",20)<0:
        raise ValueError("result_rows_limit must be >=0 or None")
    if s["question_mode"] not in {"template","llm_rephrase","llm_direct"} or not 1<=s["question_batch_size"]<=10:
        raise ValueError("Invalid question generation mode or batch size")
    if s["evaluator"] not in {"local","both"}:
        raise ValueError("Evaluator must be local or both")
    data=SpiderDataset(ROOT/s["data_dir"],s["split"])
    cases=data.cases(s["limit"],s["sample_seed"])
    dbs=sorted({r["db_id"] for r in cases})
    for db in dbs: data.schema(db); data.database(db)
    pool_path=ROOT/s["pool_json"] if s["pool_json"] else data.root/"train_spider.json"
    uses_conventional=any(m in {"02_random","03_jaccard","04_skeleton"} for m in s["methods"])
    # Exclude all target split databases, not just the sampled subset.
    excluded={r["db_id"] for r in data.records}
    # Train pilot must exclude only sampled databases (entire Train otherwise excluded).
    if s["split"]=="train": excluded=set(dbs)
    pool=conventional_pool(pool_path,excluded) if uses_conventional else []
    if uses_conventional and len(pool)<s["k"]:
        raise ValueError("Conventional pool too small")
    if s["synthetic_pool_json"] and "05_proposed" in s["methods"]:
        load_synthetic_pool(ROOT/s["synthetic_pool_json"], s, data, dbs)
    suite=check_suite(ROOT/s["suite_dir"],dbs) if s["evaluator"]=="both" else None
    if suite:
        import importlib.util
        missing=[m for m in ("sqlparse","nltk","tqdm","func_timeout") if importlib.util.find_spec(m) is None]
        if missing: raise RuntimeError("Install evaluator dependencies: pip install -e .[evaluation]; missing "+", ".join(missing))
    return s,data,cases,dbs,pool,pool_path,suite

def signature(s,data,cases,dbs,pool,pool_path,suite):
    files={str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/"src"/"aras_text2sql").glob("*.py"))}
    inputs={"questions":file_hash(data.questions_path),"tables":file_hash(data.tables_path),
            "conventional_pool":file_hash(pool_path) if pool else None,
            "databases":{db:file_hash(data.database(db)) for db in dbs}}
    if s["synthetic_pool_json"] and "05_proposed" in s["methods"]:
        inputs["synthetic_pool"] = file_hash(ROOT/s["synthetic_pool_json"])
    if suite:
        inputs["official_scripts"]={p.name:file_hash(p) for p in sorted(suite.glob("*.py"))}
        # Distilled database contents are hashed, not just path names.
        inputs["distilled_databases"]={f"{db}/{p.name}":file_hash(p) for db in dbs
                                        for p in sorted((suite/"database"/db).glob("*.sqlite"))}
    return {"settings":s,"cases_sha256":fingerprint(cases),"pool_sha256":fingerprint(pool),
            "inputs":inputs,"source_sha256":files,"prompt_version":PROMPT_VERSION,
            "router_base_url_sha256":fingerprint(os.environ.get("ROUTER_BASE_URL","http://127.0.0.1:8101"))}


def get_call(state,router,s,group,key,model,prompt,*,question_generation=False):
    cached=read_done(state,"call",group,key)
    if cached is not None: return cached, True
    temperature=s["question_temperature"] if question_generation else s["temperature"]
    max_tokens=s["question_max_tokens"] if question_generation else s["max_tokens"]
    try:
        result=router.request(model,prompt,temperature,max_tokens)
    except DownstreamError as exc:
        failure={"error":str(exc),"at":now(),"model":model,"prompt":prompt}
        state.save("call",group,key,failure,status="failed")
        state.save("failure",group,key+":"+new_run_id(),failure)
        raise
    result.update(model=model,prompt=prompt,temperature=temperature,max_tokens=max_tokens,at=now())
    state.save("call",group,key,result)
    return result, False


def infer_question(state, router, s, case, schema, catalog, pool, label, model, method, repeat, seed, group):
    start = perf_counter()
    qid, question = case["question_id"], case["question"]
    base_prompt = sql_prompt(question, schema)
    draft = draft_call = None
    reused = False
    if method in DRAFT_METHODS:
        if "01_zero_shot" in s["methods"]:
            draft_group, draft_key = group_name(label, "01_zero_shot", repeat), qid+":final"
        else:
            draft_group, draft_key = f"{label}/shared_draft/repeat_{repeat:02d}", qid+":draft"
        draft_call, reused = get_call(state, router, s, draft_group, draft_key, model, base_prompt)
        draft = extract_sql(draft_call["answer"])
    retrieval_start = perf_counter()
    picked, meta = retrieve(method, question, pool, k=s["k"], seed=seed, draft=draft,
                            catalog=catalog)
    retrieval_seconds = perf_counter()-retrieval_start
    final_prompt = sql_prompt(question, schema, picked)
    final, final_cached = get_call(state, router, s, group, qid+":final", model, final_prompt)
    predicted = extract_sql(final["answer"])
    inference_seconds = perf_counter()-start

    calls = [final, draft_call] if draft_call is not None else [final]
    draft_seconds = draft_call["duration_seconds"] if draft_call is not None else None
    final_seconds = final["duration_seconds"]
    cached_seconds = (draft_seconds if reused else 0) + (final_seconds if final_cached else 0)
    return {
        **case, "model":model, "model_label":label, "method":method, "repeat":repeat,
        "retrieval_seed":seed if method=="02_random" else None,
        "requested_k":0 if method=="01_zero_shot" else s["k"], "actual_k":len(picked),
        "draft_sql":draft, "draft_prompt":base_prompt if draft_call else None,
        "draft_raw_answer":draft_call["answer"] if draft_call else None,
        "draft_reused":reused, "final_reused":final_cached, "predicted_sql":predicted, "raw_answer":final["answer"],
        "final_prompt":final_prompt, "fewshots":[{"id":e.id, "db_id":e.db_id,
            "question":e.question, "sql":e.sql} for e in picked],
        "retrieval":meta, "retrieval_seconds":retrieval_seconds,
        "draft_sql_generation_seconds":draft_seconds, "final_sql_generation_seconds":final_seconds,
        "llm_seconds":sum(c["duration_seconds"] for c in calls),
        "logical_llm_calls":len(calls), "actual_api_calls":int(not final_cached)+int(draft_call is not None and not reused),
        "input_tokens":tokens(calls,"prompt_tokens"), "output_tokens":tokens(calls,"completion_tokens"),
        "inference_seconds":inference_seconds, "logical_latency_seconds":inference_seconds+cached_seconds,
    }

def prepare_synthetic_pool(state,folder,s,data,dbs,router):
    if s.get("synthetic_pool_json"):
        bundle = load_synthetic_pool(ROOT/s["synthetic_pool_json"], s, data, dbs)
        write_json(folder/"pools"/"synthetic_pool.json", bundle)
        for db in dbs:
            entry = bundle["pools"][db]
            write_json(folder/"pools"/f"{db}_synthetic.json",
                       {k: v for k, v in entry.items() if k not in {"base", "calls", "failures"}})
            write_json(folder/"pools"/f"{db}_base.json", entry.get("base"))
            write_jsonl(folder/"pools"/f"{db}_calls.jsonl", entry.get("calls", []))
            if entry.get("failures"):
                write_jsonl(folder/"pools"/f"{db}_failures.jsonl", entry["failures"])
        return {db: items_to_examples(bundle["pools"][db]["rows"]) for db in dbs}

    synthetic = {}
    bundle = {"format": 1, "identity": pool_identity(s, data, dbs), "pools": {}}
    for db in dbs:
        payload=read_done(state,"pool",db,"final")
        if payload is None:
            base=read_done(state,"pool",db,"base")
            if base is None:
                base=synthesize(data,db,max_per_template=s["max_per_template"],timeout=s["sql_timeout"])
                state.save("pool",db,"base",base)
            def call(key,prompt):
                result, _ = get_call(state,router,s,"pool/"+db,key,s["question_model"],prompt,question_generation=True)
                return result
            start=perf_counter()
            rows=rewrite(base,mode=s["question_mode"],batch_size=s["question_batch_size"],call=call)
            bank_calls=calls_for(state,"pool/"+db)
            payload={"rows":rows,"candidate_count":base["candidate_count"],
                     "validated_count":len(rows),"sql_generation_seconds":base["duration_seconds"],
                     "rewrite_seconds":sum(c.get("duration_seconds",0) for c in bank_calls),
                     "rewrite_wall_last_attempt_seconds":perf_counter()-start,
                     "api_calls":len(bank_calls),"input_tokens":tokens(bank_calls,"prompt_tokens"),
                     "output_tokens":tokens(bank_calls,"completion_tokens"),
                     "template_fallbacks":sum(r["actual_question_generation"]=="template" for r in rows),
                     "question_model":s["question_model"],"question_mode":s["question_mode"]}
            state.save("pool",db,"final",payload)
        write_json(folder/"pools"/f"{db}_base.json",read_done(state,"pool",db,"base"))
        write_json(folder/"pools"/f"{db}_synthetic.json",payload)
        write_jsonl(folder/"pools"/f"{db}_calls.jsonl",calls_for(state,"pool/"+db))
        bundle["pools"][db] = {**payload, "base": read_done(state, "pool", db, "base"),
                               "calls": calls_for(state, "pool/"+db),
                               "failures": failed_calls(state, "pool/"+db)}
        synthetic[db]=items_to_examples(payload["rows"])
        print(f"Pool {db}: {len(synthetic[db])} examples",flush=True)
    write_json(folder/"pools"/"synthetic_pool.json", bundle)
    return synthetic

def run_group(state,folder,s,data,cases,schemas,examples,synthetic,suite,router,
              label,model,method,repeat,seed,group,began):
    with state.track_time(group):
        print("Running:",group,flush=True)
        dest=folder/"runs"/group
        for i,case in enumerate(cases,1):
            qid, db = case["question_id"], case["db_id"]
            if read_done(state,"prediction",group,qid) is not None: continue
            inference = read_done(state,"inference",group,qid)
            if inference is None:
                schema, catalog = schemas[db]
                pool = synthetic[db] if method=="05_proposed" else examples
                inference = infer_question(state,router,s,case,schema,catalog,pool,
                                           label,model,method,repeat,seed,group)
                state.save("inference",group,qid,inference)
            score_start = perf_counter()
            score = local_score(data.database(db),case["gold_sql"],inference["predicted_sql"],
                                s["sql_timeout"],s.get("result_rows_limit",20))
            processing_seconds = inference["inference_seconds"] + (perf_counter()-score_start)
            row = {**inference, **score, "processing_seconds":processing_seconds, "at":now()}
            state.save("prediction",group,qid,row)
            if i%25==0 or i==len(cases): print(f"  {i}/{len(cases)}",flush=True)
        rows=export_group(state,folder,cases,group)
        if len(rows)!=len(cases): raise RuntimeError("Prediction count mismatch")
        metrics={**stats(rows),"model_label":label,"model":model,"method":method,"repeat":repeat,
                 "seed":seed if method=="02_random" else None,"started_at":began["started_at"]}
        if suite:
            metrics.update(official_score(dest/"official",rows,suite,s["evaluator_timeout"]))
        metrics["actual_api_calls"]=sum(c["state"]=="done" for c in calls_for(state,group))
        metrics["failed_api_attempts"]=len(failed_calls(state,group))
        metrics["api_attempts"]=metrics["actual_api_calls"]+metrics["failed_api_attempts"]
        metrics["local_execution_accuracy_pct"]=100*metrics["local_execution_accuracy"]
        if suite: metrics["test_suite_accuracy_pct"]=100*metrics["test_suite_accuracy"]
        # Keep the samples compact so repetition summaries can pool them without rereading prompts.
        state.save("latencies", group, "all", [
            (row["inference_seconds"], row["logical_latency_seconds"]) for row in rows
        ])
        metrics["finished_at"]=now()
        metrics["elapsed_seconds"] = elapsed_seconds(metrics["started_at"], metrics["finished_at"])
        metrics["active_seconds"] = state.active_seconds(group)
        write_json(dest/"metrics.json",metrics)
        state.save("metrics",group,"all",metrics)
    return metrics

def session_timing(state, manifest, end):
    return {
        "elapsed_seconds": elapsed_seconds(manifest["started_at"], end),
        "active_seconds": state.active_seconds("session"),
        "synthetic_pool_active_seconds": state.active_seconds("synthetic_pool"),
    }

def session(settings, *, experiment_name, force_new=False, check_only=False, router=None):
    invocation_start, invocation_at = perf_counter(), now()
    s,data,cases,dbs,static,pool_path,suite=prepare(settings)
    planned=len(s["models"])*len(s["methods"])*s["repeats"]
    print(f"{experiment_name}: {len(cases)} questions, {len(dbs)} DBs, {len(static)} conventional examples, {planned} runs",flush=True)
    print("Models:",s["models"],"| Pool:",pool_path,"| Evaluator:",s["evaluator"],flush=True)
    if check_only: return None
    parent=ROOT/"results"/experiment_name
    parent.mkdir(parents=True,exist_ok=True)
    with run_lock(parent):
        sig=signature(s,data,cases,dbs,static,pool_path,suite)
        folders=sorted([p for p in parent.iterdir() if p.is_dir() and (p/"manifest.json").exists()])
        latest=folders[-1] if folders else None
        manifest=read_json(latest/"manifest.json") if latest else {}
        if latest and not manifest.get("completed") and not force_new:
            folder=latest
            if manifest["signature"]!=sig:
                raise ValueError(f"Unfinished experiment settings/inputs/code changed: {folder}. Restore original settings or explicitly use --new.")
            print("Resuming:",folder,flush=True)
        else:
            folder=parent/new_run_id();folder.mkdir()
            manifest={"experiment":experiment_name,"created_at":now(),"started_at":invocation_at,
                      "completed":False,"signature":sig,
                      "git_commit":git_commit(),"planned_runs":planned}
            write_json(folder/"manifest.json",manifest)
        state=RunState(folder,sig)
        own_router = router is None
        group=None
        try:
            with state.track_time("session", started=invocation_start):
                # Also repair a missing static export after a crash during initialization.
                write_json(folder/"config.json",s)
                write_json(folder/"evaluation_questions.json",cases)
                write_json(folder/"pools"/"conventional.json",static)
                for relative in sig["source_sha256"]:
                    dest=folder/"source_snapshot"/relative
                    if not dest.exists(): atomic_bytes(dest,(ROOT/relative).read_bytes())
                examples=items_to_examples(static)
                if own_router:
                    token=os.environ.get("ROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
                    if not token: raise RuntimeError("Set ROUTER_API_KEY in .env before executing")
                    router=RouterClient(os.environ.get("ROUTER_BASE_URL","http://127.0.0.1:8101"),token,
                                        timeout=s["api_timeout"],connect_timeout=s["connect_timeout"])
                # The same synthetic bank is used by every final LLM and repeat.
                synthetic={}
                if "05_proposed" in s["methods"]:
                    with state.track_time("synthetic_pool"):
                        synthetic = prepare_synthetic_pool(state,folder,s,data,dbs,router)
                schemas={db:data.schema(db) for db in dbs}
                for label,model in s["models"].items():
                    for repeat in range(1,s["repeats"]+1):
                        seed=s["random_seeds"][repeat-1]
                        # Ensure zero-shot is run first for a shared draft even if configured later.
                        methods=sorted(s["methods"])
                        for method in methods:
                            group=group_name(label,method,repeat)
                            if read_done(state,"metrics",group,"all") is not None:
                                print("Already complete:",group,flush=True);continue
                            began=read_done(state,"run_info",group,"start")
                            if began is None:
                                began={"started_at":now()}
                                state.save("run_info",group,"start",began)
                            metrics = run_group(state,folder,s,data,cases,schemas,examples,synthetic,
                                                suite,router,label,model,method,repeat,seed,group,began)
                            summaries(state,folder,s)
                            print(f"  EX: {metrics['local_execution_accuracy']:.2%}",flush=True)
                runs=summaries(state,folder,s)
                export_auxiliary_calls(state,folder)
                if len(runs)!=planned: raise RuntimeError("Incomplete experiment")
            finished_at = now()
            manifest.update(completed=True,finished_at=finished_at,completed_runs=len(runs),
                            **session_timing(state, manifest, finished_at))
            write_json(folder/"manifest.json",manifest)
            print("Completed:",folder,flush=True)
            return folder
        except BaseException as exc:
            interrupted_at = now()
            if group:
                export_group(state,folder,cases,group)
            summaries(state,folder,s)
            export_auxiliary_calls(state,folder)
            manifest.update(completed=False,last_interrupted_at=interrupted_at,last_error_type=type(exc).__name__,
                            **session_timing(state, manifest, interrupted_at))
            write_json(folder/"manifest.json",manifest)
            print("Paused. Re-run the same script to resume:",folder,flush=True)
            raise
        finally:
            if own_router and router is not None: router.close()

def launch(settings, experiment_name):
    parser=argparse.ArgumentParser(description=experiment_name)
    parser.add_argument("--check",action="store_true",help="Check inputs only, no API calls")
    parser.add_argument("--pilot",action="store_true",help="100 questions, first model, one repeat, local evaluator")
    parser.add_argument("--new",action="store_true",help="Explicitly create new session even if latest is incomplete")
    args=parser.parse_args()
    s=dict(settings)
    if args.pilot:
        s.update(limit=100,repeats=1,models=dict(list(s["models"].items())[:1]),evaluator="local")
        experiment_name+="_pilot"
    return session(s,experiment_name=experiment_name,force_new=args.new,check_only=args.check)
