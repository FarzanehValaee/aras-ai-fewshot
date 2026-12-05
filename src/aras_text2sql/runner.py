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
from .examples import items_to_examples
from .prompts import sql_prompt, PROMPT_VERSION
from .run_state import RunState, run_lock, read_done
from .reporting import (group_name, calls_for, failed_calls, export_group,
                        export_auxiliary_calls, summaries, stats, tokens, experiment_groups)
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
    if s["evaluator"] not in {"local","both"}:
        raise ValueError("Evaluator must be local or both")
    data=SpiderDataset(ROOT/s["data_dir"],s["split"])
    cases=data.cases(s["limit"],s["sample_seed"])
    dbs=sorted({r["db_id"] for r in cases})
    for db in dbs: data.schema(db); data.database(db)
    from .pool_cli import validate_variant
    from .pool_specs import validate_specs
    validate_specs(s.get("pools"), ROOT)
    uses_pool = any(m != "01_zero_shot" for m in s["methods"])
    if uses_pool and not s["pools"]:
        raise ValueError("Few-shot methods require at least one prepared pool")
    bundles = {}
    if uses_pool:
        for name, spec in s["pools"].items():
            path = ROOT/spec["path"]
            if not path.is_file():
                raise FileNotFoundError(f"Run experiments/00_prepare_pools.py first: {path}")
            bundles[name] = validate_variant(path, spec, data, dbs, s["k"])
    suite=check_suite(ROOT/s["suite_dir"],dbs) if s["evaluator"]=="both" else None
    if suite:
        import importlib.util
        missing=[m for m in ("sqlparse","nltk","tqdm","func_timeout") if importlib.util.find_spec(m) is None]
        if missing: raise RuntimeError("Install evaluator dependencies: pip install -e .[evaluation]; missing "+", ".join(missing))
        from nltk.tokenize import word_tokenize
        try:
            word_tokenize("SELECT name FROM employee")
        except LookupError as exc:
            raise RuntimeError("NLTK tokenizer missing. Install punkt_tab before running the official evaluator.") from exc
    return s,data,cases,dbs,bundles,suite

def signature(s,data,cases,dbs,bundles,suite):
    files={str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/"src"/"aras_text2sql").glob("*.py"))}
    inputs={"questions":file_hash(data.questions_path),"tables":file_hash(data.tables_path),
            "pools":{name:file_hash(ROOT/s["pools"][name]["path"]) for name in bundles},
            "databases":{db:file_hash(data.database(db)) for db in dbs}}
    if suite:
        inputs["official_scripts"]={p.name:file_hash(p) for p in sorted(suite.glob("*.py"))}
        # Distilled database contents are hashed, not just path names.
        inputs["distilled_databases"]={f"{db}/{p.name}":file_hash(p) for db in dbs
                                        for p in sorted((suite/"database"/db).glob("*.sqlite"))}
    return {"settings":s,"cases_sha256":fingerprint(cases),"pool_sha256":{name:fingerprint(bundle) for name,bundle in bundles.items()},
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


def infer_question(state, router, s, case, schema, catalog, pool, label, model, method, repeat, seed, group, pool_name):
    start = perf_counter()
    qid, question = case["question_id"], case["question"]
    base_prompt = sql_prompt(question, schema)
    draft = draft_call = None
    draft_group = None
    reused = False
    if method in DRAFT_METHODS:
        if "01_zero_shot" in s["methods"]:
            draft_group, draft_key = group_name(label, "01_zero_shot", repeat), qid+":final"
        else:
            draft_group, draft_key = f"{label}/shared_draft/repeat_{repeat:02d}", qid+":draft"
        draft_call, reused = get_call(state, router, s, draft_group, draft_key, model, base_prompt)
        draft = extract_sql(draft_call["answer"])
    pool_spec = s["pools"].get(pool_name, {})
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
        **case, "model":model, "model_label":label, "method":method, "repeat":repeat, "pool":pool_name,
        "pool_kind":pool_spec.get("kind"), "pool_model":pool_spec.get("model"),
        "pool_question_mode":pool_spec.get("question_mode"),
        "retrieval_seed":seed if method=="02_random" else None,
        "requested_k":0 if method=="01_zero_shot" else s["k"], "actual_k":len(picked),
        "draft_sql":draft, "draft_prompt":base_prompt if draft_call else None,
        "draft_raw_answer":draft_call["answer"] if draft_call else None,
        "draft_reused":reused, "draft_source_group":draft_group, "final_reused":final_cached, "predicted_sql":predicted, "raw_answer":final["answer"],
        "final_prompt":final_prompt, "fewshots":[{"id":e.id, "db_id":e.db_id,
            "question":e.question, "sql":e.sql} for e in picked],
        "retrieval":meta, "retrieval_seconds":retrieval_seconds,
        "draft_sql_generation_seconds":draft_seconds, "final_sql_generation_seconds":final_seconds,
        "llm_seconds":sum(c["duration_seconds"] for c in calls),
        "logical_llm_calls":len(calls), "actual_api_calls":int(not final_cached)+int(draft_call is not None and not reused),
        "input_tokens":tokens(calls,"prompt_tokens"), "output_tokens":tokens(calls,"completion_tokens"),
        "inference_seconds":inference_seconds, "logical_latency_seconds":inference_seconds+cached_seconds,
    }

def run_group(state,folder,s,data,cases,schemas,examples,suite,router,
              label,model,method,repeat,seed,group,began,pool_name):
    with state.track_time(group):
        print("Running:",group,flush=True)
        dest=folder/"runs"/group
        for i,case in enumerate(cases,1):
            qid, db = case["question_id"], case["db_id"]
            if read_done(state,"prediction",group,qid) is not None: continue
            inference = read_done(state,"inference",group,qid)
            if inference is None:
                schema, catalog = schemas[db]
                pool = [] if pool_name=="none" else (examples[pool_name] if s["pools"][pool_name]["kind"]=="original" else examples[pool_name][db])
                inference = infer_question(state,router,s,case,schema,catalog,pool,
                                           label,model,method,repeat,seed,group,pool_name)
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
        metrics={**stats(rows),"model_label":label,"model":model,"method":method,"repeat":repeat,"pool":pool_name,
                 "seed":seed if method=="02_random" else None,"started_at":began["started_at"]}
        pool_spec = s["pools"].get(pool_name, {})
        metrics.update(pool_kind=pool_spec.get("kind"),pool_model=pool_spec.get("model"),pool_question_mode=pool_spec.get("question_mode"))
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
    }

def session(settings, *, experiment_name, force_new=False, check_only=False, router=None):
    invocation_start, invocation_at = perf_counter(), now()
    s,data,cases,dbs,bundles,suite=prepare(settings)
    planned=sum(1 for _ in experiment_groups(s))
    print(f"{experiment_name}: {len(cases)} questions, {len(dbs)} DBs, {planned} runs",flush=True)
    print("Models:",s["models"],"| Pools:",list(bundles),"| Evaluator:",s["evaluator"],flush=True)
    if check_only: return None
    parent=ROOT/"results"/experiment_name
    parent.mkdir(parents=True,exist_ok=True)
    with run_lock(parent):
        sig=signature(s,data,cases,dbs,bundles,suite)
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
                for name, bundle in bundles.items():
                    write_json(folder/"pools"/f"{name}.json",bundle)
                for relative in sig["source_sha256"]:
                    dest=folder/"source_snapshot"/relative
                    if not dest.exists(): atomic_bytes(dest,(ROOT/relative).read_bytes())
                examples = {name: items_to_examples(bundle["rows"]) if bundle["identity"]["kind"]=="original"
                            else {db:items_to_examples(bundle["pools"][db]["rows"]) for db in dbs}
                            for name,bundle in bundles.items()}
                if own_router:
                    token=os.environ.get("ROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
                    if not token: raise RuntimeError("Set ROUTER_API_KEY in .env before executing")
                    router=RouterClient(os.environ.get("ROUTER_BASE_URL","http://127.0.0.1:8101"),token,
                                        timeout=s["api_timeout"],connect_timeout=s["connect_timeout"])
                schemas={db:data.schema(db) for db in dbs}
                for label,model,method,pool_name,repeat,group in experiment_groups(s):
                    seed=s["random_seeds"][repeat-1]
                    if read_done(state,"metrics",group,"all") is not None:
                        print("Already complete:",group,flush=True)
                        continue
                    began=read_done(state,"run_info",group,"start")
                    if began is None:
                        began={"started_at":now()}
                        state.save("run_info",group,"start",began)
                    metrics=run_group(state,folder,s,data,cases,schemas,examples,suite,router,
                                      label,model,method,repeat,seed,group,began,pool_name)
                    summaries(state,folder,s)
                    print(f"  EX: {metrics['local_execution_accuracy']:.2%}",flush=True)
                    if suite:
                        print(f"  TS: {metrics['test_suite_accuracy']:.2%}",flush=True)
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

def launch(settings, experiment_name, *, default_pools=None):
    parser=argparse.ArgumentParser(description=experiment_name)
    parser.add_argument("--check",action="store_true",help="Check inputs only, no API calls")
    parser.add_argument("--pilot",action="store_true",help="100 questions, first model, one repeat, local evaluator")
    parser.add_argument("--new",action="store_true",help="Explicitly create new session even if latest is incomplete")
    from .pool_specs import add_pool_options, select_pools, validate_specs
    defaults = list(settings["pools"]) if default_pools is None else default_pools
    validate_specs(settings["pools"], ROOT)
    add_pool_options(parser, settings["pools"], defaults)
    parser.add_argument("--limit", type=int, help="Override sample size")
    parser.add_argument("--repeats", type=int, help="Override repeats")
    args=parser.parse_args()
    s=dict(settings)
    s["pools"] = select_pools(settings["pools"], defaults, args)
    if args.all_pools:
        experiment_name += "__all_pools"
    elif args.pool:
        experiment_name += "__"+"-".join(s["pools"])
    if args.pilot:
        s.update(limit=100,repeats=1,models=dict(list(s["models"].items())[:1]),evaluator="local")
        experiment_name+="_pilot"
    if args.limit is not None: s["limit"]=args.limit
    if args.repeats is not None: s["repeats"]=args.repeats
    return session(s,experiment_name=experiment_name,force_new=args.new,check_only=args.check)
