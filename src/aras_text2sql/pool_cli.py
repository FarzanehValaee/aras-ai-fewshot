"""Build immutable, independently reusable demonstration pools."""
import argparse
import os
from pathlib import Path
from collections import Counter

from .artifacts import file_hash, fingerprint, read_json, write_json
from .dataset import SpiderDataset
from .icrl import generate_icrl
from .llm import RouterClient
from .pools import conventional_pool, synthesize, rewrite
from .run_state import RunState, run_lock, read_done
from .runner import ROOT, get_call
from .reporting import calls_for, failed_calls

from .pool_specs import POOL_KINDS, validate_specs, add_pool_options, select_pools, generator_settings
LOCAL_KEYS = ("question_model", "question_temperature", "question_max_tokens", "sql_timeout", "minimum_examples")
ICRL_KEYS = LOCAL_KEYS + ("icrl_examples_per_db", "icrl_batch_size", "icrl_iterations", "icrl_max_batches_per_band")
DET_KEYS = LOCAL_KEYS + ("question_mode", "question_batch_size", "max_per_template")


def pool_input_identity(name, s, data, dbs):
    module = Path(__file__).parent
    identity = {"kind": name, "split": data.split}
    if name == "original":
        identity["train_sha256"] = file_hash(data.root/"train_spider.json")
        identity["excluded_dbs"] = dbs
        files = ["pools.py", "pool_cli.py"]
    else:
        keys = ICRL_KEYS if name == "icrl" else DET_KEYS
        identity.update(settings={k:s[k] for k in keys},
                        databases={db:file_hash(data.database(db)) for db in dbs},
                        schema={db:fingerprint(data.tables[db]) for db in dbs},
                        router_sha256=fingerprint(os.getenv("ROUTER_BASE_URL", "http://127.0.0.1:8101")))
        files = ["pool_cli.py", "sql_generator.py", "pools.py", "question_generation.py",
                 "sql_guard.py", "llm.py", "skeleton.py"]
        if name == "icrl":
            files.append("icrl.py")
    identity["generator_code"] = {f:file_hash(module/f) for f in files}
    return identity


def validate_pool(path, name, data, dbs, k=1):
    """Freeze by content; check data provenance, coverage and row integrity."""
    bundle = read_json(path)
    identity = bundle.get("identity", {})
    if bundle.get("format") != 2 or identity.get("kind") != name or identity.get("split") != data.split:
        raise ValueError(f"Wrong pool format/kind/split: {path}")
    if name == "original":
        if identity.get("train_sha256") != file_hash(data.root/"train_spider.json"):
            raise ValueError("Original pool belongs to a different Train file")
        groups = {"cross_domain": bundle.get("rows")}
    else:
        groups = {db:bundle.get("pools", {}).get(db, {}).get("rows") for db in dbs}
        for db in dbs:
            if identity.get("databases", {}).get(db) != file_hash(data.database(db)) or identity.get("schema", {}).get(db) != fingerprint(data.tables[db]):
                raise ValueError(f"Pool DB/schema mismatch: {name}/{db}")
    excluded = {r["db_id"] for r in data.records}
    for db, rows in groups.items():
        if not isinstance(rows, list) or len(rows)<k:
            raise ValueError(f"Pool {name}/{db} has fewer than k={k} examples")
        if any(not isinstance(r,dict) or not r.get("question") or not r.get("sql") or not isinstance(r.get("id"),int)
               or (r.get("db_id") in excluded or not r.get("db_id") if name=="original" else r.get("db_id")!=db)
               for r in rows):
            raise ValueError(f"Invalid rows or cross-domain violation: {path}/{db}")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate IDs: {path}/{db}")
    return bundle


def validate_variant(path, spec, data, dbs, k=1):
    bundle = validate_pool(path, spec["kind"], data, dbs, k)
    generation = bundle["identity"].get("settings", {})
    if spec["kind"] != "original":
        if generation.get("question_model") != spec.get("model"):
            raise ValueError(f"Pool generator model mismatch: {path}")
        if spec["kind"] == "deterministic" and generation.get("question_mode") != spec["question_mode"]:
            raise ValueError(f"Pool question mode mismatch: {path}")
    return bundle


def prepare_pool(settings, output, name, *, router=None, check_only=False):
    s = dict(settings)
    if name not in POOL_KINDS:
        raise ValueError(name)
    data = SpiderDataset(ROOT/s["data_dir"], s["split"])
    if data.split == "train" and name == "original":
        raise ValueError("The original pool would exclude every training database")
    dbs = sorted({row["db_id"] for row in data.records})
    output = Path(output).resolve()
    identity = pool_input_identity(name, s, data, dbs)
    if output.exists():
        bundle = validate_pool(output, name, data, dbs,s["minimum_examples"])
        if bundle["identity"] != identity:
            raise ValueError(f"Frozen pool settings/code changed: {output}. Choose a new filename to rebuild; existing pool is untouched.")
        print("Pool already complete:", output)
        return output
    if check_only:
        print("Ready to build:", output)
        return None
    work = output.parent / (output.stem + "_checkpoint")
    work.mkdir(parents=True, exist_ok=True)
    with run_lock(work):
        if output.exists():
            bundle = validate_pool(output, name, data, dbs,s["minimum_examples"])
            if bundle["identity"] != identity:
                raise ValueError("Pool identity changed")
            return output
        state = RunState(work, identity)
        needs_llm = name == "icrl" or (name == "deterministic" and s["question_mode"] != "template")
        own_router = router is None and needs_llm
        if own_router:
            token = os.getenv("ROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
            if not token:
                raise RuntimeError("Set ROUTER_API_KEY in .env")
            router = RouterClient(os.getenv("ROUTER_BASE_URL", "http://127.0.0.1:8101"), token,
                                  timeout=s["api_timeout"], connect_timeout=s["connect_timeout"])
        try:
            bundle = {"format":2, "identity":identity, "generation_settings":{k:v for k,v in s.items() if k!="pools"}}
            with state.track_time("pool"):
                if name == "original":
                    bundle["rows"] = conventional_pool(data.root/"train_spider.json", set(dbs))
                else:
                    bundle["pools"] = {}
                    for db in dbs:
                        payload = read_done(state,"pool",db,"final")
                        if payload is None:
                            def call(key, prompt):
                                result,_ = get_call(state,router,s,"pool/"+db,key,s["question_model"],prompt,question_generation=True)
                                return result
                            if name == "deterministic":
                                base = read_done(state,"pool",db,"base")
                                if base is None:
                                    base = synthesize(data,db,max_per_template=s["max_per_template"],timeout=s["sql_timeout"])
                                    state.save("pool",db,"base",base)
                                rows = rewrite(base,mode=s["question_mode"],batch_size=s["question_batch_size"],call=call)
                                payload = {"rows":rows,"base":base}
                            else:
                                payload = generate_icrl(data,db,s,call)
                            if len(payload["rows"]) < s["minimum_examples"]:
                                raise RuntimeError(f"Too few valid examples for {name}/{db}. Increase generation budget using a new pool filename.")
                            state.save("pool",db,"final",payload)
                        bundle["pools"][db] = {**payload, "calls":calls_for(state,"pool/"+db),
                                                "failures":failed_calls(state,"pool/"+db)}
                        print(f"{name}/{db}: {len(payload['rows'])} examples",flush=True)
            bundle["offline_active_seconds"] = state.active_seconds("pool")
            rows = bundle["rows"] if name=="original" else [r for d in bundle["pools"].values() for r in d["rows"]]
            bundle["summary"] = {"examples":len(rows), "by_db":dict(Counter(r["db_id"] for r in rows)),
                                 "by_difficulty":dict(Counter(r.get("difficulty","unlabeled") for r in rows))}
            if name=="original" and len(rows)<s["minimum_examples"]:
                raise ValueError("Not enough cross-domain training rows")
            write_json(output, bundle)
            validate_pool(output,name,data,dbs,s["minimum_examples"])
            print("Pool saved:",output,flush=True)
            return output
        finally:
            if own_router:
                router.close()


def launch_preparation(settings, *, default_pools=None, catalog=None):
    parser = argparse.ArgumentParser(description="Prepare and freeze pools; no evaluation")
    defaults = list(settings["pools"]) if default_pools is None else default_pools
    add_pool_options(parser, settings["pools"], defaults)
    if catalog is not None:
        parser.add_argument("--split", choices=("train", "dev", "test"), default=settings["split"])
    parser.add_argument("--check", action="store_true", help="Check data and existing pools without API calls")
    args = parser.parse_args()
    if catalog is not None and args.split != settings["split"]:
        settings = {**settings, "split": args.split, "pools": catalog(args.split)}
    validate_specs(settings["pools"], ROOT)
    selected = select_pools(settings["pools"], defaults, args)
    if settings["split"] == "train" and not args.pool:
        selected = {alias: spec for alias, spec in selected.items() if spec["kind"] != "original"}
    if settings["minimum_examples"]<1 or settings["icrl_examples_per_db"]<settings["minimum_examples"] or settings["icrl_examples_per_db"]<3 or settings["icrl_batch_size"]<1 or settings["icrl_iterations"]<0 or settings["icrl_max_batches_per_band"]<1:
        raise ValueError("Invalid ICRL generation settings")
    if not 1<=settings["question_batch_size"]<=10:
        raise ValueError("Invalid deterministic generation settings")
    for alias, spec in selected.items():
        print(f"Preparing: {alias} | model={spec.get('model') or 'none'}", flush=True)
        prepare_pool(generator_settings(settings,spec), ROOT/spec["path"], spec["kind"], check_only=args.check)
