"""Orchestrate the same independent stages for notebooks, CLI, and resumed runs."""

import re
import subprocess
from pathlib import Path
from time import perf_counter

from aras_text2sql.artifacts import file_hash, fingerprint, new_run_id, write_json, write_jsonl
from aras_text2sql.config import load, use_settings
from aras_text2sql.datasets import ROOT, Dataset, catalog_from_spider, read_json
from aras_text2sql.evaluation import aligned_predictions, dataset_for_run
from aras_text2sql.evaluation.bird import export_bird, run_bird
from aras_text2sql.evaluation.local_sqlite import local_sqlite
from aras_text2sql.evaluation.spider_1 import export_test_suite, run_test_suite
from aras_text2sql.evaluation.spider_2_lite import export_sql, run_lite
from aras_text2sql.pipeline import Inference
from aras_text2sql.prompts import PROMPT_VERSION
from aras_text2sql.pool import Pools, profile_settings
from aras_text2sql.reporting import report
from aras_text2sql.retrieval import inspect
from aras_text2sql.run_state import RunState, run_lock


def code_version():
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        commit = git.stdout.strip() if git.returncode == 0 else None
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except FileNotFoundError:
        commit, dirty = None, None
    root = Path(__file__).resolve().parent
    hashes = {path.relative_to(root).as_posix(): file_hash(path) for path in root.rglob("*.py")}
    generation = {name: digest for name, digest in hashes.items()
                  if not name.startswith(("audit/", "evaluation/")) and name != "reporting.py"}
    return {"commit": commit, "dirty": dirty, "source_sha256": fingerprint(hashes),
            "prediction_source_sha256": fingerprint(generation)}


class Experiment:
    @classmethod
    def from_run(cls, folder, *, router=None, retry_failed=False):
        """Reopen a run using its recorded arguments and the current inputs."""
        folder = Path(folder).resolve()
        saved = read_json(folder / "manifest.json")
        settings = load(saved.get("config_path"))
        dataset = Dataset(saved["dataset"], saved["split"], evidence=saved.get("evidence", False),
                          subset=saved.get("subset"), root=saved.get("dataset_root", ROOT))
        return cls(dataset, saved["profiles"], **saved["parameters"], model=saved["model"],
                   router=router, resume=folder, retry_failed=retry_failed, settings=settings,
                   capture_prompts=saved.get("inference_settings", {}).get("capture_prompts", False),
                   pools_from=saved.get("pools_from"), base_pools_from=saved.get("base_pools_from"))

    def __init__(self, dataset, profiles, *, limit=None, db_id=None, model=None, router=None,
                 output_root=ROOT / "results", pools_from=None, base_pools_from=None, resume=None, retry_failed=False,
                 settings=None, capture_prompts=False):
        self.dataset = dataset
        self.router = router
        config = settings or load()
        self.config = config
        self.capture_prompts = capture_prompts
        self.config_hash = config["config_hash"]
        self.config_path = config["config_path"]
        self.parameters = {"limit": limit, "db_id": db_id}
        self.model = model or config["chat_model"]
        self.inference_settings = {key: config[key] for key in ("temperature", "k_cap", "mixed_band_cap", "similarity", "inference", "max_tokens")}
        self.inference_settings["sql_timeout"] = config["sql_timeout"]
        self.inference_settings["capture_prompts"] = capture_prompts
        if router is not None and getattr(router, "base_url", None):
            self.inference_settings["router_url_sha256"] = fingerprint(router.base_url)
            self.inference_settings["router_max_retries"] = router.max_retries
            self.inference_settings["router_timeout"] = str(router.timeout)
        profiles = tuple(profiles)
        if not profiles or any(not re.fullmatch(r"[A-Za-z0-9_]+", name) for name in profiles):
            raise ValueError("Expected one or more valid profile names.")
        self.settings = {name: profile_settings(name, config) for name in profiles}
        self.cases = dataset.cases(limit=limit, db_id=db_id)
        self.question_ids = [dataset.question_id(case["db_id"], case["row_index"]) for case in self.cases]
        self.pool_stats = {}
        self.pools_from = Path(pools_from).resolve() if pools_from else None
        self.base_pools_from = Path(base_pools_from).resolve() if base_pools_from else None
        if self.pools_from and self.base_pools_from:
            raise ValueError("Choose either saved text variants or a saved SQL base.")
        self.retry_failed = retry_failed
        self.state = None
        self.code = code_version()
        self.signature = self._signature()
        if resume:
            self.folder = Path(resume).resolve()
            if not (self.folder / "state.sqlite3").is_file():
                raise ValueError("Resume requires a run with state.sqlite3.")
        else:
            self.folder = Path(output_root).resolve() / dataset.name / (dataset.subset or dataset.split) / new_run_id()
            self.folder.mkdir(parents=True, exist_ok=False)
        self.pools = Pools(dataset, router=router, output=self.folder / "pools", saved_run=self.pools_from,
                           base_run=self.base_pools_from, retry_failed=retry_failed)
        root = Path(__file__).resolve().parent
        self.pool_code = {key: file_hash(root / path) for key, path in
                          {"synthesis": "sql_generator.py", "rephrase": "question_generation.py"}.items()}
        self.pools.validate_origin(self.model, PROMPT_VERSION, self.pool_code, self.signature["inputs"])

    def _signature(self):
        paths = self.dataset.paths
        inputs = {"tables": file_hash(paths.tables)} if paths.tables.is_file() else {}
        if any(case.get("dialect", "sqlite") != "sqlite" for case in self.cases):
            raise ValueError("Cloud execution is unavailable. Select the sqlite subset.")
        for db_id in dict.fromkeys(case["db_id"] for case in self.cases):
            inputs[f"db:{db_id}"] = file_hash(self.dataset.database(db_id))
        for settings in self.settings.values():
            if settings["pool_source"] == "static":
                path = settings["pool"]
                inputs[f"pool:{path}"] = file_hash(ROOT / path)
        if self.pools_from:
            inputs["saved_pools_manifest"] = file_hash(self.pools_from / "manifest.json")
        if self.base_pools_from:
            inputs["saved_base_manifest"] = file_hash(self.base_pools_from / "manifest.json")
        return {
            "dataset": self.dataset.name, "split": self.dataset.split, "model": self.model,
            "subset": self.dataset.subset, "evidence": self.dataset.evidence,
            "profiles": list(self.settings), "profile_settings": self.settings,
            "questions": fingerprint(self.cases), "inputs": inputs,
            "prompt_and_code": self.code["prediction_source_sha256"], "inference": self.inference_settings,
            "router_adapter": type(self.router).__name__ if self.router is not None else None,
            "pool_origin": str(self.pools_from or self.base_pools_from) if self.pools_from or self.base_pools_from else None,
        }

    def _open_state(self):
        self.state = RunState(self.folder, self.signature)
        self.pools.state = self.state

    def pool(self, name, db_id):
        settings = self.settings[name]
        if self.router is not None and settings["rephrase"]:
            from aras_text2sql.llm import use_chat_model

            with use_chat_model(self.model):
                pool = self.pools.get(settings, db_id)
        else:
            pool = self.pools.get(settings, db_id)
        key = db_id if settings["pool_source"] == "in_domain_deterministic" else settings["pool_source"]
        _ = pool.examples  # prepare example features once per pool, before prediction
        digest = pool.stats.get("sha256")
        if digest and pool.rows:
            feature_path = self.folder / "pool_features" / f"{digest}.json"
            if not feature_path.exists():
                write_json(feature_path, pool.feature_rows())
        self.pool_stats.setdefault(name, {})[key] = pool.stats
        return pool

    def build_pools(self):
        with run_lock(self.folder), use_settings(self.config):
            self._open_state()
            self.manifest("build-pool", complete=False)
            self._build_pools()
            return self.manifest("build-pool")

    def _build_pools(self):
        db_ids = tuple(dict.fromkeys(case["db_id"] for case in self.cases))
        for name, settings in self.settings.items():
            targets = db_ids if settings["pool_source"] == "in_domain_deterministic" else db_ids[:1]
            for db_id in targets:
                self.pool(name, db_id)

    def manifest(self, operation, *, complete=True):
        write_json(self.folder / "config.json", self.config)
        write_json(self.folder / "manifest.json", {
            "format_version": 3, "operation": operation, "run_id": self.folder.name,
            "dataset": self.dataset.name, "split": self.dataset.split, "dataset_root": str(self.dataset.root),
            "subset": self.dataset.subset, "evidence": self.dataset.evidence, "release": self.dataset.config["release"],
            "external_knowledge_used": False if self.dataset.name == "spider_2_lite" else None,
            "model": self.model, "settings_hash": self.config_hash, "config_path": self.config_path,
            "parameters": self.parameters, "inference_settings": self.inference_settings,
            "router_adapter": type(self.router).__name__ if self.router is not None else None,
            "profiles": self.settings, "seed": next(iter(self.settings.values()))["seed"],
            "question_count": len(self.cases), "question_set_sha256": fingerprint(self.cases),
            "question_ids": self.question_ids,
            "prompt_version": PROMPT_VERSION,
            "pool_code": self.pool_code,
            "case_fields": list(self.cases[0]), "pools": self.pool_stats,
            "pools_from": str(self.pools_from) if self.pools_from else None,
            "base_pools_from": str(self.base_pools_from) if self.base_pools_from else None,
            "code": self.code, "input_sha256": self.signature["inputs"],
            "completed": complete, "jobs": self.state.counts() if self.state else {},
        })
        return self.folder

    def inspect(self, draft_sql=None):
        with run_lock(self.folder), use_settings(self.config):
            self._open_state()
            self.manifest("inspect-retrieval", complete=False)
            self._build_pools()
            schemas = self.dataset.schemas({case["db_id"] for case in self.cases})
            catalogs = {db_id: catalog_from_spider(schema)[0] for db_id, schema in schemas.items()}
            for name, settings in self.settings.items():
                rows = []
                for case in self.cases:
                    db_id = case["db_id"]
                    pool = self.pool(name, db_id)
                    rows.append({
                        **case, "question_id": self.dataset.question_id(db_id, case["row_index"]),
                        **inspect(case["question"], pool, strategy=settings["strategy"],
                                  k=settings["k"], seed=settings["seed"], draft_sql=draft_sql,
                                  catalog=catalogs[db_id]),
                    })
                write_json(self.folder / name / "retrieval.json", rows)
            return self.manifest("inspect-retrieval")

    def predict(self):
        if self.router is None:
            raise ValueError("Prediction requires a live or simulated Router.")
        with run_lock(self.folder), use_settings(self.config):
            self._open_state()
            self.state.schedule("predict", ((name, key) for name in self.settings for key in self.question_ids))
            self.manifest("predict", complete=False)
            self._build_pools()
            if any(stats["mode"] == "offline_template_preview" for group in self.pool_stats.values()
                   for stats in group.values()):
                raise ValueError("Live prediction with rephrasing requires a pool built with --router.")
            inference = Inference(self.dataset, model=self.model, router=self.router, capture_prompts=self.capture_prompts,
                                  db_ids={case["db_id"] for case in self.cases})
            for name, settings in self.settings.items():
                self._predict_profile(name, settings, inference)
            return self.manifest("predict")

    def _predict_profile(self, name, settings, inference):
        rows = []
        try:
            for qid, case in zip(self.question_ids, self.cases, strict=True):
                db_id = case["db_id"]
                status, result = self.state.get("predict", name, qid)
                if status in {None, "pending"} or (status == "failed" and self.retry_failed):
                    result = inference.predict(case, self.pool(name, db_id), settings)
                    status = "failed" if result.get("error_kind") == "infrastructure" else "done"
                    self.state.save("predict", name, qid, result, status=status)
                rows.append(result)
                # SQLite is the durable checkpoint; JSONL is exported after the profile.
        finally:
            if rows:
                write_jsonl(self.folder / "predictions" / f"{name}.jsonl", rows)
                write_jsonl(self.folder / "retrieval" / f"{name}.jsonl", [
                    {key: row.get(key) for key in ("question_id", "draft_sql", "fewshot_ids", "selection")} for row in rows])
                write_jsonl(self.folder / "errors" / f"{name}.jsonl", [row for row in rows if row.get("error")])
            self.manifest("predict", complete=False)


def score(run, *, evaluator=None, dataset=None, split=None, export_only=False, suite_dir=None, suite_databases=None):
    run = Path(run).resolve()
    with run_lock(run):
        return _score(run, evaluator, dataset, split, export_only, suite_dir, suite_databases)


def _score(run, evaluator, dataset, split, export_only, suite_dir, suite_databases):
    data = dataset_for_run(run, dataset, split)
    evaluator = evaluator or data.config["evaluator"]
    allowed = {"spider_1": {"local_sqlite", "spider_test_suite"},
               "bird": {"bird_local_sqlite", "bird_execution"},
               "spider_2_lite": {"spider_2_lite_export", "spider_2_lite"}}
    if evaluator not in allowed[data.name]:
        raise ValueError(f"Unsupported evaluator {evaluator!r} for {data.name}.")
    if export_only and evaluator not in {"spider_test_suite", "bird_execution", "spider_2_lite_export", "spider_2_lite"}:
        raise ValueError("This evaluator has no submission export.")
    aligned, references, hashes = aligned_predictions(run, data)
    state = RunState(run) if (run / "state.sqlite3").is_file() else None
    stage = f"{evaluator}_export" if export_only and not evaluator.endswith("_export") else evaluator
    folder = run / "scores" / stage / new_run_id()
    folder.mkdir(parents=True, exist_ok=False)
    if evaluator in {"local_sqlite", "bird_local_sqlite"}:
        dbs = {row["db_id"] for rows in aligned.values() for row in rows}
        inputs = fingerprint([file_hash(data.paths.questions), {db: file_hash(data.database(db)) for db in dbs},
                              file_hash(Path(local_sqlite.__code__.co_filename))])
    for profile, rows in aligned.items():
        start = perf_counter()
        out = folder / profile
        if evaluator.startswith("spider_2_lite"):
            missing = export_sql(out, rows)
            export_path = folder / f"{profile}_export.json"
            export_info = {
                "instances": len(rows), "exported": len(rows) - len(missing), "missing_instances": missing,
                "official_evaluation_run": False,
            }
            write_json(export_path, export_info)
            if export_only or evaluator == "spider_2_lite_export":
                continue
            summary = run_lite(out, rows, data, suite_dir)
            write_json(export_path, {**export_info, "official_evaluation_run": True})
        elif evaluator in {"local_sqlite", "bird_local_sqlite"}:
            out.mkdir()
            details, summary = local_sqlite(data, rows, references, state=state,
                                            checkpoint=f"{evaluator}:{profile}:{inputs}:{hashes[profile]}")
            write_jsonl(out / "scores.jsonl", details)
            write_jsonl(run / "scores" / evaluator / f"{profile}.jsonl", details)
        elif evaluator == "bird_execution":
            export_bird(out, rows, references)
            if export_only:
                continue
            summary = run_bird(out, rows, references, data, suite_dir)
        else:
            export_test_suite(out, rows, references)
            if export_only:
                continue
            summary = run_test_suite(out, rows, references,
                                     suite_dir=suite_dir or data.root / data.config["evaluator_dir"],
                                     databases=suite_databases)
        summary.update(prediction_sha256=hashes[profile], evaluation_seconds=round(perf_counter() - start, 6))
        write_json(out / "summary.json", summary)
        if evaluator not in {"local_sqlite", "bird_local_sqlite"}:
            write_jsonl(run / "scores" / evaluator / f"{profile}.jsonl", [summary])
    write_json(folder / "batch.json", {"evaluator": stage, "profiles": list(aligned),
               "jobs": state.counts() if state else {}})
    return folder


def run_group(experiment, *, evaluator=None, suite_dir=None, suite_databases=None):
    run = experiment.predict()
    score(run, evaluator=evaluator, suite_dir=suite_dir, suite_databases=suite_databases)
    report(run)
    return run
