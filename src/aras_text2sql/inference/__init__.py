"""Run the service pipeline on Spider without ORM queries or reference SQL."""

import os
from dataclasses import dataclass
from time import perf_counter

from aras_text2sql.pools.rephrase import items_to_examples
from ..config import load

from ..datasets import ROOT, catalog_from_spider, schema_description
from ..retrieval import select


@dataclass
class Source:
    title: str
    description: str
    schema_description: str
    column_catalog: dict
    meta: dict
    db_engine: str = "mysql"


class PromptRecorder:
    def __init__(self, router):
        self.router = router
        self.prompts = []

    def complete(self, prompt, **options):
        self.prompts.append(prompt)
        return self.router.complete(prompt, **options)


def load_environment(*, refresh_router=False):
    from dotenv import dotenv_values, load_dotenv

    path = ROOT / ".env"
    load_dotenv(path)
    if refresh_router and path.is_file():
        values = dotenv_values(path)
        for name in ("ROUTER_BASE_URL", "ROUTER_API_KEY", "SPIDER_CHAT_MODEL"):
            if values.get(name) is not None:
                os.environ[name] = values[name]


def configured_router():
    load_environment()
    token = os.environ.get("ROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    if not token:
        raise RuntimeError("Set ROUTER_API_KEY in the project .env to run live inference.")
    from aras_text2sql.inference.router import RouterClient

    return RouterClient(
        base_url=os.environ.get("ROUTER_BASE_URL", "http://127.0.0.1:8101"), token=token,
        connect_timeout=float(os.environ.get("REQUEST_CONNECT_TIMEOUT") or 5),
        read_timeout=float(os.environ.get("REQUEST_READ_TIMEOUT") or 120),
        max_retries=int(os.environ.get("ROUTER_MAX_RETRIES") or 0),
    )


class Inference:
    def __init__(self, dataset, *, model, router, db_ids=None, capture_prompts=False):
        self.dataset = dataset
        self.model = model
        self.router = router
        self.capture_prompts = capture_prompts
        self.schemas = dataset.schemas(db_ids)
        self.sources = {}

    def source(self, db_id):
        if db_id not in self.sources:
            catalog, tables, _ = catalog_from_spider(self.schemas[db_id])
            self.sources[db_id] = Source(
                title=db_id, description=f"Notebook source for {db_id}",
                schema_description=schema_description(catalog),
                meta={"db_id": db_id, "tables": tables}, column_catalog=catalog,
            )
        return self.sources[db_id]

    def predict(self, case, pool, profile):
        from aras_text2sql.inference.predict import run_query

        if profile["strategy"] == "gold_class_oracle":
            raise ValueError("Live inference requires a retrieval strategy independent of gold labels.")
        db_id = case["db_id"]
        source = self.source(db_id)
        examples = items_to_examples(pool.rows) if profile["k"] else []
        selection = {}

        def selector(source, question, *, examples, draft_sql, exclude):
            picked, evidence = select(
                question, examples, strategy=profile["strategy"], k=profile["k"],
                seed=profile["seed"], draft_sql=draft_sql, catalog=source.column_catalog,
            )
            selection.update({key: value for key, value in evidence.items() if key != "gold_hardness"})
            return picked

        start = perf_counter()
        router = PromptRecorder(self.router) if self.capture_prompts else self.router
        result = run_query(
            source=source, question=case["question"], router=router,
            history=[{"role": "Benchmark evidence", "content": case["evidence"]}] if case.get("evidence") else None,
            options={"model": self.model, "sql_timeout": load()["sql_timeout"],
                     "prompt_dialect": case.get("dialect")},
            fewshot_examples=examples, fewshot_selector=selector,
            database=self.dataset.database(db_id),
        )
        elapsed = perf_counter() - start
        meta = result.get("metadata", {})
        queries = result.get("queries", [])
        final = queries[-1] if queries else {}
        if meta.get("fewshot"):
            selection = {"selection_strategy": "exact_question_match"}
        return {
            **case,
            "question_id": self.dataset.question_id(db_id, case["row_index"]),
            "pred_sql": final.get("sql") or "",
            "draft_sql": meta.get("draft_sql"),
            "fewshot_ids": meta.get("fewshot_ids", []),
            "fewshot_retrieved": meta.get("fewshot_retrieved", 0),
            "selection": selection,
            "status": final.get("status") or "no_sql",
            "execution_failed": any(query.get("status") == "error" for query in queries),
            "sql_retry_attempted": bool(meta.get("sql_retry_attempted")),
            "sql_retry_fixed": bool(meta.get("sql_retry_fixed")),
            "error": final.get("error") or meta.get("error") or "",
            "error_kind": meta.get("error_kind") or ("" if final.get("status") == "executed" else "model_output"),
            "duration_seconds": round(elapsed, 6),
            **({"prompts": router.prompts} if self.capture_prompts else {}),
        }
