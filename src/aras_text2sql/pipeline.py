"""Research inference: optional plan, draft, retrieve, generate, validate, repair."""

import os
import sqlite3
from dataclasses import dataclass
from time import perf_counter

from aras_text2sql.question_generation import items_to_examples
from aras_text2sql.config import load, read_yaml

from aras_text2sql.datasets import ROOT, catalog_from_spider, schema_description
from aras_text2sql.retrieval import select
from aras_text2sql.llm import DownstreamError, use_chat_model
from aras_text2sql.database import execute
from aras_text2sql.prompts import sql_prompt, repair_prompt
from aras_text2sql.sql_guard import sanitize_agent_sql_input, validate_sql, _extract_from_tables
from aras_text2sql.planner import plan_question
from aras_text2sql.schema_slice import slice_schema
from aras_text2sql.ranking_intent import question_rank_direction, wants_ranking


@dataclass
class Source:
    title: str
    description: str
    schema_description: str
    column_catalog: dict
    meta: dict
    db_engine: str = "sqlite"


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
    from aras_text2sql.llm import RouterClient

    settings = read_yaml(ROOT / "configs" / "models.yaml")["router"]
    return RouterClient(
        base_url=os.environ.get("ROUTER_BASE_URL", settings["base_url"]), token=token,
        connect_timeout=float(os.environ.get("REQUEST_CONNECT_TIMEOUT") or settings["connect_timeout"]),
        read_timeout=float(os.environ.get("REQUEST_READ_TIMEOUT") or settings["read_timeout"]),
        max_retries=int(os.environ.get("ROUTER_MAX_RETRIES") or settings["max_retries"]),
    )


DRAFT_STRATEGIES = frozenset({"full", "global_skeleton", "class_only_random", "hybrid_skeleton_jaccard"})


def generate_sql(router, question, schema, examples=(), **kwargs):
    """A single model call; never return a memorized demonstration directly."""
    prompt = sql_prompt(question, schema, examples, **kwargs)
    return sanitize_agent_sql_input(router.complete(prompt, temperature=load()["temperature"]["sql"], max_tokens=load()["max_tokens"]))


def validate_prediction(database, sql, *, dialect="sqlite"):
    """Validate and execute read-only SQL; preserve the generated query verbatim."""
    ok, error = validate_sql(sql, dialect=dialect)
    if not ok:
        return "blocked", error
    try:
        execute(database, sql, timeout=load()["sql_timeout"])
    except sqlite3.Error as exc:
        return "error", str(exc)
    return "executed", ""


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
            joins = [f'{t["table"]}.{fk["column"]} = {fk["references_table"]}.{fk["references_column"]}'
                     for t in tables for fk in t.get("foreign_keys", [])]
            schema = schema_description(catalog) + "\nForeign keys:\n" + "\n".join(joins)
            self.sources[db_id] = Source(db_id, "", schema, catalog, {"db_id": db_id, "tables": tables})
        return self.sources[db_id]

    def predict(self, case, pool, profile):
        if profile["strategy"] == "gold_class_oracle":
            raise ValueError("Gold-oracle retrieval is not allowed in prediction.")
        # Only these input fields are used by generation. Gold references stay in evaluation.
        question, db_id = case["question"], case["db_id"]
        source = self.source(db_id)
        cfg = load()
        options = cfg["inference"]
        examples = pool.examples if profile["k"] else []
        router = PromptRecorder(self.router)
        dialect = case.get("dialect") or "sqlite"
        evidence = case.get("evidence") or ""
        schema = (slice_schema(source, question) or source.schema_description) if options["schema_slicing"] else source.schema_description
        start = perf_counter()
        draft = None
        picked = []
        selection = {}
        sql = ""
        status, error, error_kind = "no_sql", "", ""
        attempted, fixed, execution_failed = False, False, False
        try:
            with use_chat_model(self.model):
                plan = plan_question(question, schema=schema, history=evidence, router=router) if options["planner"] else None
                plan_text = "\n".join(plan.plan_steps + plan.assumptions) if plan and not plan.used_heuristic else ""
                rank = question_rank_direction(question, plan) if options["ranking_hint"] else None
                hint = f"Ranking intent: ORDER BY {rank.upper()}." if rank and wants_ranking(question, plan) else ""
                args = dict(dialect=dialect, evidence=evidence, plan=plan_text, ranking_hint=hint)
                # Random, Jaccard and zero-shot never request a draft.
                if examples and profile["strategy"] in DRAFT_STRATEGIES:
                    draft = generate_sql(router, question, schema, **args)
                if examples:
                    picked, selection = select(question, examples, strategy=profile["strategy"],
                                               k=profile["k"], seed=profile.get("seed", cfg["seed"]), draft_sql=draft,
                                               catalog=source.column_catalog)
                if picked and options["schema_slicing"]:
                    extra_tables = set().union(*(_extract_from_tables(ex.ideal_sql) for ex in picked))
                    if extra_tables:
                        schema = slice_schema(source, question, extra_tables=extra_tables) or source.schema_description
                # Reuse a draft only if no examples were found; it was generated by the model.
                sql = draft if draft and not picked else generate_sql(router, question, schema, picked, **args)
                status, error = validate_prediction(self.dataset.database(db_id), sql, dialect=dialect)
                execution_failed = status == "error"
                if error and options["repair"]:
                    attempted = True
                    prompt = repair_prompt(question, schema, sql, error, dialect=dialect, evidence=evidence)
                    sql = sanitize_agent_sql_input(router.complete(prompt, temperature=cfg["temperature"]["sql"], max_tokens=cfg["max_tokens"]))
                    status, error = validate_prediction(self.dataset.database(db_id), sql, dialect=dialect)
                    fixed = status == "executed"
                    execution_failed |= status == "error"
                error_kind = "" if status == "executed" else "model_output"
        except DownstreamError as exc:
            status, error, error_kind = "infrastructure_error", str(exc), "infrastructure"
        return {
            **{key: value for key, value in case.items() if key not in {"gold_sql", "query", "SQL"}},
            "question_id": self.dataset.question_id(db_id, case["row_index"]),
            "pred_sql": sql, "draft_sql": draft, "fewshot_ids": [ex.id for ex in picked],
            "fewshot_retrieved": len(picked), "selection": selection, "status": status,
            "execution_failed": execution_failed, "sql_retry_attempted": attempted, "sql_retry_fixed": fixed,
            "error": error, "error_kind": error_kind, "duration_seconds": round(perf_counter()-start, 6),
            "llm_calls": len(router.prompts),
            **({"prompts": router.prompts} if self.capture_prompts else {}),
        }
