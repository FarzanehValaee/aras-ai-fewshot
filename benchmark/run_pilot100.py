"""100-question Spider 1 Dev pilot for Methods 2, 3, 4, and 6.

Artifacts use a ``_pilot100`` suffix under ``results/<profile>/`` so a full
dev run is never overwritten. Inference, the 630-example pool guard, and
Method 6's ``cache/synthetic_pools/`` path are the notebook cells themselves.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.chdir(ROOT)

PILOT_PROFILES = (
    "baseline_clean",
    "random_clean",
    "jaccard_clean",
    "adaptive_difficulty_router",
)
PROFILE_LABELS = {
    "baseline_clean": "02 Skeleton",
    "random_clean": "03 Random",
    "jaccard_clean": "04 Jaccard",
    "adaptive_difficulty_router": "06 Router",
}
DIFFICULTIES = ("easy", "medium", "hard", "extra")
LOCAL_SPIDER = ROOT / "data" / "spider" / "spider_data"
SUFFIX = "_pilot100"


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _api_key() -> str:
    return (
        os.environ.get("ROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()


def _spider_paths(cfg: dict) -> dict[str, Path]:
    paths = cfg.get("paths") or {}
    local = {
        "dev": LOCAL_SPIDER / "dev.json",
        "tables": LOCAL_SPIDER / "tables.json",
        "database": LOCAL_SPIDER / "database",
    }
    configured = {
        "dev": Path(str(paths.get("dev") or paths.get("items") or "")),
        "tables": Path(str(paths.get("tables") or "")),
        "database": Path(str(paths.get("spider_db_dir") or "")),
    }
    resolved = {}
    for kind, candidate in local.items():
        if candidate.exists():
            resolved[kind] = candidate
        else:
            resolved[kind] = configured[kind]
    return resolved


def _missing_spider(paths: dict[str, Path]) -> list[str]:
    local = {
        "dev": LOCAL_SPIDER / "dev.json",
        "tables": LOCAL_SPIDER / "tables.json",
        "database": LOCAL_SPIDER / "database",
    }
    missing = []
    for kind, path in paths.items():
        ok = path.is_dir() if kind == "database" else path.is_file()
        if ok:
            continue
        expected = local[kind]
        if path.resolve() == expected.resolve():
            missing.append(str(expected))
        else:
            missing.append(f"{expected} (configured path also missing: {path})")
    return missing


def _slug(model: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip())
    return text.strip("._") or "model"


def _artifact_paths(profile: str, model: str) -> dict[str, Path]:
    directory = ROOT / "results" / profile
    slug = _slug(model)
    return {
        "dir": directory,
        "predictions": directory / f"predictions_{slug}{SUFFIX}.jsonl",
        "mismatches": directory / f"mismatch_cases_{slug}{SUFFIX}.json",
        "summary": directory / f"summary_{slug}{SUFFIX}.json",
    }


def _completed(path: Path, *, limit: int, model: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return (
        payload.get("pilot_complete") is True
        and int(payload.get("total_queries") or 0) == int(limit)
        and payload.get("static_pool_size") == 630
        and str(payload.get("model") or "") == model
    )


def _notebook_cells() -> dict[int, str]:
    notebook = json.loads((ROOT / "experiment_pipeline.ipynb").read_text(encoding="utf-8"))
    return {index: "".join(cell.get("source") or []) for index, cell in enumerate(notebook["cells"])}


def _prepare_config_cell(source: str, profile: str, limit: int) -> str:
    source = re.sub(r'^PROFILE = ".*"$', f'PROFILE = "{profile}"', source, count=1, flags=re.M)
    source = re.sub(
        r"^LIMIT: int \| None = .*$",
        f"LIMIT: int | None = {int(limit)}",
        source,
        count=1,
        flags=re.M,
    )
    source = re.sub(
        r"^RUN_INFERENCE = True.*$",
        "RUN_INFERENCE = False",
        source,
        count=1,
        flags=re.M,
    )
    return source


def _force_temperature_zero() -> None:
    from repro_config import load as load_repro_config

    temperature = load_repro_config()["temperature"]
    for key in list(temperature):
        temperature[key] = 0.0


def _install_call_counter():
    from data_service.clients.router import RouterClient

    calls = {"n": 0}
    original = RouterClient.complete

    def complete(self, prompt: str, **kwargs) -> str:
        calls["n"] += 1
        return original(self, prompt, **kwargs)

    RouterClient.complete = complete  # type: ignore[method-assign]
    return calls, original, RouterClient


def _exec_notebook(cells: dict[int, str], profile: str, limit: int) -> dict:
    namespace: dict = {"__name__": "__pilot__"}
    exec(compile(cells[2], "experiment_pipeline.ipynb:cell2", "exec"), namespace)
    config_cell = _prepare_config_cell(cells[4], profile, limit)
    exec(compile(config_cell, "experiment_pipeline.ipynb:cell4", "exec"), namespace)
    _force_temperature_zero()
    namespace["RUN_INFERENCE"] = False
    exec(compile(cells[6], "experiment_pipeline.ipynb:cell6", "exec"), namespace)
    exec(compile(cells[8], "experiment_pipeline.ipynb:cell8", "exec"), namespace)
    exec(compile(cells[10], "experiment_pipeline.ipynb:cell10", "exec"), namespace)
    return namespace


def _official_difficulty(namespace: dict, item: dict, gold_sql: str) -> str | None:
    try:
        from benchmark.eval_instrumentation import official_hardness

        schema = namespace["schema_map_for"](str(item.get("db_id") or ""))
        if not schema or not gold_sql:
            return None
        label = official_hardness(gold_sql, schema)
    except Exception:
        return None
    return label if label in DIFFICULTIES else None


def _run_profile(namespace: dict, items: list[dict], model: str) -> list[dict]:
    calls, original, client = _install_call_counter()
    namespace["MODEL_NAME"] = model
    rows: list[dict] = []
    try:
        for index, item in enumerate(items, start=1):
            calls["n"] = 0
            try:
                record = namespace["eval_one"](item)
            except Exception as exc:
                record = {
                    "db_id": item.get("db_id"),
                    "question": item.get("question"),
                    "gold_sql": item.get("query") or item.get("gold_sql") or "",
                    "pred_sql": "",
                    "ex": 0,
                    "score": 0,
                    "difficulty": namespace["difficulty_of"](item, str(item.get("query") or "")),
                    "error_type": "error",
                    "error": str(exc)[:300],
                    "predicted_difficulty": None,
                    "routed_method": None,
                    "routed_pool": None,
                }
            gold = str(record.get("gold_sql") or "")
            official = _official_difficulty(namespace, item, gold)
            if official:
                record["difficulty"] = official
                record["official_hardness"] = official
            record["llm_calls"] = calls["n"]
            record["model"] = model
            rows.append(record)
            mark = "ok" if record.get("ex") == 1 else record.get("error_type") or "miss"
            print(f"[{index}/{len(items)}] {record.get('db_id')} {mark} calls={calls['n']}", flush=True)
    finally:
        client.complete = original  # type: ignore[method-assign]
    return rows


def _write_outputs(namespace: dict, rows: list[dict], paths: dict[str, Path], model: str) -> dict:
    paths["dir"].mkdir(parents=True, exist_ok=True)
    with paths["predictions"].open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    namespace["write_mismatches"](paths["mismatches"], rows)
    summary = namespace["write_baseline_summary"](paths["summary"], rows)
    summary["model"] = model
    summary["pilot_complete"] = True
    summary["run_suffix"] = SUFFIX
    summary["temperature"] = 0
    summary["few_shot_k"] = 5
    summary["row_limit"] = 0
    if summary.get("static_pool_size") != 630:
        raise RuntimeError(
            f"{paths['summary']} static_pool_size is {summary.get('static_pool_size')}, expected 630"
        )
    if namespace.get("DUAL_POOL"):
        summary["router"] = _router_stats(rows)
    paths["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return summary


def _router_stats(rows: list[dict]) -> dict:
    comparable = [
        row
        for row in rows
        if row.get("predicted_difficulty") in DIFFICULTIES
        and row.get("difficulty") in DIFFICULTIES
    ]
    correct = sum(
        1 for row in comparable if row["predicted_difficulty"] == row["difficulty"]
    )
    routes = Counter(
        (
            row.get("predicted_difficulty"),
            row.get("routed_method"),
            row.get("routed_pool"),
        )
        for row in rows
    )
    calls = [int(row.get("llm_calls") or 0) for row in rows]
    return {
        "n": len(rows),
        "comparable": len(comparable),
        "router_accuracy": (correct / len(comparable)) if comparable else None,
        "routing_counts": [
            {
                "predicted_difficulty": band,
                "routed_method": method,
                "routed_pool": pool,
                "n": count,
            }
            for (band, method, pool), count in sorted(routes.items(), key=lambda item: (-item[1], str(item[0])))
        ],
        "avg_llm_calls": (sum(calls) / len(calls)) if calls else None,
    }


def _pct(values: list) -> str:
    scored = [int(value) for value in values if value in (0, 1, True, False)]
    if not scored:
        return "—"
    return f"{100.0 * sum(scored) / len(scored):.2f}%"


def _markdown(summaries: list[dict]) -> str:
    header = "| Method | Model | Overall | Easy | Medium | Hard | Extra Hard |"
    line = "| --- | --- | --- | --- | --- | --- | --- |"
    body = [header, line]
    router_lines = ["", "### Method 6 router", ""]
    for summary in summaries:
        difficulty = summary.get("difficulty") or {}
        body.append(
            "| {method} | {model} | {overall} | {easy} | {medium} | {hard} | {extra} |".format(
                method=PROFILE_LABELS.get(summary.get("profile"), summary.get("profile")),
                model=summary.get("model") or "",
                overall=_pct_from_summary(summary),
                easy=_cell(difficulty.get("easy")),
                medium=_cell(difficulty.get("medium")),
                hard=_cell(difficulty.get("hard")),
                extra=_cell(difficulty.get("extra")),
            )
        )
        router = summary.get("router")
        if router:
            accuracy = router.get("router_accuracy")
            accuracy_text = "—" if accuracy is None else f"{100.0 * accuracy:.2f}%"
            calls = router.get("avg_llm_calls")
            calls_text = "—" if calls is None else f"{calls:.2f}"
            router_lines.append(
                f"- {summary.get('model')}: router accuracy {accuracy_text} "
                f"({router.get('comparable')} comparable), "
                f"average LLM calls/query {calls_text}"
            )
            for route in router.get("routing_counts") or []:
                router_lines.append(
                    "  - {predicted_difficulty} -> {routed_method} / {routed_pool}: {n}".format(**route)
                )
    if len(router_lines) == 3:
        router_lines.append("- no Method 6 summary yet")
    return "\n".join(body + router_lines)


def _pct_from_summary(summary: dict) -> str:
    value = summary.get("EX %")
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}%"
    return "—"


def _cell(bucket: dict | None) -> str:
    if not bucket:
        return "—"
    value = bucket.get("EX %")
    count = bucket.get("n")
    if not isinstance(value, (int, float)):
        return f"— (n={count})"
    return f"{float(value):.2f}% (n={count})"


def _default_models(cfg: dict) -> list[str]:
    model = str(cfg.get("chat_model") or cfg.get("model") or "").strip()
    if not model:
        raise SystemExit("configs/repro.yaml has no chat_model or model")
    return [model]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spider 1 Dev 100-question pilot")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--profiles", default=",".join(PILOT_PROFILES))
    parser.add_argument("--models", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _load_dotenv()
    from repro_config import load as load_repro_config
    from repro_config import profile_pool_facts

    cfg = load_repro_config(refresh=True)
    profiles = [part.strip() for part in args.profiles.split(",") if part.strip()]
    unknown = [name for name in profiles if name not in PILOT_PROFILES]
    if unknown:
        raise SystemExit(f"profiles must be chosen from {PILOT_PROFILES}, got {unknown}")
    models = [part.strip() for part in args.models.split(",") if part.strip()] or _default_models(cfg)
    key = _api_key()
    spider = _spider_paths(cfg)
    missing = [] if key else ["ROUTER_API_KEY or OPENAI_API_KEY in .env"]
    missing.extend(_missing_spider(spider))

    print("profiles:", ", ".join(profiles))
    print("models:", ", ".join(models))
    print(f"limit={args.limit} few_shot_k=5 row_limit=0 temperature=0")
    print("static pool:")
    for name in profiles:
        facts = profile_pool_facts(cfg, name, ROOT)
        print(
            f"  {name}: pool_source={facts['pool_source']} "
            f"size={facts['static_pool_size']} path={facts['static_pool_path']}"
        )
        if facts["static_pool_size"] != 630:
            raise SystemExit(f"{name} did not lock the 630-example static pool")
    for model in models:
        for profile in profiles:
            summary_path = _artifact_paths(profile, model)["summary"]
            state = "resume-skip" if _completed(summary_path, limit=args.limit, model=model) else "run"
            print(f"  {state}: {summary_path.relative_to(ROOT)}")

    if missing:
        print("MISSING (inference will not start):")
        for item in missing:
            print(f"  - {item}")
        return 2
    if args.dry_run:
        print("dry-run ok")
        return 0

    cells = _notebook_cells()
    summaries = []
    dev_path = spider["dev"]
    items = json.loads(dev_path.read_text(encoding="utf-8"))
    items = [row for row in items if isinstance(row, dict)][: args.limit]
    for model in models:
        for profile in profiles:
            paths = _artifact_paths(profile, model)
            if _completed(paths["summary"], limit=args.limit, model=model):
                summaries.append(json.loads(paths["summary"].read_text(encoding="utf-8")))
                print(f"skip completed {profile} {model}")
                continue
            print(f"running {profile} model={model}", flush=True)
            namespace = _exec_notebook(cells, profile, args.limit)
            rows = _run_profile(namespace, items, model)
            summaries.append(_write_outputs(namespace, rows, paths, model))
    print()
    print(_markdown(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
