"""Turn deterministic SQL into natural English questions.

RingSQL / OmniSQL style: several phrasings, exact filter values, no invented
columns, and an explicit top-N only when the SQL has LIMIT N. Offline runs and
the no-rephrase ablation keep ``template_question``. Pools are cached per
database under ``cache/synthetic_pools/``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

logger = logging.getLogger(__name__)

DEFAULT_STYLES: tuple[str, ...] = (
    "concise",
    "conversational",
    "analytical",
    "implicit_column",
)
_STYLE_NOTES = {
    "concise": "Write one short direct question.",
    "conversational": "Write the question the way a person would ask an analyst.",
    "analytical": "Name the comparison, aggregation, or ranking that the SQL actually computes.",
    "implicit_column": (
        "Ask for the answer in natural language. Do not recite every selected "
        "column when the intent is already clear, and do not add columns."
    ),
}
_NON_LATIN = re.compile("[" + chr(0x0600) + "-" + chr(0x06FF) + "]")
_LIMIT = re.compile(r"\blimit\s+(\d+)\b", re.I)
_FAKE_LIMIT = re.compile(r"\b(?:top|bottom|first|last|limit)\s+\d+\b", re.I)
_QUOTED = re.compile(r"'((?:[^']|'')*)'")
_CMP_NUM = re.compile(r"(?:=|>|<|>=|<=)\s*(-?\d+(?:\.\d+)?)")

ROOT = Path(__file__).resolve().parents[2]


def pool_cache_path(
    db_id: str,
    *,
    use_llm_rephrase: bool,
    cache_dir: str | Path | None = None,
) -> Path:
    folder = Path(cache_dir) if cache_dir else ROOT / "cache" / "synthetic_pools"
    name = f"{db_id}.json" if use_llm_rephrase else f"{db_id}_no_rephrase.json"
    return folder / name


def rephrase_sql_to_questions(
    sql_items: Sequence[dict],
    schema_summary: str,
    router_client: Any = None,
    styles: Sequence[str] = DEFAULT_STYLES,
    *,
    use_llm_rephrase: bool = True,
    db_id: str = "",
    cache_dir: str | Path | None = None,
    batch_size: int = 8,
) -> list[dict]:
    """Return pool rows with a natural ``user_question`` for each SQL.

    ``use_llm_rephrase=False`` keeps the deterministic ``template_question``
    and writes ``<db_id>_no_rephrase.json``. A missing router client does not
    write the LLM cache, so a later run can still call the model.
    """
    items = [dict(row) for row in sql_items]
    resolved_id = str(db_id or (items[0].get("db_id") if items else "") or "").strip()
    cache_path = (
        pool_cache_path(resolved_id, use_llm_rephrase=use_llm_rephrase, cache_dir=cache_dir)
        if resolved_id
        else None
    )
    if cache_path is not None and cache_path.is_file():
        cached = _load_cache(cache_path)
        if cached is not None:
            return cached

    style_cycle = tuple(styles) or DEFAULT_STYLES
    if not use_llm_rephrase or router_client is None:
        for row in items:
            question = str(row.get("template_question") or row.get("user_question") or "").strip()
            row["user_question"] = question
            row["rephrase_style"] = "template"
            row["llm_rephrased"] = False
        if cache_path is not None and not use_llm_rephrase:
            _save_cache(cache_path, resolved_id, False, items)
        return items

    size = max(1, min(10, int(batch_size)))
    for batch_index, start in enumerate(range(0, len(items), size)):
        batch = items[start : start + size]
        style = style_cycle[batch_index % len(style_cycle)]
        questions = _rephrase_batch(batch, schema_summary, router_client, style)
        for row, question in zip(batch, questions, strict=True):
            row["user_question"] = question
            row["rephrase_style"] = style if question != row.get("template_question") else "template"
            row["llm_rephrased"] = question != str(row.get("template_question") or "")

    if cache_path is not None:
        _save_cache(cache_path, resolved_id, True, items)
    return items


def build_in_domain_pool(
    db_id: str,
    *,
    sqlite_path: str | Path | None = None,
    tables_entry: dict | None = None,
    conn: Any = None,
    router_client: Any = None,
    use_llm_rephrase: bool = True,
    styles: Sequence[str] = DEFAULT_STYLES,
    cache_dir: str | Path | None = None,
    timeout_seconds: float = 2.0,
) -> list[dict]:
    """Synthesize one database, rephrase or keep templates, and cache the pool."""
    from data_service.agent.deterministic_sql import prepare_schema, schema_summary, synthesize_sql

    items = synthesize_sql(
        db_id=db_id,
        conn=conn,
        sqlite_path=sqlite_path,
        tables_entry=tables_entry,
        timeout_seconds=timeout_seconds,
    )
    schema = prepare_schema(conn=conn, sqlite_path=sqlite_path, tables_entry=tables_entry)
    summary = schema_summary(schema)
    return rephrase_sql_to_questions(
        items,
        summary,
        router_client,
        styles=styles,
        use_llm_rephrase=use_llm_rephrase,
        db_id=db_id,
        cache_dir=cache_dir,
    )


def items_to_examples(items: Sequence[dict]) -> list[SimpleNamespace]:
    """Pool rows shaped like the notebook few-shot objects."""
    examples: list[SimpleNamespace] = []
    for index, row in enumerate(items, start=1):
        question = str(row.get("user_question") or row.get("template_question") or "").strip()
        sql = str(row.get("ideal_sql") or row.get("sql") or "").strip()
        if not question or not sql:
            continue
        examples.append(
            SimpleNamespace(
                id=int(row.get("id") or index),
                user_question=question,
                ideal_sql=sql,
                priority=int(row.get("priority") or 100),
                is_active=True,
                db_id=str(row.get("db_id") or ""),
                official_hardness=row.get("difficulty") or row.get("official_hardness"),
                skeleton=row.get("skeleton") or "",
                tables_used=list(row.get("tables_used") or []),
                template_question=str(row.get("template_question") or ""),
            )
        )
    return examples


def _rephrase_batch(
    batch: Sequence[dict],
    schema_summary: str,
    router_client: Any,
    style: str,
) -> list[str]:
    fallbacks = [str(row.get("template_question") or "").strip() for row in batch]
    prompt = _prompt(batch, schema_summary, style)
    for _attempt in range(2):
        try:
            raw = _complete(router_client, prompt)
        except Exception as exc:
            logger.warning("SQL rephrase call failed: %s", exc)
            raw = ""
        parsed = _questions_from_text(raw, len(batch))
        if parsed is None:
            prompt = _prompt(batch, schema_summary, style, remind=True)
            continue
        cleaned: list[str] = []
        for row, question in zip(batch, parsed, strict=True):
            sql = str(row.get("sql") or row.get("ideal_sql") or "")
            if _accept_question(sql, question):
                cleaned.append(question.strip())
            else:
                cleaned.append(str(row.get("template_question") or "").strip())
        return cleaned
    return fallbacks


def _prompt(
    batch: Sequence[dict],
    schema_summary: str,
    style: str,
    *,
    remind: bool = False,
) -> str:
    note = _STYLE_NOTES.get(style, _STYLE_NOTES["concise"])
    lines = [
        "Rewrite each SQL query as one natural English question for a text-to-SQL dataset.",
        "Rules:",
        "- English only.",
        "- Keep every filter value exactly as written, including letter case, such as 'France' or 'yes'.",
        "- Do not ask for columns the SQL does not return.",
        "- If the SQL has LIMIT N, say that exact N (for example top 3). If it has no LIMIT, do not invent one.",
        f"- Style ({style}): {note}",
        "Return JSON only, with this shape: {\"questions\": [\"...\", \"...\"]}.",
        "The list must have one question per SQL, in the same order.",
    ]
    if remind:
        lines.append("The previous reply was not valid JSON. Return only the JSON object.")
    lines.append("")
    lines.append("Schema:")
    lines.append(schema_summary or "(schema unavailable)")
    lines.append("")
    lines.append("SQL queries:")
    for index, row in enumerate(batch, start=1):
        lines.append(f"{index}. {row.get('sql') or row.get('ideal_sql')}")
    return "\n".join(lines)


def _complete(router_client: Any, prompt: str) -> str:
    if hasattr(router_client, "complete"):
        return str(router_client.complete(prompt) or "")
    if hasattr(router_client, "chat"):
        payload = router_client.chat(prompt=prompt)
        if isinstance(payload, str):
            return payload
        if isinstance(payload, dict):
            choices = payload.get("choices") or []
            if choices:
                message = (choices[0] or {}).get("message") or {}
                content = message.get("content")
                if isinstance(content, str):
                    return content
        return str(payload or "")
    raise TypeError("router_client must provide complete() or chat()")


def _questions_from_text(text: str, expected: int) -> list[str] | None:
    data = _extract_json(text)
    questions: list[Any] | None = None
    if isinstance(data, dict):
        for key in ("questions", "items", "rewrites"):
            value = data.get(key)
            if isinstance(value, list):
                questions = value
                break
    elif isinstance(data, list):
        questions = data
    if questions is None or len(questions) != expected:
        return None
    rendered = [str(item).strip() for item in questions]
    if any(not item for item in rendered):
        return None
    return rendered


def _extract_json(text: str) -> Any:
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = raw.find(opener)
        if start < 0:
            continue
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(raw)):
            ch = raw[index]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(raw[start : index + 1])
                    except json.JSONDecodeError:
                        return None
        del closer
    return None


def _accept_question(sql: str, question: str) -> bool:
    text = (question or "").strip()
    if not text or _NON_LATIN.search(text):
        return False
    if not _limit_ok(sql, text):
        return False
    for literal in _QUOTED.findall(sql or ""):
        literal = literal.replace("''", "'")
        if literal and literal not in text and f"'{literal}'" not in text:
            return False
    sql_wo_limit = _LIMIT.sub(" ", sql or "")
    for number in _CMP_NUM.findall(sql_wo_limit):
        if number not in text:
            return False
    return True


def _limit_ok(sql: str, question: str) -> bool:
    match = _LIMIT.search(sql or "")
    if match:
        return match.group(1) in question
    return _FAKE_LIMIT.search(question) is None


def _load_cache(path: Path) -> list[dict] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    rows = payload.get("items") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        return None
    if not all(isinstance(row, dict) and (row.get("sql") or row.get("ideal_sql")) for row in rows):
        return None
    return [dict(row) for row in rows]


def _save_cache(path: Path, db_id: str, use_llm_rephrase: bool, items: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "db_id": db_id,
        "use_llm_rephrase": bool(use_llm_rephrase),
        "items": list(items),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
