"""Turn deterministic SQL into natural English questions.

RingSQL / OmniSQL style: several phrasings, exact filter values, no invented
columns, and an explicit top-N only when the SQL has LIMIT N. Offline runs and
the no-rephrase ablation keep ``template_question``.
"""

from __future__ import annotations

import json
import logging
import re
from time import perf_counter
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

def rephrase_sql_to_questions(sql_items, schema_summary, router_client=None, *,
                              use_llm_rephrase=True, state=None, checkpoint="",
                              batch_size=8, timings=None, mode=None):
    """Rewrite ordered batches and commit each successful response before continuing."""
    from aras_text2sql.llm import DownstreamError
    mode = mode or ("llm_rephrase" if use_llm_rephrase else "template")
    if mode not in {"original", "template", "llm_rephrase", "llm_direct"}:
        raise ValueError(f"Unknown question generation mode: {mode}")
    items = [dict(row) for row in sql_items]
    if mode == "original":
        for row in items:
            question = row.get("user_question") or row.get("question")
            if not question:
                raise ValueError("Original mode requires existing labeled questions.")
            row.update(user_question=question, question_generation="original", llm_rephrased=False)
        return items
    if mode == "template" or router_client is None:
        for row in items:
            row.update(user_question=row.get("template_question") or row.get("user_question", ""),
                       rephrase_style="template", llm_rephrased=False, question_generation=mode, actual_question_generation="template")
        return items

    size = max(1, min(10, int(batch_size)))
    offsets = range(0, len(items), size)
    if state:
        state.schedule("rephrase", ((checkpoint, str(start)) for start in offsets))
    for batch_index, start in enumerate(offsets):
        batch = items[start : start + size]
        style = DEFAULT_STYLES[batch_index % len(DEFAULT_STYLES)]
        status, saved = state.get("rephrase", checkpoint, str(start)) if state else (None, None)
        if status != "done":
            begin = perf_counter()
            try:
                questions, accepted = _rephrase_batch(batch, schema_summary, router_client, style,
                                            raise_infrastructure=True, mode=mode)
            except DownstreamError as exc:
                if state:
                    state.save("rephrase", checkpoint, str(start), {
                        "error_kind": "infrastructure", "http_status": exc.status_code,
                        "duration_seconds": round(perf_counter() - begin, 6),
                    }, status="failed")
                raise
            saved = {"questions": questions, "accepted": accepted, "duration_seconds": round(perf_counter() - begin, 6)}
            if state:
                state.save("rephrase", checkpoint, str(start), saved)
        if timings is not None:
            timings.append(saved["duration_seconds"])
        for row, question, accepted in zip(batch, saved["questions"], saved["accepted"], strict=True):
            changed = question != str(row.get("template_question") or "")
            row.update(user_question=question, rephrase_style=style if accepted else "template",
                       llm_rephrased=changed, question_generation=mode,
                       actual_question_generation=mode if accepted else "template")
    return items


def items_to_examples(items: Sequence[dict]) -> list[SimpleNamespace]:
    """Pool rows shaped like the notebook few-shot objects."""
    from aras_text2sql.skeleton import sql_skeleton
    from aras_text2sql.sql_generator import normalized_sql_skeleton
    from aras_text2sql.retrieval import _question_tokens

    examples: list[SimpleNamespace] = []
    for index, row in enumerate(items, start=1):
        question = str(row.get("user_question") or row.get("template_question") or row.get("question") or "").strip()
        sql = str(row.get("ideal_sql") or row.get("sql") or row.get("query") or row.get("gold_sql") or "").strip()
        if not question or not sql:
            continue
        examples.append(
            SimpleNamespace(
                id=int(row.get("id") or index),
                user_question=question,
                ideal_sql=sql,
                ideal_answer=str(row.get("ideal_answer") or ""),
                priority=int(row.get("priority") or 100),
                is_active=True,
                db_id=str(row.get("db_id") or ""),
                official_hardness=row.get("difficulty") or row.get("official_hardness") or row.get("hardness"),
                skeleton=row.get("skeleton") or normalized_sql_skeleton(sql),
                parsed_skeleton=sql_skeleton(sql),
                question_tokens=_question_tokens(question),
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
    *,
    raise_infrastructure: bool = False,
    mode: str = "llm_rephrase",
) -> tuple[list[str], list[bool]]:
    fallbacks = [str(row.get("template_question") or "").strip() for row in batch]
    prompt = _prompt(batch, schema_summary, style, mode=mode)
    for _attempt in range(2):
        try:
            raw = _complete(router_client, prompt)
        except Exception as exc:
            if raise_infrastructure:
                from aras_text2sql.llm import DownstreamError

                if isinstance(exc, DownstreamError) and (exc.unavailable or exc.status_code is not None):
                    raise
            logger.warning("SQL rephrase call failed: %s", exc)
            raw = ""
        parsed = _questions_from_text(raw, len(batch))
        if parsed is None:
            prompt = _prompt(batch, schema_summary, style, remind=True, mode=mode)
            continue
        cleaned: list[str] = []
        accepted: list[bool] = []
        for row, question in zip(batch, parsed, strict=True):
            sql = str(row.get("sql") or row.get("ideal_sql") or "")
            valid = _accept_question(sql, question)
            accepted.append(valid)
            if valid:
                cleaned.append(question.strip())
            else:
                cleaned.append(str(row.get("template_question") or "").strip())
        return cleaned, accepted
    return fallbacks, [False] * len(fallbacks)


def _prompt(
    batch: Sequence[dict],
    schema_summary: str,
    style: str,
    *,
    remind: bool = False,
    mode: str = "llm_rephrase",
) -> str:
    note = _STYLE_NOTES.get(style, _STYLE_NOTES["concise"])
    lines = [
        ("Rewrite each template question into natural English, preserving the SQL meaning."
         if mode == "llm_rephrase" else "Generate one natural English question directly from each SQL query."),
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
        if mode == "llm_rephrase":
            lines.append(f"   Template question: {row.get('template_question', '')}")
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


