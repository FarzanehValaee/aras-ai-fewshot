"""
Turn deterministic SQL into natural English questions.

RingSQL / OmniSQL style: several phrasings, exact filter values, no invented
columns, and an explicit top-N only when the SQL has LIMIT N. Offline runs and
the no-rephrase ablation keep ``template_question``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence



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
    """Accept the first JSON object or list, with optional Markdown fences."""
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    decoder = json.JSONDecoder()
    for opener in ("{", "["):
        start = raw.find(opener)
        if start >= 0:
            try:
                value, _ = decoder.raw_decode(raw[start:])
                return value
            except json.JSONDecodeError:
                # Invalid JSON must fall back to the existing retry/template path.
                return None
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
