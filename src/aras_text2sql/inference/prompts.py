"""Prompt templates used by the live Text-to-SQL path."""

import json

from .sql_guard import SQL_GENERATION_RULES

PROMPT_VERSION = "aras-sql-v1"


def _sql_generation_prompt(
    *,
    question: str,
    schema: str,
    history: str,
    dialect: str,
    ranking_hint: str,
    plan_text: str,
    fewshot_block: str = "",
) -> str:
    return (
        "You are a careful analytics SQL assistant. "
        "Generate ONE read-only SQL query (SELECT or WITH…SELECT only). "
        "Never use INSERT/UPDATE/DELETE/DROP/ALTER/TRUNCATE/CREATE/GRANT/REVOKE. "
        f"Dialect: {dialect}.\n"
        f"{SQL_GENERATION_RULES}\n"
        f"{ranking_hint}"
        "Return ONLY the SQL, no explanation.\n\n"
        f"Plan:\n{plan_text or '(none)'}\n\n"
        f"Schema:\n{schema}\n\n"
        f"{fewshot_block}"
        f"Conversation history:\n{history or '(none)'}\n\n"
        f"Question:\n{question}\n"
    )


def _grounding_prompt(
    *,
    question: str,
    sql: str,
    columns: list,
    rows: list,
    units: dict | None = None,
) -> str:
    preview = json.dumps(
        {"columns": columns, "rows": rows[:30]}, ensure_ascii=False, default=str
    )
    unit_block = ""
    if units:
        unit_block = (
            "Column units (write the unit beside the number; do not convert the number):\n"
            + json.dumps(units, ensure_ascii=False)
            + "\n\n"
        )
    return (
        "You are an analytics answer grounding assistant. "
        "Answer the user question in English using ONLY the SQL result evidence below. "
        "Use the column labels from the result, not SQL identifiers. "
        "Do not change numeric values. "
        "Do not translate SQL filter literals or stored values. "
        "If the result is empty, say no matching data was found. "
        "Do not invent numbers.\n\n"
        f"Question: {question}\n"
        f"{unit_block}"
        f"SQL: {sql}\n"
        f"Result JSON: {preview}\n"
    )
