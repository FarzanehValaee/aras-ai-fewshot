"""
SQL extraction and read-only validation for benchmark inference.
"""

from __future__ import annotations

import json
import re

# Shared Text-to-SQL rules for Spider/BIRD-style English benchmarks.
SQL_GENERATION_RULES = (
    "Write the SQL for an English question. "
    "Keep SQL string literals and filter values in the database's original English "
    "(never translate values such as 'France' or 'yes'). "
    "Select ONLY the exact columns requested by the question. "
    "Do not add extra columns, and do not return ID columns when names/titles "
    "are asked (and vice versa). "
    "Do not fabricate placeholder columns (e.g., NULL AS ...) unless explicitly required. "
    "Do not add LIMIT unless the question explicitly asks for a limited set "
    "(for example top 5, most 3, highest one). "
    "Use table names exactly as they appear in the schema; never invent prefixes."
)

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DELETE|UPDATE|INSERT|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)
_FILE_EXPORT = re.compile(r"\bINTO\s+(?:OUTFILE|DUMPFILE)\b", re.IGNORECASE)
_MULTI_STATEMENT = re.compile(r";\s*\S")
_SELECT_PREFIX = re.compile(r"^\s*SELECT\b", re.IGNORECASE)
def _normalize_sql_text(query: str) -> str:
    """Remove a model-output wrapper, never rewrite SQL literal contents."""
    text = str(query or "").strip()
    fenced = re.fullmatch(r"```(?:sql|sqlite)?[ \t]*\r?\n?(.*?)\s*```", text, re.I | re.S)
    if fenced:
        text = fenced.group(1).strip()
    elif re.match(r"^```(?:sql|sqlite)?[ \t]*\r?\n", text, re.I):
        text = re.sub(r"^```(?:sql|sqlite)?[ \t]*\r?\n", "", text, count=1, flags=re.I).strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                value = next((data[k] for k in ("query", "sql", "input")
                              if isinstance(data.get(k), str)), None)
                if value is not None:
                    text = value.strip()
        except json.JSONDecodeError:
            pass
    return text.rstrip(";").rstrip()


def extract_sql(query: str) -> str:
    return _normalize_sql_text(query)


def validate_sql(query: str) -> tuple[bool, str]:
    cleaned = _normalize_sql_text(query)
    if not cleaned:
        return False, "Query is empty."
    masked = re.sub(r''''(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]''', " ", cleaned)
    if _FORBIDDEN_KEYWORDS.search(masked):
        return False, "Only read-only SELECT queries are allowed."
    if _FILE_EXPORT.search(masked):
        return False, "File export statements are not allowed."
    if _MULTI_STATEMENT.search(masked):
        return False, "Multiple SQL statements are not allowed."
    if not _SELECT_PREFIX.match(cleaned) and not re.match(r"^WITH\b", cleaned, re.I):
        return False, "Only SELECT (or WITH … SELECT) queries are allowed."
    return True, ""
