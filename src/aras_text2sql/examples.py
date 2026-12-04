"""
One internal representation for all few-shot examples.
"""

from dataclasses import dataclass
from functools import lru_cache
import re

from .skeleton import SqlSkeleton, sql_skeleton
from .sql_generator import normalized_sql_skeleton


@lru_cache(maxsize=32768)
def question_tokens(text: str) -> frozenset[str]:
    return frozenset(token.casefold() for token in re.findall(r"[A-Za-z0-9_]+", text))


def jaccard(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 0.0


@dataclass(frozen=True)
class Example:
    id: int
    db_id: str
    question: str
    sql: str
    priority: int
    skeleton: str
    parsed_skeleton: SqlSkeleton | None
    tokens: frozenset[str]


def items_to_examples(rows):
    """Normalize input aliases once. Retrieval works only with Example."""
    examples = []
    for index, row in enumerate(rows, 1):
        question = str(row.get("question") or row.get("user_question") or row.get("template_question") or "").strip()
        sql = str(row.get("sql") or row.get("ideal_sql") or row.get("query") or row.get("gold_sql") or "").strip()
        if question and sql:
            examples.append(Example(
                int(row.get("id") or index), str(row.get("db_id") or ""),
                question, sql, int(row.get("priority") or 100),
                row.get("skeleton") or normalized_sql_skeleton(sql),
                sql_skeleton(sql), question_tokens(question),
            ))
    return examples
