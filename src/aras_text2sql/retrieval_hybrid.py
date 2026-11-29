"""Method 5 retrieval: skeleton match first, question Jaccard to fill k.

The primary rank uses the normalized SQL skeleton of a draft (or any
structural hint passed as ``draft_sql``). When that rank returns fewer than
``k`` examples, the remaining slots are the closest pool questions by token
Jaccard. Selected SQL text is never repeated. Each call records how many
hits came from each stage.
"""

from __future__ import annotations

from functools import lru_cache

import logging
import re
import threading
from typing import Any

from aras_text2sql.sql_generator import normalized_sql_skeleton
from aras_text2sql.skeleton import sql_skeleton

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[A-Za-z0-9_]+")
_local = threading.local()


def last_hybrid_meta() -> dict | None:
    meta = getattr(_local, "meta", None)
    return dict(meta) if isinstance(meta, dict) else None


def retrieve_hybrid_skeleton_jaccard(
    question: str,
    examples: list,
    *,
    k: int = 5,
    draft_sql: str | None = None,
    catalog: dict | None = None,
) -> tuple[list, dict]:
    """Return ``k`` pool rows and a hit log.

    ``catalog`` is accepted so callers can pass the same argument they pass
    to skeleton retrieval. Ranking here uses SQL skeletons and question text.
    """
    del catalog
    limit = max(0, int(k))
    usable = [_Row.wrap(ex) for ex in examples]
    usable = [row for row in usable if row.sql and row.question]
    skeleton_ranked = _skeleton_rank(draft_sql, usable)
    picked: list[_Row] = []
    seen_sql: set[str] = set()
    seen_ids: set[int] = set()
    for row, score in skeleton_ranked:
        if len(picked) >= limit:
            break
        if not _remember(row, seen_sql, seen_ids):
            continue
        row.score = score
        row.stage = "skeleton"
        picked.append(row)
    skeleton_hits = len(picked)
    if len(picked) < limit:
        query_tokens = _tokens(question)
        jaccard_ranked = []
        for row in usable:
            if _blocked(row, seen_sql, seen_ids):
                continue
            score = _jaccard(query_tokens, (row.example.question_tokens if hasattr(row.example, "question_tokens") else _tokens(row.question)))
            jaccard_ranked.append((score, row))
        jaccard_ranked.sort(key=lambda item: (item[0], -item[1].stable_id), reverse=True)
        for score, row in jaccard_ranked:
            if len(picked) >= limit:
                break
            if not _remember(row, seen_sql, seen_ids):
                continue
            row.score = score
            row.stage = "jaccard"
            picked.append(row)
    jaccard_hits = len(picked) - skeleton_hits
    meta = {
        "retrieval_mode": "hybrid_skeleton_jaccard",
        "skeleton_hits": skeleton_hits,
        "jaccard_fallback_hits": jaccard_hits,
        "k": limit,
        "selected_ids": [row.stable_id for row in picked],
        "scores": [round(float(row.score), 4) for row in picked],
        "stages": [row.stage for row in picked],
    }
    _local.meta = meta
    logger.info(
        "hybrid retrieval skeleton_hits=%s jaccard_fallback_hits=%s k=%s",
        skeleton_hits,
        jaccard_hits,
        limit,
    )
    return [row.example for row in picked], meta


def _skeleton_rank(draft_sql: str | None, rows: list["_Row"]) -> list[tuple["_Row", float]]:
    draft = (draft_sql or "").strip()
    if not draft:
        return []
    draft_norm = normalized_sql_skeleton(draft)
    draft_skel = sql_skeleton(draft)
    scored: list[tuple[_Row, float]] = []
    for row in rows:
        score = _skeleton_score(draft_norm, draft_skel, row)
        if score > 0:
            scored.append((row, score))
    scored.sort(key=lambda item: (item[1], -item[0].stable_id), reverse=True)
    return scored


def _skeleton_score(draft_norm: str, draft_skel: Any, row: "_Row") -> float:
    example_norm = row.skeleton or normalized_sql_skeleton(row.sql)
    if draft_norm and example_norm and draft_norm == example_norm:
        return 1.0
    example_skel = row.example.parsed_skeleton if hasattr(row.example, "parsed_skeleton") else sql_skeleton(row.sql)
    token_score = _jaccard(set(draft_norm.split()), set(example_norm.split()))
    if draft_skel is None or example_skel is None:
        return token_score if token_score >= 0.55 else 0.0
    same_shape = (
        draft_skel.join_count == example_skel.join_count
        and draft_skel.group_by == example_skel.group_by
        and draft_skel.having == example_skel.having
        and draft_skel.where == example_skel.where
        and draft_skel.order_by == example_skel.order_by
        and draft_skel.subquery == example_skel.subquery
        and draft_skel.aggs == example_skel.aggs
    )
    if same_shape and token_score >= 0.34:
        return max(token_score, 0.8)
    if token_score >= 0.55:
        return token_score
    return 0.0


def _remember(row: "_Row", seen_sql: set[str], seen_ids: set[int]) -> bool:
    if _blocked(row, seen_sql, seen_ids):
        return False
    seen_sql.add(row.sql_key)
    if row.example_id is not None:
        seen_ids.add(row.example_id)
    return True


def _blocked(row: "_Row", seen_sql: set[str], seen_ids: set[int]) -> bool:
    if row.sql_key in seen_sql:
        return True
    return row.example_id is not None and row.example_id in seen_ids


@lru_cache(maxsize=32768)
def _tokens(text: str) -> set[str]:
    return {match.group(0).casefold() for match in _TOKEN.finditer(text or "")}


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


class _Row:
    def __init__(self, example: Any, sql: str, question: str, skeleton: str, example_id: int | None):
        self.example = example
        self.sql = sql
        self.question = question
        self.skeleton = skeleton
        self.example_id = example_id
        self.stable_id = example_id if example_id is not None else 0
        self.sql_key = re.sub(r"\s+", " ", sql).strip().casefold()
        self.score = 0.0
        self.stage = ""

    @classmethod
    def wrap(cls, example: Any) -> "_Row":
        if isinstance(example, dict):
            sql = str(example.get("ideal_sql") or example.get("sql") or "").strip()
            question = str(
                example.get("user_question")
                or example.get("question")
                or example.get("template_question")
                or ""
            ).strip()
            skeleton = str(example.get("skeleton") or "")
            raw_id = example.get("id")
        else:
            sql = str(getattr(example, "ideal_sql", None) or getattr(example, "sql", "") or "").strip()
            question = str(
                getattr(example, "user_question", None)
                or getattr(example, "question", None)
                or getattr(example, "template_question", "")
                or ""
            ).strip()
            skeleton = str(getattr(example, "skeleton", "") or "")
            raw_id = getattr(example, "id", None)
        example_id = int(raw_id) if isinstance(raw_id, int) or (isinstance(raw_id, str) and raw_id.isdigit()) else None
        return cls(example, sql, question, skeleton, example_id)
