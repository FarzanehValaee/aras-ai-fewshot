"""
Few-shot selectors with explicit inputs and returned diagnostics.
"""

import random
import re
from dataclasses import dataclass

from .examples import Example, jaccard, question_tokens
from .skeleton import (
    MEDIUM, HARD, draft_feature_score, draft_is_trusted, hard_markers,
    mentioned_tables, question_skeleton, sql_skeleton,
)
from .sql_generator import normalized_sql_skeleton


def usable_examples(pool):
    return [ex for ex in pool if ex.question and ex.sql]


def random_fewshot(question, pool, k, seed):
    # Keep the original valid-skeleton filter and per-question RNG.
    eligible = sorted((ex for ex in usable_examples(pool) if ex.parsed_skeleton),
                      key=lambda ex: (ex.id, ex.sql))
    rng = random.Random(f"{int(seed)}:random:{question}")
    picked = eligible if k >= len(eligible) else rng.sample(eligible, k)
    return picked, {"similarity_scores": [None]*len(picked),
                    "num_candidates_scanned": len(eligible)}


def lexical_rank(question, pool):
    query = question_tokens(question)
    scored = [(jaccard(query, ex.tokens), ex) for ex in pool]
    return sorted(scored, key=lambda row: (row[0], -row[1].id), reverse=True)


def jaccard_fewshot(question, pool, k):
    ranked = lexical_rank(question, usable_examples(pool))
    selected = ranked[:k]
    return [ex for _, ex in selected], {
        "similarity_scores": [round(score, 4) for score, _ in selected],
        "num_candidates_scanned": len(ranked),
    }


def predicted_classes(question, draft):
    if draft and draft_is_trusted(question, draft):
        return {draft.band}
    if draft and hard_markers(question):
        return {MEDIUM, HARD}
    return None


@dataclass(frozen=True)
class StructuralMatch:
    key: tuple
    example: Example
    table_overlap: int
    same_pattern: bool

    @property
    def band(self):
        return self.example.parsed_skeleton.band


def structural_rank(question, pool, draft, catalog):
    trusted = bool(draft) and draft_is_trusted(question, draft)
    pattern = question_skeleton(question, catalog)
    tables = set(mentioned_tables(question, catalog))
    if draft:
        tables.update(draft.tables)
    ranked = []
    for ex in usable_examples(pool):
        skeleton = ex.parsed_skeleton
        if skeleton is None:
            continue
        overlap = len(skeleton.tables & tables)
        same_pattern = bool(pattern) and question_skeleton(ex.question, catalog) == pattern
        if trusted:
            key = (overlap, draft_feature_score(draft, skeleton), int(same_pattern), -ex.priority)
        else:
            key = (int(same_pattern), overlap, -ex.priority)
        ranked.append(StructuralMatch(key, ex, overlap, same_pattern))
    return sorted(ranked, key=lambda row: row.key, reverse=True)


def class_label(classes):
    if classes == {MEDIUM, HARD}:
        return "medium+hard"
    return next(iter(classes)) if classes else None


def draft_metadata(draft):
    if draft is None:
        return None
    return {"band": draft.band, "tables": sorted(draft.tables),
            "join_count": draft.join_count, "aggs": sorted(draft.aggs),
            "agg_count": draft.agg_count, "where": draft.where,
            "group_by": draft.group_by, "having": draft.having,
            "order_by": draft.order_by, "cte": draft.cte, "subquery": draft.subquery}


def skeleton_fewshot(question, pool, k, draft_sql, catalog):
    """Original difficulty-aware ranking and original global backfill."""
    draft = sql_skeleton(draft_sql or "")
    classes = predicted_classes(question, draft)
    ranked = structural_rank(question, pool, draft, catalog)
    filtered = [row for row in ranked if classes is None or row.band in classes]
    # Original preference: shared tables; otherwise at most one pattern match.
    preferred = [row for row in filtered if row.table_overlap]
    if not preferred:
        preferred = [row for row in filtered if row.same_pattern][:1]
    cap = min(k, 3) if len({row.band for row in preferred[:k]}) > 1 else k
    primary = [row for row in preferred if row.band == preferred[0].band][:cap] if preferred else []
    seen = {row.example.id for row in primary}
    backfill = [row for row in ranked if row.example.id not in seen][:k-len(primary)]
    picked = primary + backfill
    return [row.example for row in picked], {
        "predicted_class": class_label(classes),
        "skeleton_predicted": draft_metadata(draft),
        "similarity_scores": [list(row.key) for row in picked],
        "num_candidates_scanned": {
            "with_class_filter": len(filtered), "without_class_filter": len(ranked)},
        "structural_primary_ids": [row.example.id for row in primary],
        "structural_backfill_ids": [row.example.id for row in backfill],
    }


def rrf_fewshot(question, pool, k, draft_sql, catalog, c=60):
    """Fuse complete Jaccard and method-04 lists. IDs break ties within a DB."""
    if not isinstance(c, int) or c < 0:
        raise ValueError("RRF c must be a nonnegative integer")
    candidates = sorted(usable_examples(pool), key=lambda e: e.id)
    if len({e.id for e in candidates}) != len(candidates) or len({e.db_id for e in candidates}) > 1:
        raise ValueError("RRF requires unique example IDs from one database")
    n = len(candidates)
    q = {e.id: i for i, (_, e) in enumerate(lexical_rank(question, candidates), 1)}
    structural, _ = skeleton_fewshot(question, candidates, n, draft_sql, catalog)
    # Method 04 skips unparsable examples. Rank those last in stable ID order.
    structural.extend(e for e in candidates if e.parsed_skeleton is None)
    s = {e.id: i for i, e in enumerate(structural, 1)}
    scores = {i: 1 / (c + q[i]) + 1 / (c + s[i]) for i in q}
    picked, details, seen = [], [], set()
    for ex in sorted(candidates, key=lambda e: (-scores[e.id], e.id)):
        sql = " ".join(ex.sql.split()).rstrip(";").strip().casefold()
        if sql in seen:
            continue
        seen.add(sql)
        picked.append(ex)
        details.append({"id": ex.id, "rank_q": q[ex.id], "rank_s": s[ex.id],
                        "rrf_score": scores[ex.id]})
        if len(picked) == k:
            break
    if len(picked) != k:
        raise ValueError(f"RRF requires {k} distinct SQL examples, found {len(picked)}")
    return picked, {"rrf_c": c, "num_candidates_scanned": n, "ranks": details}


def hybrid_score(draft_norm, draft, example):
    example_norm = example.skeleton
    if draft_norm and example_norm and draft_norm == example_norm:
        return 1.0
    token_score = jaccard(set(draft_norm.split()), set(example_norm.split()))
    other = example.parsed_skeleton
    if draft is None or other is None:
        return token_score if token_score >= 0.55 else 0.0
    same_shape = all(getattr(draft, field) == getattr(other, field) for field in (
        "join_count", "group_by", "having", "where", "order_by", "subquery", "aggs"))
    if same_shape and token_score >= 0.34:
        return max(token_score, 0.8)
    return token_score if token_score >= 0.55 else 0.0


def hybrid_fewshot(question, pool, k, draft_sql):
    """Original skeleton-first ranking, then lexical backfill, unique SQLs."""
    usable = usable_examples(pool)
    draft = sql_skeleton(draft_sql or "")
    ranked = []
    if (draft_sql or "").strip():
        norm = normalized_sql_skeleton(draft_sql)
        ranked = [(hybrid_score(norm, draft, ex), ex) for ex in usable]
        ranked = sorted((row for row in ranked if row[0] > 0),
                        key=lambda row: (row[0], -row[1].id), reverse=True)
    picked, scores, stages = [], [], []
    seen_sql, seen_ids = set(), set()
    for stage in ("skeleton", "jaccard"):
        if len(picked) >= k:
            break
        candidates = ranked if stage == "skeleton" else lexical_rank(question, usable)
        for score, ex in candidates:
            if len(picked) >= k:
                break
            key = re.sub(r"\s+", " ", ex.sql).strip().casefold()
            if key in seen_sql or ex.id in seen_ids:
                continue
            seen_sql.add(key)
            seen_ids.add(ex.id)
            picked.append(ex)
            scores.append(round(float(score), 4))
            stages.append(stage)
    classes = predicted_classes(question, draft)
    return picked, {
        "predicted_class": class_label(classes),
        "skeleton_predicted": draft_metadata(draft),
        "similarity_scores": scores,
        "skeleton_hits": stages.count("skeleton"),
        "jaccard_fallback_hits": stages.count("jaccard"),
        "stages": stages,
        "num_candidates_scanned": len(usable),
    }
