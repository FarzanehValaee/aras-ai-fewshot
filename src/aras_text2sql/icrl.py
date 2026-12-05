"""Standalone ICRL-inspired pool generator (Toteja et al., COLING 2025).

Uses FK traversals, LLM-generated QA/SQL, keyword reward and textual feedback.
It is an adaptation, not a claim of exact paper or legacy Django replication.
No evaluation question or gold SQL is passed to this module.
"""
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing

from .question_generation import _extract_json
from .sql_generator import prepare_schema, _paths, _query_returns_values
from .sql_guard import validate_sql, extract_sql
from .skeleton import sql_skeleton

# Same keyword weights as the legacy main branch's repro.yaml.
KEYWORD_WEIGHTS = {
    "AND": 1, "ASC": 1, "AVG": 3, "BETWEEN": 2, "CASE": 3, "COUNT": 3,
    "DESC": 1, "DISTINCT": 2, "ELSE": 2, "END": 1, "FROM": 1,
    "GROUP BY": 3, "HAVING": 3, "IN": 2, "INNER JOIN": 3, "JOIN": 2,
    "LEFT JOIN": 3, "LIKE": 2, "LIMIT": 1, "MAX": 3, "MIN": 3, "NOT": 1,
    "ON": 2, "OR": 1, "ORDER BY": 2, "RIGHT JOIN": 3, "SELECT": 1,
    "SUM": 3, "THEN": 2, "WHEN": 2, "WHERE": 2,
}


def reward(sql):
    # Ignore quoted data values; longest keyword first prevents double count.
    clean = re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|\x60[^\x60]*\x60", " ", sql)
    pattern = r"\b(?:" + "|".join(re.escape(k).replace(r"\ ", r"\s+")
                                 for k in sorted(KEYWORD_WEIGHTS, key=len, reverse=True)) + r")\b"
    return sum(KEYWORD_WEIGHTS[re.sub(r"\s+", " ", m.group().upper())]
               for m in re.finditer(pattern, clean, re.I))


def traversal_context(schema, path):
    lines = []
    for name in path:
        t = schema.tables[name]
        cols = [f"{c.name} ({c.kind}) samples={json.dumps(c.samples[:3], default=str, ensure_ascii=False)}"
                for c in t.columns]
        lines.append(f"{name}: " + "; ".join(cols))
    for fk in schema.foreign_keys:
        if fk.child in path and fk.parent in path:
            lines.append(f"FK {fk.child}.{fk.child_col} = {fk.parent}.{fk.parent_col}")
    return "\n".join(lines)


def parse_pairs(answer):
    obj = _extract_json(answer)
    if isinstance(obj, dict):
        obj = obj.get("pairs")
    if not isinstance(obj, list):
        return []
    return [r for r in obj if isinstance(r, dict)
            and isinstance(r.get("question"), str) and isinstance(r.get("sql"), str)]


def valid_pairs(answer, conn, db_id, schema, path, band, timeout, limit):
    rows = []
    for r in parse_pairs(answer)[:limit]:
        question, sql = r["question"].strip(), extract_sql(r["sql"])
        if not question or not validate_sql(sql)[0]:
            continue
        skeleton = sql_skeleton(sql)
        if not skeleton or skeleton.band != band:
            continue
        if not skeleton.tables.issubset({t.casefold() for t in path}) or not skeleton.tables:
            continue
        if not _query_returns_values(conn, sql, timeout):
            continue
        rows.append({"db_id": db_id, "question": question, "sql": sql,
                     "difficulty": band, "reward": reward(sql), "traversal": list(path),
                     "question_generation": "icrl", "priority": 100})
    return rows


def generate_icrl(data, db_id, settings, call):
    """Generate independent per-DB pool. call(key,prompt) is checkpointed."""
    target = settings["icrl_examples_per_db"]
    batch = settings["icrl_batch_size"]
    iterations = settings["icrl_iterations"]
    max_batches = settings["icrl_max_batches_per_band"]
    timeout = settings["sql_timeout"]
    path = data.database(db_id)
    rows, seen_sql, seen_q = [], set(), set()
    quotas = dict(zip(("easy", "medium", "hard"),
                      [target//3 + int(i < target % 3) for i in range(3)]))
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as conn:
        schema = prepare_schema(conn)
        singles = [(t,) for t in sorted(schema.tables)]
        pairs = [t for t, _ in _paths(schema, 2)]
        triples = [t for t, _ in _paths(schema, 3)]
        if not singles:
            raise ValueError(f"No tables: {db_id}")
        paths = {"easy": singles, "medium": pairs + singles,
                 "hard": triples + pairs + singles}
        # Restrict generated SQL to read-only SELECTs at SQLite level too.
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                   sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        conn.set_authorizer(lambda action, *args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        for band, quota in quotas.items():
            accepted = 0
            for attempt in range(max_batches):
                if accepted >= quota:
                    break
                traversal = paths[band][attempt % len(paths[band])]
                context = traversal_context(schema, traversal)
                n = min(batch, quota-accepted)
                prompt = (
                    f"Generate {n} distinct natural English question/SQLite SQL pairs from the schema below. "
                    f"Requested complexity: {band}. Easy: single table, no grouping or subquery. "
                    "Medium: join or GROUP BY or multiple aggregate calls. "
                    "Hard: multiple joins or nested SELECT or CTE. "
                    "Use only listed tables/columns, real sample values, read-only SQL, precise semantics. "
                    "Avoid duplicated intents and unnecessary clauses; no artificial LIMIT. "
                    'Return JSON only: {"pairs":[{"question":"...","sql":"SELECT ..."}]}.\n'
                    f"Schema traversal:\n{context}\nPreviously accepted questions (avoid duplicates):\n"
                    + json.dumps([r["question"] for r in rows if r["difficulty"]==band], ensure_ascii=False)
                )
                prefix = f"{band}:{attempt}"
                candidates = valid_pairs(call(prefix+":generate", prompt)["answer"],
                                         conn, db_id, schema, traversal, band, timeout, n)
                # Refine via explicit feedback. Never replace a valid pair with
                # an invalid or lower-reward batch.
                for iteration in range(iterations if band != "easy" else 0):
                    if not candidates:
                        break
                    feedback_prompt = (
                        "Act as a feedback model. Suggest ways to improve these synthetic "
                        "question-SQL pairs for diversity, realistic complexity and exact alignment. "
                        "The keyword reward is only a heuristic; never add irrelevant clauses. "
                        "Use only the given schema. Return concise textual feedback.\n"
                        + context + "\nPairs and rewards:\n" + json.dumps(candidates, ensure_ascii=False)
                    )
                    feedback = call(f"{prefix}:feedback:{iteration}", feedback_prompt)["answer"]
                    refined = valid_pairs(call(f"{prefix}:refine:{iteration}",
                        prompt + "\nPrevious valid pairs:\n" + json.dumps(candidates, ensure_ascii=False)
                        + "\nFeedback:\n" + feedback + "\nReturn improved pairs in the same JSON format.")["answer"],
                        conn, db_id, schema, traversal, band, timeout, n)
                    if len(refined) >= len(candidates) and sum(r["reward"] for r in refined) >= sum(r["reward"] for r in candidates):
                        candidates = refined
                for row in candidates:
                    q = " ".join(row["question"].casefold().split())
                    sql = " ".join(row["sql"].split()).casefold()
                    if q in seen_q or sql in seen_sql:
                        continue
                    seen_q.add(q); seen_sql.add(sql)
                    rows.append({"id": len(rows)+1, **row})
                    accepted += 1
                    if accepted >= quota:
                        break
    return {"rows": rows, "requested_count": target,
            "requested_by_band": quotas, "actual_by_band": dict(Counter(r["difficulty"] for r in rows))}
