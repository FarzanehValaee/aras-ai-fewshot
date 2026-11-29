"""Deterministic SQL synthesis from a database schema.

Pure Python. Templates cover easy, medium, and hard shapes. When a
SQLite connection or file is available, WHERE literals are sampled from the
database and each candidate is executed. Failures, empty results, and
all-NULL results are dropped.

No marshal, no model calls.
"""

from __future__ import annotations

from functools import lru_cache

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

EASY = "easy"
MEDIUM = "medium"
HARD = "hard"

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")
_DIFFICULTY_RANK = {EASY: 0, MEDIUM: 1, HARD: 2}


@dataclass
class Column:
    name: str
    kind: str
    raw_type: str = ""
    primary_key: bool = False
    samples: list[Any] = field(default_factory=list)


@dataclass
class Table:
    name: str
    columns: list[Column] = field(default_factory=list)

    def column(self, name: str) -> Column | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None


@dataclass(frozen=True)
class ForeignKey:
    child: str
    child_col: str
    parent: str
    parent_col: str


@dataclass
class Schema:
    tables: dict[str, Table] = field(default_factory=dict)
    foreign_keys: list[ForeignKey] = field(default_factory=list)

    def ordered_tables(self) -> list[Table]:
        return [self.tables[name] for name in sorted(self.tables)]


@dataclass(frozen=True)
class Candidate:
    difficulty: str
    template: str
    sql: str
    tables: tuple[str, ...]
    question: str


def quote_ident(name: str) -> str:
    text = str(name)
    if _IDENT.fullmatch(text):
        return text
    return '"' + text.replace('"', '""') + '"'


def sql_literal(value: Any, kind: str) -> str:
    """Render a sampled value without changing its text."""
    if kind == "number":
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, float):
            if value.is_integer():
                return str(int(value))
            return format(value, ".15g")
        text = str(value).strip()
        if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            return text
        return "0"
    text = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)
    return "'" + text.replace("'", "''") + "'"


def display_literal(value: Any, kind: str) -> str:
    return sql_literal(value, kind)


def classify_type(raw: str) -> str:
    text = (raw or "").casefold()
    if any(token in text for token in ("date", "time", "timestamp")):
        return "date"
    if any(token in text for token in ("int", "real", "floa", "doub", "num", "dec", "bool")):
        return "number"
    if text in {"number", "time"}:
        return "number" if text == "number" else "date"
    return "text"


@lru_cache(maxsize=32768)
def normalized_sql_skeleton(sql: str) -> str:
    """Lowercase SQL with quoted literals masked. Numbers stay, so LIMIT N does."""
    masked = _mask_quotes(sql or "")
    masked = re.sub(r"\s+", " ", masked).strip().lower()
    return masked


def schema_summary(schema: Schema) -> str:
    lines: list[str] = []
    for table in schema.ordered_tables():
        cols = ", ".join(
            f"{col.name} {col.kind}{' pk' if col.primary_key else ''}" for col in table.columns
        )
        lines.append(f"{table.name}({cols})")
    for fk in schema.foreign_keys:
        lines.append(
            f"fk {fk.child}.{fk.child_col} -> {fk.parent}.{fk.parent_col}"
        )
    return "\n".join(lines)


def prepare_schema(
    *,
    conn: sqlite3.Connection | None = None,
    sqlite_path: str | Path | None = None,
    tables_entry: dict | None = None,
) -> Schema:
    """Load tables, keys, types, and (when SQLite is open) literal samples."""
    opened: sqlite3.Connection | None = None
    try:
        if conn is None and sqlite_path:
            opened = sqlite3.connect(Path(sqlite_path).resolve().as_uri() + "?mode=ro", uri=True)
            conn = opened
        if conn is not None:
            schema = schema_from_connection(conn)
            _sample_values(conn, schema)
            return schema
        if isinstance(tables_entry, dict):
            return schema_from_tables_entry(tables_entry)
        return Schema()
    finally:
        if opened is not None:
            opened.close()


def schema_from_connection(conn: sqlite3.Connection) -> Schema:
    schema = Schema()
    rows = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    for (name,) in rows:
        table = Table(name=str(name))
        for cid, col_name, col_type, _notnull, _default, pk in conn.execute(
            f"PRAGMA table_info({quote_ident(str(name))})"
        ):
            del cid, _notnull, _default
            table.columns.append(
                Column(
                    name=str(col_name),
                    kind=classify_type(str(col_type or "")),
                    raw_type=str(col_type or ""),
                    primary_key=bool(pk),
                )
            )
        schema.tables[table.name] = table
    for table in schema.ordered_tables():
        for _id, _seq, parent, child_col, parent_col, *_rest in conn.execute(
            f"PRAGMA foreign_key_list({quote_ident(table.name)})"
        ):
            if not parent or not child_col or not parent_col:
                continue
            parent_name = str(parent)
            if parent_name not in schema.tables or parent_name == table.name:
                continue
            schema.foreign_keys.append(
                ForeignKey(
                    child=table.name,
                    child_col=str(child_col),
                    parent=parent_name,
                    parent_col=str(parent_col),
                )
            )
    schema.foreign_keys.sort(
        key=lambda fk: (fk.child, fk.child_col, fk.parent, fk.parent_col)
    )
    return schema


def schema_from_tables_entry(entry: dict) -> Schema:
    """Spider ``tables.json`` record: original names, types, keys."""
    names = list(entry.get("table_names_original") or entry.get("table_names") or [])
    raw_cols = list(entry.get("column_names_original") or entry.get("column_names") or [])
    raw_types = list(entry.get("column_types") or [])
    schema = Schema()
    for name in names:
        schema.tables[str(name)] = Table(name=str(name))
    pk_idx: set[int] = set()
    for pk in entry.get("primary_keys") or []:
        if isinstance(pk, (list, tuple)):
            pk_idx.update(int(i) for i in pk)
        else:
            pk_idx.add(int(pk))
    for index, pair in enumerate(raw_cols):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        table_idx = int(pair[0])
        if table_idx < 0 or table_idx >= len(names):
            continue
        raw_type = str(raw_types[index]) if index < len(raw_types) else "text"
        schema.tables[str(names[table_idx])].columns.append(
            Column(
                name=str(pair[1]),
                kind=classify_type(raw_type),
                raw_type=raw_type,
                primary_key=index in pk_idx,
            )
        )
    for link in entry.get("foreign_keys") or []:
        if not isinstance(link, (list, tuple)) or len(link) < 2:
            continue
        src, dst = int(link[0]), int(link[1])
        if src >= len(raw_cols) or dst >= len(raw_cols):
            continue
        src_pair, dst_pair = raw_cols[src], raw_cols[dst]
        if int(src_pair[0]) < 0 or int(dst_pair[0]) < 0:
            continue
        child = str(names[int(src_pair[0])])
        parent = str(names[int(dst_pair[0])])
        if child == parent or child not in schema.tables or parent not in schema.tables:
            continue
        schema.foreign_keys.append(
            ForeignKey(
                child=child,
                child_col=str(src_pair[1]),
                parent=parent,
                parent_col=str(dst_pair[1]),
            )
        )
    return schema


def synthesize_sql(
    *,
    db_id: str,
    conn: sqlite3.Connection | None = None,
    sqlite_path: str | Path | None = None,
    tables_entry: dict | None = None,
    timeout_seconds: float = 2.0,
    max_per_template: int = 6,
) -> list[dict[str, Any]]:
    """Return execution-filtered deterministic SQL items for one database."""
    schema = prepare_schema(conn=conn, sqlite_path=sqlite_path, tables_entry=tables_entry)
    candidates = generate_candidates(schema, max_per_template=max_per_template)
    if conn is not None or sqlite_path:
        candidates = validate_candidates(
            candidates,
            conn=conn,
            sqlite_path=sqlite_path,
            timeout_seconds=timeout_seconds,
        )
    return candidates_to_items(db_id, candidates)


def validate_candidates(
    candidates: list[Candidate],
    *,
    conn: sqlite3.Connection | None = None,
    sqlite_path: str | Path | None = None,
    timeout_seconds: float = 2.0,
) -> list[Candidate]:
    """Keep candidates that execute and return useful rows."""
    return _execute_filter(
        candidates, conn=conn, sqlite_path=sqlite_path, timeout_seconds=timeout_seconds,
    )


def candidates_to_items(db_id: str, candidates: list[Candidate]) -> list[dict[str, Any]]:
    """Assign stable IDs in generation order after deduplication."""
    deduped = _dedupe(candidates)
    items: list[dict[str, Any]] = []
    for index, cand in enumerate(deduped, start=1):
        items.append(
            {
                "id": index,
                "db_id": db_id,
                "difficulty": cand.difficulty,
                "template": cand.template,
                "sql": cand.sql,
                "skeleton": normalized_sql_skeleton(cand.sql),
                "tables_used": list(cand.tables),
                "template_question": cand.question,
                "user_question": cand.question,
                "ideal_sql": cand.sql,
            }
        )
    return items


def generate_candidates(schema: Schema, *, max_per_template: int = 6) -> list[Candidate]:
    cap = max(1, int(max_per_template))
    # Each entry is an independent template family; preserve its original order and cap.
    return [candidate for template in template_families()
            for candidate in template(schema)[:cap]]


def template_families():
    """Ordered registry of the existing SQL templates (no new templates in v0.4)."""
    return (
        _easy_projection, _easy_where, _easy_count, _easy_order_limit,
        _medium_join, _medium_join_where, _medium_group, _medium_having,
        _medium_argmax, _hard_multihop, _hard_subquery, _hard_exclusion,
        _hard_setop, _hard_bool_group,
    )


def _easy_projection(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for table in schema.ordered_tables():
        cols = _project_cols(table, 2)
        if not cols:
            continue
        sql = (
            f"SELECT {_qualified(table.name, cols)} "
            f"FROM {quote_ident(table.name)}"
        )
        names = " and ".join(col.name for col in cols)
        found.append(
            Candidate(
                EASY,
                "projection",
                _compact(sql),
                (table.name,),
                f"What are the {names} of each {table.name}?",
            )
        )
    return found


def _easy_where(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for table in schema.ordered_tables():
        shown = _project_cols(table, 2)
        if not shown:
            continue
        text_col = _first_sampled(table, "text") or _first_sampled(table, "date")
        if text_col and text_col.samples:
            value = text_col.samples[0]
            lit = sql_literal(value, text_col.kind)
            sql = (
                f"SELECT {_qualified(table.name, shown)} FROM {quote_ident(table.name)} "
                f"WHERE {_col(table.name, text_col)} = {lit}"
            )
            found.append(
                Candidate(
                    EASY,
                    "where_compare",
                    _compact(sql),
                    (table.name,),
                    f"Which {table.name} have {text_col.name} equal to {display_literal(value, text_col.kind)}?",
                )
            )
        num = _first_sampled(table, "number")
        if num and num.samples:
            threshold = _less_than_bound(num.samples[0])
            lit = sql_literal(threshold, "number")
            sql = (
                f"SELECT {_qualified(table.name, shown)} FROM {quote_ident(table.name)} "
                f"WHERE {_col(table.name, num)} > {lit}"
            )
            found.append(
                Candidate(
                    EASY,
                    "where_compare",
                    _compact(sql),
                    (table.name,),
                    f"Which {table.name} have {num.name} greater than {lit}?",
                )
            )
            upper = _greater_than_bound(num.samples[-1] if len(num.samples) > 1 else num.samples[0])
            ulit = sql_literal(upper, "number")
            sql = (
                f"SELECT {_qualified(table.name, shown)} FROM {quote_ident(table.name)} "
                f"WHERE {_col(table.name, num)} < {ulit}"
            )
            found.append(
                Candidate(
                    EASY,
                    "where_compare",
                    _compact(sql),
                    (table.name,),
                    f"Which {table.name} have {num.name} less than {ulit}?",
                )
            )
    return found


def _easy_count(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for table in schema.ordered_tables():
        sql = f"SELECT COUNT(*) FROM {quote_ident(table.name)}"
        found.append(
            Candidate(
                EASY,
                "count_agg",
                _compact(sql),
                (table.name,),
                f"How many {table.name} are there?",
            )
        )
        distinct = _first_of_kind(table, "text") or _first_of_kind(table, "number")
        if distinct is None:
            continue
        sql = (
            f"SELECT COUNT(DISTINCT {_col(table.name, distinct)}) "
            f"FROM {quote_ident(table.name)}"
        )
        question = f"How many distinct {distinct.name} values are in {table.name}?"
        text_col = _first_sampled(table, "text")
        if text_col and text_col.samples and text_col.name != distinct.name:
            lit = sql_literal(text_col.samples[0], text_col.kind)
            sql += f" WHERE {_col(table.name, text_col)} = {lit}"
            question = (
                f"How many distinct {distinct.name} values are in {table.name} "
                f"where {text_col.name} equals {display_literal(text_col.samples[0], text_col.kind)}?"
            )
        found.append(Candidate(EASY, "count_agg", _compact(sql), (table.name,), question))
    return found


def _easy_order_limit(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    limits = (1, 3, 5)
    slot = 0
    for table in schema.ordered_tables():
        col = _first_of_kind(table, "number") or _first_of_kind(table, "text") or _first_of_kind(table, "date")
        if col is None:
            continue
        shown = _project_cols(table, 2)
        for direction, phrase in (("DESC", "top"), ("ASC", "bottom")):
            limit = limits[slot % len(limits)]
            slot += 1
            sql = (
                f"SELECT {_qualified(table.name, shown)} FROM {quote_ident(table.name)} "
                f"ORDER BY {_col(table.name, col)} {direction} LIMIT {limit}"
            )
            word = "highest" if direction == "DESC" else "lowest"
            found.append(
                Candidate(
                    EASY,
                    "order_limit",
                    _compact(sql),
                    (table.name,),
                    f"What are the {phrase} {limit} {table.name} by {col.name}, {word} first?",
                )
            )
    return found


def _medium_join(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for tables, ons in _paths(schema, 2):
        cols = _join_select(schema, tables)
        if not cols:
            continue
        sql = f"SELECT {cols} FROM {_join_from(tables, ons)}"
        found.append(
            Candidate(
                MEDIUM,
                "join_project",
                _compact(sql),
                tables,
                f"What are the joined {_label(cols)} from {tables[0]} and {tables[1]}?",
            )
        )
    return found


def _medium_join_where(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for tables, ons in _paths(schema, 2):
        cols = _join_select(schema, tables)
        pred = _filter_on_tables(schema, tables)
        if not cols or pred is None:
            continue
        clause, question_bit = pred
        sql = f"SELECT {cols} FROM {_join_from(tables, ons)} WHERE {clause}"
        found.append(
            Candidate(
                MEDIUM,
                "join_where",
                _compact(sql),
                tables,
                f"For {tables[0]} joined to {tables[1]}, which rows have {question_bit}?",
            )
        )
    return found


def _medium_group(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for table in schema.ordered_tables():
        group = _group_col(table)
        if group is None:
            continue
        agg_sql, agg_name = _aggregate_expr(table, group)
        sql = (
            f"SELECT {_col(table.name, group)}, {agg_sql} AS agg_value "
            f"FROM {quote_ident(table.name)} GROUP BY {_col(table.name, group)}"
        )
        found.append(
            Candidate(
                MEDIUM,
                "group_agg",
                _compact(sql),
                (table.name,),
                f"What is the {agg_name} for each {group.name} in {table.name}?",
            )
        )
    return found


def _medium_having(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for table in schema.ordered_tables():
        group = _group_col(table)
        if group is None:
            continue
        sql = (
            f"SELECT {_col(table.name, group)}, COUNT(*) AS agg_value "
            f"FROM {quote_ident(table.name)} "
            f"GROUP BY {_col(table.name, group)} HAVING COUNT(*) >= 1"
        )
        found.append(
            Candidate(
                MEDIUM,
                "group_having",
                _compact(sql),
                (table.name,),
                f"Which {group.name} values in {table.name} have a count of at least 1?",
            )
        )
    return found


def _medium_argmax(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for tables, ons in _paths(schema, 2):
        group_table = schema.tables.get(tables[0])
        if group_table is None:
            continue
        group = _group_col(group_table)
        if group is None:
            continue
        sql = (
            f"SELECT {_col(group_table.name, group)}, COUNT(*) AS agg_value "
            f"FROM {_join_from(tables, ons)} "
            f"GROUP BY {_col(group_table.name, group)} "
            f"ORDER BY agg_value DESC LIMIT 1"
        )
        found.append(
            Candidate(
                MEDIUM,
                "join_group_argmax",
                _compact(sql),
                tables,
                f"Which {group.name} has the top 1 count when {tables[0]} is joined to {tables[1]}?",
            )
        )
    return found


def _hard_multihop(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for tables, ons in _paths(schema, 3):
        cols = _join_select(schema, tables)
        if not cols:
            continue
        sql = f"SELECT {cols} FROM {_join_from(tables, ons)}"
        chain = " , ".join(tables)
        found.append(
            Candidate(
                HARD,
                "multihop_join",
                _compact(sql),
                tables,
                f"What do we get by joining {chain} along the foreign keys?",
            )
        )
    return found


def _hard_subquery(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for table in schema.ordered_tables():
        num = _first_of_kind(table, "number")
        if num is None:
            continue
        shown = _project_cols(table, 2)
        sql = (
            f"SELECT {_qualified(table.name, shown)} FROM {quote_ident(table.name)} "
            f"WHERE {_col(table.name, num)} > (SELECT AVG({_col(table.name, num)}) "
            f"FROM {quote_ident(table.name)})"
        )
        found.append(
            Candidate(
                HARD,
                "subquery_compare",
                _compact(sql),
                (table.name,),
                f"Which {table.name} have {num.name} greater than the average {num.name}?",
            )
        )
    return found


def _hard_exclusion(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for fk in schema.foreign_keys:
        parent = schema.tables.get(fk.parent)
        child = schema.tables.get(fk.child)
        if parent is None or child is None:
            continue
        label = _first_of_kind(parent, "text") or _first_of_kind(parent, "number")
        if label is None:
            continue
        sql = (
            f"SELECT {_col(parent.name, label)} FROM {quote_ident(parent.name)} "
            f"WHERE {_col(parent.name, parent.column(fk.parent_col) or label)} NOT IN "
            f"(SELECT {_col(child.name, _must_col(child, fk.child_col))} "
            f"FROM {quote_ident(child.name)} "
            f"WHERE {_col(child.name, _must_col(child, fk.child_col))} IS NOT NULL)"
        )
        found.append(
            Candidate(
                HARD,
                "exclusion",
                _compact(sql),
                (parent.name, child.name),
                f"Which {parent.name} {label.name} values are not referenced by {child.name}?",
            )
        )
        sql = (
            f"SELECT {_col(parent.name, label)} FROM {quote_ident(parent.name)} "
            f"LEFT JOIN {quote_ident(child.name)} ON "
            f"{_col(parent.name, _must_col(parent, fk.parent_col))} = "
            f"{_col(child.name, _must_col(child, fk.child_col))} "
            f"WHERE {_col(child.name, _must_col(child, fk.child_col))} IS NULL"
        )
        found.append(
            Candidate(
                HARD,
                "exclusion",
                _compact(sql),
                (parent.name, child.name),
                f"Which {parent.name} have no matching {child.name} row?",
            )
        )
    return found


def _hard_setop(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for table in schema.ordered_tables():
        label = _first_sampled(table, "text") or _first_of_kind(table, "text")
        number = _first_sampled(table, "number") or _first_of_kind(table, "number")
        if label is None:
            continue
        if label.samples:
            lit = sql_literal(label.samples[0], label.kind)
            shown = display_literal(label.samples[0], label.kind)
            left = (
                f"SELECT {_col(table.name, label)} FROM {quote_ident(table.name)} "
                f"WHERE {_col(table.name, label)} = {lit}"
            )
            if number is not None and number.samples:
                bound = sql_literal(_less_than_bound(number.samples[0]), "number")
                right = (
                    f"SELECT {_col(table.name, label)} FROM {quote_ident(table.name)} "
                    f"WHERE {_col(table.name, number)} > {bound}"
                )
                cond = f"{number.name} greater than {bound}"
            else:
                right = f"SELECT {_col(table.name, label)} FROM {quote_ident(table.name)}"
                cond = f"any {label.name}"
            sql = f"{left} INTERSECT {right}"
            found.append(
                Candidate(
                    HARD,
                    "set_op",
                    _compact(sql),
                    (table.name,),
                    f"Which {label.name} values in {table.name} equal {shown} and also satisfy {cond}?",
                )
            )
        sql = (
            f"SELECT {_col(table.name, label)} FROM {quote_ident(table.name)} "
            f"EXCEPT SELECT {_col(table.name, label)} FROM {quote_ident(table.name)}"
        )
        if label.samples:
            lit = sql_literal(label.samples[0], label.kind)
            shown = display_literal(label.samples[0], label.kind)
            sql += f" WHERE {_col(table.name, label)} = {lit}"
            question = (
                f"Which {label.name} values are in {table.name} except those equal to {shown}?"
            )
        else:
            question = f"Which {label.name} values are selected from {table.name} by an except?"
            continue
        found.append(Candidate(HARD, "set_op", _compact(sql), (table.name,), question))
    return found


def _hard_bool_group(schema: Schema) -> list[Candidate]:
    found: list[Candidate] = []
    for tables, ons in _paths(schema, 2):
        host = _table_with_text_and_number(schema, tables)
        if host is None:
            continue
        text_col = _first_sampled(host, "text")
        num = _first_sampled(host, "number")
        group = _group_col(host)
        if text_col is None or num is None or group is None or not text_col.samples or not num.samples:
            continue
        tlit = sql_literal(text_col.samples[0], text_col.kind)
        nlit = sql_literal(_less_than_bound(num.samples[0]), "number")
        shown = display_literal(text_col.samples[0], text_col.kind)
        base = (
            f"SELECT {_col(host.name, group)}, COUNT(*) AS agg_value "
            f"FROM {_join_from(tables, ons)} WHERE "
        )
        sql_and = (
            base
            + f"{_col(host.name, text_col)} = {tlit} AND {_col(host.name, num)} > {nlit} "
            + f"GROUP BY {_col(host.name, group)}"
        )
        found.append(
            Candidate(
                HARD,
                "join_group_bool",
                _compact(sql_and),
                tables,
                f"For each {group.name}, how many joined {tables[0]} and {tables[1]} rows have "
                f"{text_col.name} equal to {shown} and {num.name} greater than {nlit}?",
            )
        )
        other = text_col.samples[1] if len(text_col.samples) > 1 else text_col.samples[0]
        olit = sql_literal(other, text_col.kind)
        oshown = display_literal(other, text_col.kind)
        sql_or = (
            base
            + f"{_col(host.name, text_col)} = {tlit} OR {_col(host.name, text_col)} = {olit} "
            + f"GROUP BY {_col(host.name, group)}"
        )
        found.append(
            Candidate(
                HARD,
                "join_group_bool",
                _compact(sql_or),
                tables,
                f"For each {group.name}, how many joined {tables[0]} and {tables[1]} rows have "
                f"{text_col.name} equal to {shown} or {oshown}?",
            )
        )
    return found


def _execute_filter(
    candidates: Sequence[Candidate],
    *,
    conn: sqlite3.Connection | None,
    sqlite_path: str | Path | None,
    timeout_seconds: float,
) -> list[Candidate]:
    opened: sqlite3.Connection | None = None
    try:
        if conn is None:
            opened = sqlite3.connect(Path(sqlite_path).resolve().as_uri() + "?mode=ro", uri=True)
            conn = opened
        kept: list[Candidate] = []
        for cand in candidates:
            if _query_returns_values(conn, cand.sql, timeout_seconds):
                kept.append(cand)
        return kept
    finally:
        if opened is not None:
            opened.close()


def _query_returns_values(
    conn: sqlite3.Connection, sql: str, timeout_seconds: float
) -> bool:
    started = time.monotonic()
    limit = max(0.05, float(timeout_seconds))

    def _progress() -> int:
        if time.monotonic() - started > limit:
            return 1
        return 0

    conn.set_progress_handler(_progress, 1000)
    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchmany(20)
    except sqlite3.Error:
        return False
    finally:
        conn.set_progress_handler(None, 0)
    if not rows:
        return False
    return any(value is not None for row in rows for value in row)


def _dedupe(candidates: Iterable[Candidate]) -> list[Candidate]:
    seen: set[tuple[str, tuple[str, ...]]] = set()
    kept: list[Candidate] = []
    ordered = sorted(
        candidates,
        key=lambda cand: (
            _DIFFICULTY_RANK.get(cand.difficulty, 9),
            cand.template,
            cand.sql,
        ),
    )
    for cand in ordered:
        signature = (normalized_sql_skeleton(cand.sql), tuple(sorted(cand.tables)))
        if signature in seen:
            continue
        seen.add(signature)
        kept.append(cand)
    return kept


def _sample_values(conn: sqlite3.Connection, schema: Schema, limit: int = 5) -> None:
    for table in schema.ordered_tables():
        for col in table.columns:
            sql = (
                f"SELECT DISTINCT {_col(table.name, col)} FROM {quote_ident(table.name)} "
                f"WHERE {_col(table.name, col)} IS NOT NULL "
                f"ORDER BY {_col(table.name, col)} LIMIT {int(limit)}"
            )
            try:
                rows = conn.execute(sql).fetchall()
            except sqlite3.Error:
                col.samples = []
                continue
            col.samples = [row[0] for row in rows if row and row[0] is not None]


def _paths(schema: Schema, n_tables: int) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    if n_tables < 2:
        return []
    adj: dict[str, list[tuple[str, str]]] = {name: [] for name in schema.tables}
    for fk in schema.foreign_keys:
        cond = (
            f"{_ref(fk.child, fk.child_col)} = {_ref(fk.parent, fk.parent_col)}"
        )
        adj.setdefault(fk.child, []).append((fk.parent, cond))
        adj.setdefault(fk.parent, []).append((fk.child, cond))
    for name in adj:
        adj[name].sort(key=lambda item: (item[0], item[1]))
    found: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    seen: set[frozenset[str]] = set()

    def walk(node: str, tables: list[str], ons: list[str]) -> None:
        if len(tables) == n_tables:
            key = frozenset(tables)
            if key not in seen:
                seen.add(key)
                found.append((tuple(tables), tuple(ons)))
            return
        for nxt, cond in adj.get(node, []):
            if nxt in tables:
                continue
            walk(nxt, tables + [nxt], ons + [cond])

    for start in sorted(adj):
        if not adj[start]:
            continue
        walk(start, [start], [])
    return found


def _join_from(tables: Sequence[str], ons: Sequence[str]) -> str:
    body = quote_ident(tables[0])
    for nxt, cond in zip(tables[1:], ons):
        body += f" INNER JOIN {quote_ident(nxt)} ON {cond}"
    return body


def _join_select(schema: Schema, tables: Sequence[str]) -> str:
    chosen: list[str] = []
    for name in (tables[0], tables[-1]):
        table = schema.tables.get(name)
        if table is None or not table.columns:
            continue
        col = _first_of_kind(table, "text") or table.columns[0]
        piece = _col(table.name, col)
        if piece not in chosen:
            chosen.append(piece)
    return ", ".join(chosen)


def _filter_on_tables(
    schema: Schema, tables: Sequence[str]
) -> tuple[str, str] | None:
    for name in tables:
        table = schema.tables.get(name)
        if table is None:
            continue
        sampled = _first_sampled(table, "text") or _first_sampled(table, "date")
        if sampled and sampled.samples:
            lit = sql_literal(sampled.samples[0], sampled.kind)
            clause = f"{_col(table.name, sampled)} = {lit}"
            bit = f"{sampled.name} equal to {display_literal(sampled.samples[0], sampled.kind)}"
            return clause, bit
        num = _first_sampled(table, "number")
        if num and num.samples:
            lit = sql_literal(_less_than_bound(num.samples[0]), "number")
            clause = f"{_col(table.name, num)} > {lit}"
            return clause, f"{num.name} greater than {lit}"
    return None


def _table_with_text_and_number(schema: Schema, tables: Sequence[str]) -> Table | None:
    for name in tables:
        table = schema.tables.get(name)
        if table is None:
            continue
        if _first_sampled(table, "text") and _first_sampled(table, "number"):
            return table
    return None


def _aggregate_expr(table: Table, group: Column) -> tuple[str, str]:
    for col in table.columns:
        if col.kind == "number" and col.name != group.name:
            return f"AVG({_col(table.name, col)})", f"average {col.name}"
    return "COUNT(*)", "count"


def _group_col(table: Table) -> Column | None:
    for col in table.columns:
        if col.kind == "text" and not col.primary_key:
            return col
    for col in table.columns:
        if not col.primary_key:
            return col
    return table.columns[0] if table.columns else None


def _project_cols(table: Table, n: int) -> list[Column]:
    preferred = [col for col in table.columns if col.kind == "text" and not col.primary_key]
    if len(preferred) < n:
        for col in table.columns:
            if col not in preferred:
                preferred.append(col)
            if len(preferred) >= n:
                break
    return preferred[:n]


def _first_of_kind(table: Table, kind: str) -> Column | None:
    for col in table.columns:
        if col.kind == kind:
            return col
    return None


def _first_sampled(table: Table, kind: str) -> Column | None:
    for col in table.columns:
        if col.kind == kind and col.samples:
            return col
    return None


def _must_col(table: Table, name: str) -> Column:
    found = table.column(name)
    if found is not None:
        return found
    return Column(name=name, kind="text")


def _qualified(table: str, cols: Sequence[Column]) -> str:
    return ", ".join(_col(table, col) for col in cols)


def _col(table: str, col: Column) -> str:
    return f"{quote_ident(table)}.{quote_ident(col.name)}"


def _ref(table: str, column: str) -> str:
    return f"{quote_ident(table)}.{quote_ident(column)}"


def _label(select_list: str) -> str:
    parts = [part.strip().split(".")[-1] for part in select_list.split(",")]
    return " and ".join(parts)


def _less_than_bound(value: Any) -> Any:
    """A number strictly below a sampled value, so `>` still matches that row."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int) and not isinstance(value, bool):
        return value - 1
    if isinstance(value, float):
        return value - 1.0
    text = str(value).strip()
    if re.fullmatch(r"-?\d+", text):
        return int(text) - 1
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text) - 1.0
    return 0


def _greater_than_bound(value: Any) -> Any:
    if isinstance(value, bool):
        return 1
    if isinstance(value, int) and not isinstance(value, bool):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
    text = str(value).strip()
    if re.fullmatch(r"-?\d+", text):
        return int(text) + 1
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text) + 1.0
    return 1


def _cap(rows: list[Candidate], limit: int) -> list[Candidate]:
    return rows[:limit]


def _compact(sql: str) -> str:
    return re.sub(r"\s+", " ", sql).strip()


def _mask_quotes(sql: str) -> str:
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        if sql[i] == "'":
            i += 1
            while i < n:
                if sql.startswith("''", i):
                    i += 2
                    continue
                if sql[i] == "'":
                    i += 1
                    break
                i += 1
            out.append("?")
            continue
        out.append(sql[i])
        i += 1
    return "".join(out)
