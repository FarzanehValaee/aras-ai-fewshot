"""
Frozen training pool or custom JSON; one synthetic pool per target DB.
"""

import sqlite3
from contextlib import closing
from time import perf_counter
from .artifacts import read_json
from .sql_generator import prepare_schema, generate_candidates, validate_candidates, candidates_to_items, schema_summary
from .question_generation import DEFAULT_STYLES, _prompt, _questions_from_text, _accept_question

def conventional_pool(path, target_dbs):
    source = read_json(path)
    if isinstance(source, dict):
        source = source.get("items")
    if not isinstance(source, list):
        raise ValueError("Pool JSON must be an array or {'items': [...]}")
    rows = []
    for i, row in enumerate(source):
        db = row.get("db_id")
        q = row.get("question") or row.get("user_question")
        sql = row.get("query") or row.get("ideal_sql") or row.get("sql") or row.get("gold_sql")
        if not db or not q or not sql:
            raise ValueError(f"Pool row {i} requires db_id, question, SQL")
        # Cross-domain constraint applies even to a custom JSON.
        if db not in target_dbs:
            rows.append({"id":i+1, "db_id":db, "question":q, "sql":sql,
                         "priority":row.get("priority",100)})
    if not rows:
        raise ValueError("No conventional examples remain after excluding target databases")
    return rows

def synthesize(dataset, db_id, *, max_per_template, timeout):
    t = perf_counter()
    with closing(sqlite3.connect(dataset.database(db_id).as_uri()+"?mode=ro", uri=True)) as conn:
        schema = prepare_schema(conn=conn)
        raw = generate_candidates(schema, max_per_template=max_per_template)
        valid = validate_candidates(raw, conn=conn, timeout_seconds=timeout)
    rows = candidates_to_items(db_id, valid)
    return {"rows":rows, "schema":schema_summary(schema), "candidate_count":len(raw),
            "validated_count":len(rows), "duration_seconds":perf_counter()-t}

def rewrite(base, *, mode, batch_size, call):
    rows = [dict(row) for row in base["rows"]]
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start+batch_size]
        style = DEFAULT_STYLES[(start//batch_size)%len(DEFAULT_STYLES)]
        questions = None
        if mode != "template":
            for attempt in range(2):
                prompt = _prompt(batch, base["schema"], style, remind=bool(attempt), mode=mode)
                result = call(f"{start}:{attempt}", prompt)
                questions = _questions_from_text(result["answer"], len(batch))
                if questions is not None:
                    break
        for i,row in enumerate(batch):
            q = questions[i] if questions else ""
            accepted = bool(q and _accept_question(row["sql"], q))
            row.update(question=q if accepted else row["template_question"],
                       question_generation=mode,
                       actual_question_generation=mode if accepted else "template",
                       llm_rephrased=accepted and q != row["template_question"])
    return rows


# Only settings that actually affect synthetic pool generation.
POOL_SETTINGS = ("question_model", "question_mode", "question_temperature",
                 "question_max_tokens", "question_batch_size", "max_per_template", "sql_timeout")


def pool_identity(settings, data, dbs):
    from pathlib import Path
    from .artifacts import file_hash, fingerprint
    module_dir = Path(__file__).parent
    return {
        "settings": {key: settings[key] for key in POOL_SETTINGS},
        "generator_code": {name: file_hash(module_dir/name) for name in
                           ("sql_generator.py", "question_generation.py", "pools.py")},
        "databases": {db: file_hash(data.database(db)) for db in dbs},
        "schema": {db: fingerprint(data.tables[db]) for db in dbs},
    }


def load_synthetic_pool(path, settings, data, dbs):
    """A frozen pool must match generation settings and each target DB."""
    bundle = read_json(path)
    expected = pool_identity(settings, data, dbs)
    actual = bundle.get("identity", {})
    if bundle.get("format") != 1:
        raise ValueError("Unsupported synthetic pool format")
    for key in ("settings", "generator_code"):
        if actual.get(key) != expected[key]:
            raise ValueError(f"Synthetic pool mismatch: {key}. Rebuild or restore the matching settings/code.")
    for key in ("databases", "schema"):
        for db, digest in expected[key].items():
            if actual.get(key, {}).get(db) != digest:
                raise ValueError(f"Synthetic pool mismatch: {key}/{db}")
    for db in dbs:
        entry = bundle.get("pools", {}).get(db)
        if not isinstance(entry, dict) or not isinstance(entry.get("rows"), list):
            raise ValueError(f"Synthetic pool missing: {db}")
        rows = entry["rows"]
        if any(row.get("db_id") != db or not row.get("question") or not row.get("sql")
               for row in rows):
            raise ValueError(f"Invalid synthetic pool rows: {db}")
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate synthetic example IDs: {db}")
    return bundle
