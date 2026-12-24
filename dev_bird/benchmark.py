"""BIRD Dev annotations, offline audit and pinned official execution comparator."""
from collections import Counter
from contextlib import closing
import random
import sqlite3
from time import perf_counter
from types import SimpleNamespace

from common import ROOT, BirdSchema, cfg, examples, private_module, read_json
from aras_text2sql.artifacts import file_hash
from aras_text2sql.evaluation import load_spider_hardness
from aras_text2sql.pool_cli import validate_variant

GOLD = ("simple", "moderate", "challenging")
EVALUATOR = ROOT / "data/evaluators/bird/evaluation.py"
SHA = "2f591e559dc2d97e5b35d5b656e80b0c2edf968f0bb5a78ddfd1d88b4bbbc472"


def connect(path, seconds):
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    deadline = perf_counter() + seconds
    conn.set_progress_handler(lambda: perf_counter() > deadline, 10000)
    return conn


def prepare(s, check=False):
    data = BirdSchema()
    data.questions_path = data.root / "dev.json"
    records = read_json(data.questions_path)
    if (len(records) != 1534 or len({r["question_id"] for r in records}) != 1534
            or {r["db_id"] for r in records} != set(data.tables)):
        raise ValueError("Invalid BIRD Dev coverage")
    cases = []
    for i, r in enumerate(records):
        if not r["question"] or not r["SQL"] or r["difficulty"] not in GOLD:
            raise ValueError(f"Invalid record {i}")
        cases.append(dict(question_id=f"bird:dev:{r['question_id']}", bird_id=r["question_id"],
                          row_index=i, db_id=r["db_id"], question=r["question"],
                          evidence=r["evidence"] or "", gold_sql=r["SQL"], gold_difficulty=r["difficulty"]))
    if s["limit"] is not None:
        if not 1 <= s["limit"] <= len(cases):
            raise ValueError("Limit must be 1..1534")
        cases = sorted(random.Random(s["sample_seed"]).sample(cases, s["limit"]), key=lambda c:c["row_index"])
    schemas = {db: data.schema(db) for db in data.tables}
    pools = {}
    for plan in s["plans"]:
        spec, alias = plan["pool_spec"], plan["pool_alias"]
        path = ROOT / spec["path"]
        if check and not path.exists():
            print("MISSING pool, build before inference:", path, flush=True)
            continue
        bundle = validate_variant(path, spec, data, sorted(schemas), s["k"])
        pools[alias] = {db: examples(bundle["pools"][db]["rows"], db) for db in schemas}
    if file_hash(EVALUATOR) != SHA:
        raise ValueError("Unexpected official BIRD evaluator version")
    official = private_module("bird_official", EVALUATOR)
    classify = load_spider_hardness(ROOT / s["suite_dir"])
    print(len(cases), "questions", Counter(c["gold_difficulty"] for c in cases),
          "evidence:", sum(bool(c["evidence"].strip()) for c in cases), flush=True)
    return data, cases, [], pools, schemas, {}, classify, official


def audit(inputs):
    data, cases, _, _, schemas, _, classify, _ = inputs
    parsed, errors = Counter(), []
    for db, (_, catalog) in sorted(schemas.items()):
        batch = [c for c in cases if c["db_id"] == db]
        with closing(connect(data.database(db), 180)) as conn:
            if conn.execute("pragma quick_check").fetchall() != [("ok",)]:
                raise ValueError(f"Corrupt database: {db}")
            real = set(conn.execute("select lower(m.name),lower(p.name) from sqlite_master m "
                                    "join pragma_table_info(m.name) p where m.type='table' and m.name not like 'sqlite_%'"))
            declared = {(t.lower(), col["name"].lower()) for t, cols in catalog.items() for col in cols}
            if real != declared:
                print(db, "schema differences", sorted(real ^ declared)[:10])
            for c in batch:
                start = perf_counter()
                # Health check only. Slow but valid references must not be excluded.
                conn.set_progress_handler(lambda: perf_counter() - start > 900, 10000)
                try:
                    conn.execute(c["gold_sql"]).fetchall()
                except sqlite3.Error as exc:
                    errors.append((c["bird_id"], str(exc)))
                if perf_counter() - start > 30:
                    print("Slow gold:", c["bird_id"], flush=True)
                parsed[bool(classify(c["gold_sql"], catalog))] += 1
        print(db, len(batch), "checked", flush=True)
    print("Gold parser:", parsed, "Gold errors:", errors)
    if errors:
        raise ValueError("Gold SQL audit failed")


def evaluate(s, case, prediction, inputs):
    data, _, _, _, schemas, _, classify, official = inputs
    db = case["db_id"]
    path = data.database(db)
    catalog = schemas[db][1]
    # The pinned comparator runs prediction then reference on the same connection.
    start = perf_counter()
    success, ex, error = False, 0, None
    with closing(connect(path, s["sql_timeout"])) as conn:
        official.sqlite3 = SimpleNamespace(connect=lambda _: conn)
        timings = []
        conn.set_trace_callback(lambda _: timings.append(perf_counter()))
        try:
            if not prediction.strip():
                raise sqlite3.OperationalError("Empty prediction")
            ex = official.execute_sql(prediction, case["gold_sql"], str(path))
            success = True
            if perf_counter() - start > s["sql_timeout"]:
                ex, error = 0, "Official comparison exceeded time limit"
        except (sqlite3.Error, ValueError, OverflowError) as exc:
            success = len(timings) >= 2
            error = ("reference: " if success else "prediction: ") + str(exc)
    return dict(ex=ex, local_correct=ex, execution_success=int(success), status="error" if error else "ok",
                error=error, predicted_sql_execution_seconds=(timings[1] if len(timings)>1 else perf_counter())-start,
                gold_parse_ok=classify(case["gold_sql"], catalog) is not None,
                predicted_parse_ok=classify(prediction, catalog) is not None,
                tsa=None, tsa_seconds=None, tsa_available=False)
