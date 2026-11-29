"""Offline smoke for Method 5. No API key and no Spider download.

Builds a small concert_singer SQLite database, synthesizes deterministic SQL,
checks execution filtering, then retrieves k=5 with template questions.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_service.agent.deterministic_sql import synthesize_sql
from data_service.agent.hybrid_retrieval import retrieve_hybrid_skeleton_jaccard
from data_service.agent.question_rephraser import build_in_domain_pool, items_to_examples


def build_concert_singer() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE stadium (
            stadium_id INTEGER PRIMARY KEY,
            name TEXT,
            capacity INTEGER,
            city TEXT
        );
        CREATE TABLE singer (
            singer_id INTEGER PRIMARY KEY,
            name TEXT,
            country TEXT,
            age INTEGER,
            is_male TEXT
        );
        CREATE TABLE concert (
            concert_id INTEGER PRIMARY KEY,
            concert_name TEXT,
            year INTEGER,
            stadium_id INTEGER,
            FOREIGN KEY (stadium_id) REFERENCES stadium (stadium_id)
        );
        CREATE TABLE singer_in_concert (
            concert_id INTEGER,
            singer_id INTEGER,
            FOREIGN KEY (concert_id) REFERENCES concert (concert_id),
            FOREIGN KEY (singer_id) REFERENCES singer (singer_id)
        );
        INSERT INTO stadium VALUES
            (1, 'Paris Arena', 50000, 'Paris'),
            (2, 'London Hall', 20000, 'London'),
            (3, 'Empty Ground', 1000, 'Lyon');
        INSERT INTO singer VALUES
            (1, 'Alice', 'France', 30, 'yes'),
            (2, 'Bob', 'France', 40, 'yes'),
            (3, 'Carol', 'USA', 22, 'no'),
            (4, 'Dan', 'USA', 35, 'yes');
        INSERT INTO concert VALUES
            (1, 'Jazz Night', 2014, 1),
            (2, 'Rock Fest', 2015, 1),
            (3, 'Pop Show', 2016, 2);
        INSERT INTO singer_in_concert VALUES
            (1, 1),
            (1, 2),
            (2, 1),
            (3, 3);
        """
    )
    return conn


def main() -> None:
    conn = build_concert_singer()
    raw = synthesize_sql(db_id="concert_singer", conn=conn, timeout_seconds=2.0)
    by_band: dict[str, int] = {}
    for row in raw:
        by_band[str(row["difficulty"])] = by_band.get(str(row["difficulty"]), 0) + 1
    print(f"passed execution filter: {len(raw)}")
    print(
        "by difficulty:",
        {band: by_band.get(band, 0) for band in ("easy", "medium", "hard")},
    )
    missing = [band for band in ("easy", "medium", "hard") if by_band.get(band, 0) < 1]
    if missing:
        raise SystemExit(f"missing difficulty tiers after execution filtering: {missing}")

    with tempfile.TemporaryDirectory() as tmp:
        pool = build_in_domain_pool(
            "concert_singer",
            conn=conn,
            use_llm_rephrase=False,
            cache_dir=tmp,
        )
        cache_file = Path(tmp) / "concert_singer_no_rephrase.json"
        if not cache_file.is_file():
            raise SystemExit(f"missing no-rephrase cache: {cache_file}")
    if any(row.get("user_question") != row.get("template_question") for row in pool):
        raise SystemExit("use_llm_rephrase=False changed a template question")
    examples = items_to_examples(pool)
    if len(examples) < 5:
        raise SystemExit(f"need at least 5 pool rows, found {len(examples)}")

    questions = [
        "How many singers are there?",
        "Which singers have country equal to 'France'?",
        "What are the top 3 stadiums by capacity?",
        "Which stadiums have capacity greater than the average capacity?",
        "What do we get by joining singer and concert?",
    ]
    drafts = [
        None,
        None,
        examples[0].ideal_sql,
        "WITH cte AS (SELECT 1 AS only_one) SELECT only_one FROM cte",
        None,
    ]
    empty = 0
    for question, draft in zip(questions, drafts, strict=True):
        picked, meta = retrieve_hybrid_skeleton_jaccard(
            question,
            examples,
            k=5,
            draft_sql=draft,
        )
        print(
            f"q={question!r} n={len(picked)} "
            f"skeleton_hits={meta['skeleton_hits']} "
            f"jaccard_fallback_hits={meta['jaccard_fallback_hits']}"
        )
        if len(picked) != 5:
            empty += 1
    if empty:
        raise SystemExit(f"{empty} retrievals were short of k=5")
    print("hybrid retrieval: 5/5 questions covered at k=5")
    conn.close()


if __name__ == "__main__":
    main()
