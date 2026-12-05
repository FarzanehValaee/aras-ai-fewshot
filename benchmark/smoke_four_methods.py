"""Retrieval smoke for the four paper methods (LIMIT=20, no LLM).

Writes results/<profile>/retrieval_smoke20.json plus
results/smoke_four_methods_summary.json. Live EX smoke still needs Spider
sqlite + ROUTER_API_KEY; this script only proves retrieval wiring.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_service.agent.selection_strategy import last_selection_meta, select_fewshots
from repro_config import assert_static_pool
from repro_config import load as load_repro_config
from repro_config import overlay as overlay_repro

METHODS = (
    ("zero_shot_clean", "Method 1 Zero-Shot"),
    ("baseline_clean", "Method 2 Skeleton"),
    ("random_clean", "Method 3 Random"),
    ("jaccard_clean", "Method 4 Jaccard"),
)
SMOKE_N = 20


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _load_pool(path: Path) -> list[SimpleNamespace]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("examples") or payload.get("items") or []
    examples = []
    for i, row in enumerate(payload, start=1):
        if not isinstance(row, dict):
            continue
        question = str(row.get("user_question") or row.get("question") or "").strip()
        sql = str(row.get("ideal_sql") or row.get("query") or row.get("gold_sql") or "").strip()
        if not question or not sql:
            continue
        examples.append(
            SimpleNamespace(
                id=int(row.get("id") or i),
                user_question=question,
                ideal_sql=sql,
                priority=int(row.get("priority") or 100),
                official_hardness=row.get("official_hardness") or row.get("hardness"),
            )
        )
    return examples


def _ids(picked: list) -> list[int]:
    return [int(ex.id) for ex in picked if getattr(ex, "id", None) is not None]


def main() -> None:
    cfg = load_repro_config(refresh=True)
    questions_path = ROOT / "benchmark" / "sample_notebook_eval.jsonl"
    questions = _load_jsonl(questions_path)[:SMOKE_N]
    pool_path = ROOT / "benchmark" / "fewshot_pool_strict_en.json"
    pool = _load_pool(pool_path)
    assert_static_pool(pool_path, pool, allow_custom_pool=False)
    if len(questions) < SMOKE_N:
        raise SystemExit(f"need {SMOKE_N} smoke questions, found {len(questions)}")
    if not pool:
        raise SystemExit(f"empty pool: {pool_path}")

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "smoke_n": SMOKE_N,
        "pool": str(pool_path.relative_to(ROOT)),
        "pool_size": len(pool),
        "static_pool_path": str(pool_path.resolve()),
        "static_pool_size": len(pool),
        "pool_source": "static",
        "questions": str(questions_path.relative_to(ROOT)),
        "live_inference": False,
        "live_inference_note": (
            "No Spider sqlite tree and no .env/ROUTER_API_KEY in this checkout. "
            "This smoke only checks retrieval wiring."
        ),
        "methods": {},
    }
    prev_ids: dict[str, list[list[int]]] = {}

    for key, label in METHODS:
        profile = dict(cfg.get(key) or {})
        disable = bool(profile.get("disable_fewshots", key == "zero_shot_clean"))
        k = 0 if disable else int(profile.get("few_shot_k", 5))
        strategy = str(profile.get("selection_strategy") or "full")
        overlay_repro(disable_fewshots=disable, k=k, selection_strategy=strategy)

        rows = []
        nonempty = 0
        for item in questions:
            question = str(item.get("question") or "")
            if disable or k <= 0:
                picked = []
                meta = {
                    "selection_strategy": strategy,
                    "selected_fewshot_ids": [],
                    "similarity_scores": [],
                }
            else:
                picked = select_fewshots(
                    question,
                    pool,
                    strategy=strategy,
                    k=k,
                )
                meta = last_selection_meta() or {}
            ids = _ids(picked)
            nonempty += int(bool(ids))
            rows.append(
                {
                    "db_id": item.get("db_id"),
                    "question": question,
                    "fewshot_ids": ids,
                    "fewshot_n": len(ids),
                    "scores": meta.get("similarity_scores"),
                    "strategy": meta.get("selection_strategy") or strategy,
                }
            )
        out_dir = ROOT / str(profile.get("results_dir") or f"results/{key}")
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact = {
            "profile": key,
            "label": label,
            "k": k,
            "disable_fewshots": disable,
            "selection_strategy": strategy,
            "row_limit": int(profile.get("row_limit", 0) or 0),
            "n": len(rows),
            "nonempty_retrievals": nonempty,
            "rows": rows,
        }
        path = out_dir / "retrieval_smoke20.json"
        path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
        id_lists = [row["fewshot_ids"] for row in rows]
        prev_ids[key] = id_lists
        summary["methods"][key] = {
            "label": label,
            "k": k,
            "disable_fewshots": disable,
            "selection_strategy": strategy,
            "artifact": str(path.relative_to(ROOT)),
            "nonempty_retrievals": nonempty,
            "mean_k": round(sum(len(ids) for ids in id_lists) / len(id_lists), 3),
        }
        print(f"{key}: k={k} strategy={strategy} nonempty={nonempty}/{len(rows)} -> {path}")

    # Pairwise overlap of retrieved id sets (same 20 questions).
    overlaps = {}
    keys = [key for key, _ in METHODS]
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            same = 0
            for a, b in zip(prev_ids[left], prev_ids[right], strict=True):
                if set(a) == set(b):
                    same += 1
            overlaps[f"{left}=={right}"] = same
    summary["identical_id_sets_out_of_20"] = overlaps
    summary_path = ROOT / "results" / "smoke_four_methods_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summary:", summary_path)
    print("identical id-sets:", json.dumps(overlaps))


if __name__ == "__main__":
    main()
