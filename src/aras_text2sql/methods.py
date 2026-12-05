"""
The method entry points. All share the same final SQL prompt.
"""

from .retrieval import random_fewshot, jaccard_fewshot, skeleton_fewshot, hybrid_fewshot
from .skeleton import EASY, MEDIUM, HARD, draft_is_trusted, hard_markers, sql_skeleton

ADAPTIVE_METHOD = "06_adaptive"

METHODS = {
    "01_zero_shot": "zero_shot",
    "02_random": "random",
    "03_jaccard": "jaccard",
    "04_skeleton": "skeleton",
    "05_hybrid": "hybrid",
    ADAPTIVE_METHOD: "adaptive_difficulty_router",
}
DRAFT_METHODS = {"04_skeleton", "05_hybrid", ADAPTIVE_METHOD}


def zero_shot():
    return [], {}


def adaptive_route(question, pools, draft):
    """Choose a selector and a member of the configured pool pair."""
    skeleton = sql_skeleton(draft or "")
    difficulty = skeleton.band4 if skeleton else (HARD if hard_markers(question) else MEDIUM)
    if difficulty == EASY and draft_is_trusted(question, skeleton):
        return "01_zero_shot", None, difficulty
    if difficulty in {EASY, MEDIUM}:
        return "04_skeleton", "icrl", difficulty
    if difficulty == HARD and pools["deterministic"]:
        return "05_hybrid", "deterministic", difficulty
    return "03_jaccard", "icrl", difficulty


def retrieve(method, question, pool, *, k, seed, draft, catalog):
    if method == ADAPTIVE_METHOD:
        routed, kind, difficulty = adaptive_route(question, pool, draft)
        examples = pool[kind] if kind else []
        picked, meta = retrieve(routed, question, examples, k=k, seed=seed, draft=draft, catalog=catalog)
        return picked, {**meta, "strategy": METHODS[method], "routed_method": routed,
                        "routed_pool_kind": kind, "predicted_difficulty": difficulty}
    if method == "01_zero_shot":
        picked, meta = zero_shot()
        k = 0
    elif method == "02_random":
        picked, meta = random_fewshot(question, pool, k, seed)
    elif method == "03_jaccard":
        picked, meta = jaccard_fewshot(question, pool, k)
    elif method == "04_skeleton":
        picked, meta = skeleton_fewshot(question, pool, k, draft, catalog)
    elif method == "05_hybrid":
        picked, meta = hybrid_fewshot(question, pool, k, draft)
    else:
        raise ValueError(f"Unknown method: {method}")
    return picked, {**meta, "strategy": METHODS[method], "requested_k": k,
                    "actual_k": len(picked), "selected_fewshot_ids": [ex.id for ex in picked]}
