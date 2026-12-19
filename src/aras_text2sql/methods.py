"""
The method entry points. All share the same final SQL prompt.
"""

from .retrieval import random_fewshot, jaccard_fewshot, skeleton_fewshot, hybrid_fewshot, rrf_fewshot
from .skeleton import EASY, MEDIUM, HARD, hard_markers, sql_skeleton

ADAPTIVE_METHOD = "06_adaptive"

METHODS = {
    "01_zero_shot": "zero_shot",
    "02_random": "random",
    "03_jaccard": "jaccard",
    "04_skeleton": "skeleton",
    "05_hybrid": "hybrid",
    ADAPTIVE_METHOD: "adaptive_difficulty_router",
    "07_rrf": "reciprocal_rank_fusion",
}
DRAFT_METHODS = {"04_skeleton", "05_hybrid", ADAPTIVE_METHOD, "07_rrf"}


def zero_shot():
    return [], {}


def adaptive_route(question, draft, spider_difficulty=None):
    """Choose a selector from the draft's estimated difficulty."""
    difficulty = spider_difficulty
    if difficulty is None:
        skeleton = sql_skeleton(draft or "")
        difficulty = skeleton.band4 if skeleton else (HARD if hard_markers(question) else MEDIUM)
    if difficulty == EASY:
        return "01_zero_shot", difficulty
    if difficulty in {MEDIUM, HARD}:
        return "04_skeleton", difficulty
    return "03_jaccard", difficulty


def retrieve(method, question, pool, *, k, seed, draft, catalog, spider_difficulty=None, rrf_c=60):
    if method == ADAPTIVE_METHOD:
        routed, difficulty = adaptive_route(question, draft, spider_difficulty)
        picked, meta = retrieve(routed, question, pool, k=k, seed=seed, draft=draft, catalog=catalog)
        return picked, {**meta, "strategy": METHODS[method], "routed_method": routed,
                        "predicted_difficulty": difficulty,
                        "difficulty_source": "spider" if spider_difficulty else "heuristic_fallback"}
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
    elif method == "07_rrf":
        picked, meta = rrf_fewshot(question, pool, k, draft, catalog, rrf_c)
    else:
        raise ValueError(f"Unknown method: {method}")
    return picked, {**meta, "strategy": METHODS[method], "requested_k": k,
                    "actual_k": len(picked), "selected_fewshot_ids": [ex.id for ex in picked]}
