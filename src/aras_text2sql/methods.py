"""
The five method entry points. All share the same final SQL prompt.
"""

from .retrieval import random_fewshot, jaccard_fewshot, skeleton_fewshot, proposed_fewshot

METHODS = {
    "01_zero_shot": "zero_shot",
    "02_random": "random",
    "03_jaccard": "jaccard",
    "04_skeleton": "skeleton",
    "05_proposed": "proposed",
}
DRAFT_METHODS = {"04_skeleton", "05_proposed"}


def zero_shot():
    return [], {}


def retrieve(method, question, pool, *, k, seed, draft, catalog):
    if method == "01_zero_shot":
        picked, meta = zero_shot()
        k = 0
    elif method == "02_random":
        picked, meta = random_fewshot(question, pool, k, seed)
    elif method == "03_jaccard":
        picked, meta = jaccard_fewshot(question, pool, k)
    elif method == "04_skeleton":
        picked, meta = skeleton_fewshot(question, pool, k, draft, catalog)
    elif method == "05_proposed":
        picked, meta = proposed_fewshot(question, pool, k, draft)
    else:
        raise ValueError(f"Unknown method: {method}")
    return picked, {**meta, "strategy": METHODS[method], "requested_k": k,
                    "actual_k": len(picked), "selected_fewshot_ids": [ex.id for ex in picked]}
