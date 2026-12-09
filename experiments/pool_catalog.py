"""Shared pool definitions for 00 (generation) and 01 (evaluation).

Pool generator models are independent of the final Text-to-SQL models.
To create a new variant, add a unique alias and filename here.
"""

DEEPSEEK = "sharif-rayen-deepseek-v4-flash"
MATCHED_MODELS = {
    "qwen36": "sharif-rayen-qwen3.6-27b",
    "deepseek": DEEPSEEK,
    "gemma4": "sharif-rayen-gemma4-31b",
    "qwen38": "sharif-rayen-qwen3.8-27b",
}

DEFAULT_POOLS = ("original", "icrl_qwen36", "deterministic_qwen36", "icrl_qwen38", "deterministic_qwen38")
MATCHED_POOLS = tuple(
    f"{kind}_{label}" for label in MATCHED_MODELS for kind in ("icrl", "deterministic")
)


def pool_catalog(split="dev"):
    prefix = f"pools/spider1_{split}_"
    pools = {
        "original": {
            "kind": "original", "model": None,
            "path": prefix+"original.json",
        },
        "deterministic_template": {
            "kind": "deterministic", "model": None,
            "question_mode": "template",
            "path": prefix+"deterministic_template.json",
        },
    }
    for label, model in MATCHED_MODELS.items():
        pools[f"icrl_{label}"] = {
            "kind": "icrl", "model": model, "path": f"{prefix}icrl_{label}.json",
        }
        pools[f"deterministic_{label}"] = {
            "kind": "deterministic", "model": model, "question_mode": "llm_rephrase",
            "path": f"{prefix}deterministic_{label}.json",
        }
    return pools
