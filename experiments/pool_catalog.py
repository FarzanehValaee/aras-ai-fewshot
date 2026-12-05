"""Shared pool definitions for 00 (generation) and 01 (evaluation).

Pool generator models are independent of the final Text-to-SQL models.
To create a new variant, add a unique alias and filename here.
"""

QWEN = "rayen-qwen3.6-27b"
DEEPSEEK = "sharif-rayen-deepseek-v4-flash"

DEFAULT_POOLS = ("original", "icrl_qwen", "deterministic_qwen")


def pool_catalog(split="dev"):
    prefix = f"pools/spider1_{split}_"
    return {
        "original": {
            "kind": "original", "model": None,
            "path": prefix+"original.json",
        },
        "icrl_qwen": {
            "kind": "icrl", "model": QWEN,
            "path": prefix+"icrl_qwen.json",
        },
        "icrl_deepseek": {
            "kind": "icrl", "model": DEEPSEEK,
            "path": prefix+"icrl_deepseek.json",
        },
        "deterministic_qwen": {
            "kind": "deterministic", "model": QWEN,
            "question_mode": "llm_rephrase",
            "path": prefix+"deterministic_qwen.json",
        },
        "deterministic_deepseek": {
            "kind": "deterministic", "model": DEEPSEEK,
            "question_mode": "llm_rephrase",
            "path": prefix+"deterministic_deepseek.json",
        },
        "deterministic_template": {
            "kind": "deterministic", "model": None,
            "question_mode": "template",
            "path": prefix+"deterministic_template.json",
        },
    }
