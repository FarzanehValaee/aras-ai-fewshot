"""
Phase 1: 5 methods x 2 LLMs x 3 repeats on Spider 1 Dev.
"""

from pathlib import Path
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from dotenv import load_dotenv
load_dotenv(ROOT/".env")
from aras_text2sql.runner import launch

# All research experiment settings are here, not in hidden YAML defaults.
SETTINGS = {
    "data_dir": "data/spider_1/spider_data",
    "split": "dev",
    "limit": 10,  # full split; use --pilot for 100 questions
    "sample_seed": 42,
    "models": {
        "qwen": "rayen-qwen3.6-27b",
        "deepseek": "sharif-rayen-deepseek-v4-flash",
    },
    "methods": ["01_zero_shot", "02_random", "03_jaccard", "04_skeleton", "05_proposed"],
    "k": 5,
    "temperature": 0.0,
    "max_tokens": 4096,  # set None only if router requires its own limit
    "repeats": 3,
    "random_seeds": [42, 123, 456],
    # None = official Spider Train JSON. Or use "pools/my_pool.json".
    "pool_json": None,
    # None = generate once per experiment; or use prepare_pool.py output.
    "synthetic_pool_json": None,
    # One fixed generator, shared across both final LLMs.
    "question_model": "rayen-qwen3.6-27b",
    "question_mode": "llm_rephrase",  # template / llm_rephrase / llm_direct
    "question_temperature": 0.0,
    "question_max_tokens": 4096,
    "question_batch_size": 8,
    "max_per_template": 6,
    # Both = local execution + official distilled test suite.
    "evaluator": "both",
    "suite_dir": "data/evaluators/spider_test_suite",
    "sql_timeout": 30,
    "result_rows_limit": 20,  # None = save every returned DB row; SQL and LLM responses always complete
    "evaluator_timeout": 7200,
    "api_timeout": float(os.getenv("REQUEST_READ_TIMEOUT", "120")),
    "connect_timeout": float(os.getenv("REQUEST_CONNECT_TIMEOUT", "5")),
    # All methods use full schema, same prompt, no planner/repair.
}

if __name__ == "__main__":
    launch(SETTINGS, Path(__file__).stem)
