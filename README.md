# aras-ai-fewshot-text2sql

Few-shot Text-to-SQL research pipeline: build in-domain question/SQL examples, retrieve them, generate SQL, and score the result against Spider or BIRD.

This is one pipeline, not a set of separate projects. Example construction, SQL generation, answer grounding, and evaluation share `configs/repro.yaml` and `experiment_pipeline.ipynb`.

## Contents

- [About](#about)
- [Methods](#methods)
- [Requirements](#requirements)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Offline checks](#offline-checks)
- [Results](#results)

## About

1. **Example construction.** Schema templates and model generation produce question/SQL pairs. A pair is kept only after the SQL runs. See `data_service/services/fewshot_bootstrap.py` and `data_service/agent/icrl.py`.
2. **Text to SQL.** `data_service/agent/pipeline.py` turns a question into a `SELECT`, using the retrieved examples (`_sql_generation_prompt`, `_complete_sql`).
3. **SQL to text.** The same pipeline turns the query result into an English answer (`_grounding_prompt`).
4. **Analysis.** Scripts in `benchmark/`, plus `check_leakage.py` and `pool_forensics.py`, measure pool quality, difficulty, and dev-set leakage.

Method 5 (`deterministic_ring_sql`) adds a pure-Python synthesizer: deterministic SQL templates, optional LLM rephrasing, and hybrid retrieval (SQL skeleton first, question-token Jaccard if fewer than *k* examples match).

## Methods

Switch `PROFILE` in `experiment_pipeline.ipynb`. All profiles keep `row_limit: 0` (no injected `LIMIT 100`) and `SQL_GENERATION_RULES`.

| Profile | Method | Retrieval | Output |
| --- | --- | --- | --- |
| `zero_shot_clean` | 1 | none (`few_shot_k: 0`) | `results/zero_shot_clean/` |
| `baseline_clean` | 2 | skeleton rank on the English pool | `results/baseline_clean/` |
| `random_clean` | 3 | random *k* = 5 from the same pool | `results/random_clean/` |
| `jaccard_clean` | 4 | question-token Jaccard, *k* = 5 | `results/jaccard_clean/` |
| `deterministic_ring_sql` | 5 | in-domain SQL, LLM rephrasing, skeleton then Jaccard, *k* = 5 | `results/deterministic_ring_sql/` |
| `deterministic_no_rephrase` | 5 ablation | same synthesis and retrieval, template questions only | `results/deterministic_no_rephrase/` |

Methods 2–4 read `benchmark/fewshot_pool_strict_en.json`. Method 5 builds one pool per database under `cache/synthetic_pools/` (`<db_id>.json`, or `<db_id>_no_rephrase.json` when rephrasing is off).

## Requirements

- Python 3.11
- A router key for live inference: `ROUTER_API_KEY` or `OPENAI_API_KEY`
- Spider or BIRD files under `data/spider/` or `data/bird/` for a full evaluation

Offline synthesis and retrieval checks do not need an API key or a full Spider download.

## Getting started

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `ROUTER_API_KEY` (or `OPENAI_API_KEY`). Do not commit `.env`. Keys are read from the environment only.

## Usage

Open `experiment_pipeline.ipynb` and set the run knobs in the configuration cell:

```python
PROFILE = "deterministic_ring_sql"  # or any profile in the table above
LIMIT = 20                          # smoke; None = full split
RUN_INFERENCE = True                # False reloads saved artifacts
```

| Run | Settings | Artifacts |
| --- | --- | --- |
| Smoke | `LIMIT = 20`, `RUN_INFERENCE = True` | `predictions_smoke20.jsonl`, `mismatch_cases_smoke20.json`, `summary_smoke20.json` |
| Full | `LIMIT = None`, `RUN_INFERENCE = True` | `predictions.jsonl`, `mismatch_cases.json`, `summary.json` |

Smoke files use a `_smoke20` suffix so they do not overwrite a full run. With `RUN_INFERENCE = False`, the notebook reloads those artifacts, or the bundled `benchmark/sample_notebook_eval.jsonl` demo.

Method 5 calls the rephraser only when `use_llm_rephrase` is true and a router key is set. Otherwise it keeps each template question and does not write the LLM cache.

## Configuration

Experiment parameters live in `configs/repro.yaml` and are loaded by `repro_config.py`. Profile blocks control the pool, *k*, selection strategy, and `results_dir`. API keys are not stored in that file.

Useful paths inside `paths:` (override with environment variables when the lab paths differ):

| Key | Role |
| --- | --- |
| `dev` / `items` | evaluation questions |
| `tables` | `tables.json` |
| `spider_db_dir` | SQLite database directory |
| `pool` | static few-shot pool for Methods 2–4 |
| `results_dir` | default output directory |

The notebook remaps `/var/www/aras-ai-data/...` onto `data/spider/` or `data/bird/` when those local files exist.

## Project layout

```text
configs/repro.yaml                         experiment profiles and paths
experiment_pipeline.ipynb                  smoke and full evaluation
repro_config.py                            load config, apply env overrides
data_service/agent/pipeline.py             Text-to-SQL and answer grounding
data_service/agent/fewshot_skeleton.py     SQL skeletons and difficulty bands
data_service/agent/selection_strategy.py   few-shot selection, including Method 5
data_service/agent/deterministic_sql.py    deterministic SQL templates
data_service/agent/question_rephraser.py   English rephrasing and pool cache
data_service/agent/hybrid_retrieval.py     skeleton match, then Jaccard fallback
benchmark/                                 pools, metrics, and smoke scripts
cache/synthetic_pools/                     per-database Method 5 pools
results/<profile>/                         predictions, mismatches, summary
```

Fixed template pairs: `data_service/services/fewshot_bootstrap.py` (`_template_pairs`).
Model-generated pairs: `data_service/agent/icrl.py` (`generate_pair`).
Easy / medium / hard quotas: `data_service/agent/fewshot_skeleton.py` (`fewshot_quota`).

## Offline checks

No router key and no Spider tree:

```powershell
py -3.11 -m py_compile data_service/agent/deterministic_sql.py data_service/agent/question_rephraser.py data_service/agent/hybrid_retrieval.py
py -3.11 benchmark/smoke_deterministic_ring_sql.py
```

The smoke script builds an in-memory `concert_singer` database, runs execution filtering, and checks that hybrid retrieval returns *k* = 5 for every sample question. `benchmark/smoke_four_methods.py` checks retrieval wiring for Methods 1–4 against the static English pool.

## Results

Each profile writes under `results/<profile>/`:

- `predictions.jsonl` — one row per question (`db_id`, gold SQL, predicted SQL, execution match, difficulty)
- `mismatch_cases.json` — rows that missed or failed
- `summary.json` — execution accuracy, exact set match, and difficulty breakdown

A smoke run writes the same three names with a `_smoke20` suffix.
