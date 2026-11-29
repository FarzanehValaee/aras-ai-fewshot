# ARAS Few-shot Text-to-SQL — v0.4.0

Research-first refactor of v0.3.0. Develop the method on Spider 1.0, inspect the SQL templates and retrieval stages in notebooks, and run reproducible experiments using the same Python package and CLI. The existing legacy demonstration pool and selector algorithms are retained; this release is not a validated reproduction of any published paper.

## Install (Windows PowerShell)

From the project root, after following `docs/migration.md`:

```powershell
py -3.12 -m venv .venv-research
$py = '.\.venv-research\Scripts\python.exe'
& $py -m pip install -e '.[notebooks,evaluation]'
& $py -m aras_text2sql --help
& $py -m aras_text2sql check --dataset spider_1 --split dev --limit 3
```

Python 3.12 or later is required. For notebook use, select the `.venv-research` Python kernel in VS Code, or start JupyterLab with `& $py -m jupyterlab`. If running outside the repository, set `ARAS_PROJECT_ROOT` to its absolute path. Existing `data/` and `.env` must be copied back; they are not included in the input archive. Never commit `.env` or real credentials.

## Research workflow

| Notebook | Purpose |
| --- | --- |
| `01_dataset.ipynb` | Inspect input questions, SQLite schema and foreign keys |
| `02_sql_generation.ipynb` | Generate SQL candidates and validate them, step by step |
| `03_pool_generation.ipynb` | Select question modes, build pools and compare aligned synthetic variants |
| `04_retrieval.ipynb` | Compare existing selectors using manual question/draft |
| `05_text_to_sql.ipynb` | Inspect the prompts, examples and single prediction |
| `06_experiments.ipynb` | Run/resume multi-profile experiments |
| `07_results.ipynb` | Analyze saved results and export tables/plots |

The notebooks use three Spider Dev questions initially. Enable `LIVE=True` explicitly for model calls. Notebooks 01–06 need local dataset files; notebook 07 only needs a completed run. `configs/models.yaml` holds the model and Router defaults; `.env` supplies secrets and environment overrides. `configs/spider_1.yaml` retains experimental settings and dataset paths, while `configs/profiles.yaml` defines recipes. `bird.yaml` and `spider_2_lite.yaml` are preserved for later experiments.

## Question generation

| Mode | Profile | Meaning |
| --- | --- | --- |
| `original` | `baseline_clean` (also `random_clean`, `jaccard_clean`) | Existing question in the chosen labeled pool; no generation |
| `template` | `deterministic_no_rephrase` | Deterministic question accompanying a generated SQL |
| `llm_rephrase` | `deterministic_ring_sql` | Model sees SQL, schema and template question |
| `llm_direct` | `deterministic_llm_direct` | Model sees SQL and schema, not the template question |

The three synthetic variants share the SQL and IDs. Existing lightweight literal/limit checks and template fallback are retained; no human or semantic judge has been added. A fallback is explicitly marked with `actual_question_generation`. Offline LLM modes are template previews and cannot be used as a live generated pool. The original pool is the frozen ARAS bank, whose train-only provenance is **not established**. To use official Spider Train questions in Original mode, use the existing `build-pool --from-train` command, then define a static profile pointing to the resulting `pools/train.json`; no changes were made to the default bank.

```powershell
# Offline template pool and retrieval preview
$pool = & $py -m aras_text2sql build-pool --profile deterministic_no_rephrase --limit 3
& $py -m aras_text2sql inspect-retrieval --profile deterministic_no_rephrase --pools-from $pool --limit 3 --draft-sql 'SELECT COUNT(*) FROM singer'
# Live comparison (set .env first)
$run = & $py -m aras_text2sql predict --limit 3 --profile deterministic_no_rephrase --profile deterministic_ring_sql --profile deterministic_llm_direct
& $py -m aras_text2sql score --run $run
& $py -m aras_text2sql report --run $run
# Continue an interrupted v0.4 run, or retry failed infrastructure requests
& $py -m aras_text2sql predict --resume $run --retry-failed
```

Repeat `--profile` to choose any combination. Omitting it retains the six original default profiles on Spider; the seventh (Direct) is opt-in. `--router` enables actual model question generation for `build-pool`. `--base-pools-from` and `--pools-from` retain the previous compatible v0.4 reuse behavior. Never reuse v0.3 state or pool snapshots as v0.4 inputs; their fingerprints differ.

## Code map

Core modules are directly under `src/aras_text2sql`: `pipeline.py`, `sql_generator.py`, `pool.py`, `question_generation.py`, `retrieval.py`, `retrieval_hybrid.py`, `skeleton.py`, `prompts.py`, `llm.py`, `database.py`, `config.py`, `experiment.py`, `reporting.py`, `run_state.py`, `artifacts.py`, `cli.py`. Optional inference helpers are `planner.py`, `schema_slice.py`, `ranking_intent.py` and `sql_guard.py`. Dataset and evaluator adapters remain separate because their formats are different. Legacy auditing utilities live in `audit/` and are not used in inference. See `docs/architecture.md`.

The research pipeline generates only SQL, never a natural-language answer/chart. It never directly returns a SQL from an exact-matched example. Zero-shot/Random/Jaccard do not generate draft SQL. Structural selectors use a draft when examples exist. Planner, schema slicing (including adding tables from retrieved examples), ranking hints and repair remain configurable and enabled by default, preserving the old policy where practical; no new controlled protocol has been introduced. To turn a helper off, add under `experiment` in `configs/spider_1.yaml`:

```yaml
  inference:
    planner: false
    repair: false
    schema_slicing: false
    ranking_hint: false
```

## Results and limitations

New outputs are under `results/<dataset>/<split-or-subset>/<run_id>/`, with `manifest.json`, `config.json`, `state.sqlite3`, `pools/`, `pool_features/`, `predictions/`, `retrieval/`, `errors/`, `scores/`, and `reports/`. State is committed per question/batch; the JSONL artifacts are exported after a profile. Reports include JSON/CSV, Markdown, LaTeX and available latency/EX charts in PNG and PDF. Missing scores are not plotted or treated as zeros. The optional notebook dependencies provide pandas and matplotlib.

`archive/runs_v0.3/` contains historical runs supplied in the ZIP, not new experimental results. Original metric definitions and evaluator adapters were retained. The local SQLite metric is for development and is not official Spider Test Suite accuracy. Official evaluators must be installed separately; Spider 2.0-Lite remains SQLite-only for inference. See `docs/datasets.md` and `docs/validation.md`.
