# ARAS Few-shot Text-to-SQL v0.6.0

A sequential, reproducible research pipeline for Spider 1. Five methods share
the same final SQL prompt and full schema. The difficulty-aware Skeleton rules,
hybrid scores, 14 SQL template families and question generation prompts are
preserved from the preceding version.

## Install (Windows Command Prompt)

Run from the project root, using Python 3.12 or later. If the existing virtual
environment is already active, skip activation. Do not overwrite an existing .env.

    .venv\Scripts\activate.bat
    python -m pip install -e ".[evaluation]"
    python -m unittest discover -s tests -v

For a new environment: py -3.12 -m venv .venv

Copy .env.example to .env if needed; configure ROUTER_BASE_URL and ROUTER_API_KEY.
The two final model identifiers and the fixed question-generation model are in
experiments/01_first_run.py. Timeouts default to 120s and 5s if not set.

## Data

Spider 1: extract [spider_data.zip](https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view).
[Spider project](https://yale-lily.github.io/spider#getting-started).

    data/spider_1/spider_data/
        train_spider.json
        dev.json
        test.json
        tables.json
        test_tables.json
        database/<db_id>/<db_id>.sqlite
        test_database/<db_id>/<db_id>.sqlite

For evaluator="both", install the [official Test Suite evaluator](https://github.com/taoyds/test-suite-sql-eval)
and [distilled databases](https://drive.google.com/file/d/1mkCx2GOFIqNesD4y8TDAO1yX1QZORP5w/view).

    data/evaluators/spider_test_suite/
        evaluation.py
        exec_eval.py
        database/<db_id>/<db_id>.sqlite
        database/<db_id>/... additional .sqlite files

If NLTK requests tokenizer datasets, install them with
python -m nltk.downloader punkt punkt_tab.

This release runs Spider 1 only. Keep downloaded BIRD and Spider 2 data for future adapters.

## Experiments

Edit SETTINGS in experiments/01_first_run.py. Default: all Spider Dev,
two LLMs, five methods, K=5, three repetitions. Set limit to 100 for a full
30-run 100-question comparison. sample_seed fixes the evaluation questions
across all model/method/repeat combinations. random_seeds controls random
demonstrations.

    python experiments\01_first_run.py --check
    python experiments\01_first_run.py

For a smaller smoke test, --pilot uses 100 questions, first model, one repeat,
local evaluation and a separate output directory.

    python experiments\01_first_run.py --pilot --check
    python experiments\01_first_run.py --pilot

--check validates inputs without API calls. For a new experiment copy the
experiment script to e.g. experiments/02_k_sensitivity.py and change its settings.
The script name determines its results directory. run.py is an optional shortcut
to the first experiment.

## Methods and pools

| Method | Retrieval | Pool |
| --- | --- | --- |
| 01_zero_shot | None | None |
| 02_random | Seeded random | Spider Train or custom JSON |
| 03_jaccard | Question token Jaccard | Spider Train or custom JSON |
| 04_skeleton | Difficulty-aware structural ranking with global backfill | Spider Train or custom JSON |
| 05_proposed | Skeleton-first ranking and Jaccard fallback | Synthetic target DB examples |

The conventional pool uses the official Train JSON unless pool_json specifies a
custom JSON. Target database IDs are excluded. For a Train experiment, sampled
target DBs are excluded instead. The internal example fields are id, db_id,
question, sql; input aliases are normalized once. Synthetic rows also store
template questions, difficulty and generation provenance.

Synthetic pools are normally prepared automatically once per session, from the
target schema and DB contents only, not target gold answers. To build a pool
independently for all databases in the configured split:

    python prepare_pool.py --experiment experiments/01_first_run.py --output pools/spider1_dev_synthetic.json

This command resumes interrupted generation or reuses a verified completed pool.
Its checkpoint is next to the output file. Inspect the JSON and per-db logs, then
set synthetic_pool_json to "pools/spider1_dev_synthetic.json" in SETTINGS.
Use a different output name for a different generator or generation setting.

Pool identity checks generation settings, code, DB contents, schema and DB
coverage. Changes in k, final LLMs, repeats and limits can reuse the bank.
Do not edit a frozen bank during an experiment. Ordinary runs also export
results/<experiment>/<session>/pools/synthetic_pool.json, which covers just
the DBs selected for that run. Original generation metadata and raw LLM
responses remain available in each bank.

## Source guide

| File | Responsibility |
| --- | --- |
| experiments/01_first_run.py | Experiment settings |
| methods.py | Five method entry points |
| retrieval.py | Random, Jaccard, structural and hybrid ranking |
| examples.py | Unified few-shot representation and Jaccard |
| skeleton.py | SQL features, difficulty bands and question patterns |
| sql_generator.py | 14 deterministic templates and execution validation |
| question_generation.py | Question prompts, parsing, checks |
| pools.py / pool_cli.py | Pool creation, loading and independent preparation |
| runner.py | Sequential experiment flow |
| run_state.py | SQLite checkpoint and locking |
| reporting.py | CSV/JSON metrics and summaries |
| evaluation.py / database.py | Local EX, official evaluator and read-only SQLite |

## Results and timing

Each session is under results/<experiment>/<timestamp>/, with config.json,
manifest.json, evaluation_questions.json, state.sqlite3, source_snapshot,
pools, runs/<model>/<method>/repeat_<n>, summary_runs.csv/json and
summary_mean.csv/json.

Each run has predictions.csv/jsonl, metrics.json, raw api_calls.jsonl and
api_failures.jsonl if failures occurred. Official evaluator output is in official/.
Question-level records keep SQL, gold SQL, prompts, few-shots, draft, raw response,
accuracy, token counts, and timings.

| Field | Measurement |
| --- | --- |
| draft_sql_generation_seconds | Original draft API time, including reuse; null if absent |
| retrieval_seconds | Few-shot selection |
| final_sql_generation_seconds | Original final API time |
| inference_seconds | Observed online inference through final SQL extraction |
| logical_latency_seconds | Observed inference plus original cached API durations |
| predicted_sql_execution_seconds | Predicted SQL execution and fetch; null if skipped |
| gold_sql_execution_seconds | Gold SQL execution and fetch |
| evaluation_seconds | Local validation/comparison/preview excluding SQL execution |
| processing_seconds | Inference plus local scoring |
| test_suite_seconds | Official evaluator runtime, separately at run level |

Report logical latency for standalone method comparisons; observed latency
reflects draft reuse and resume. Mean, median, population SD and nearest-rank P95
are reported at run level and pooled across repetitions. Offline synthetic pool
preparation is separate from online inference.

elapsed_seconds includes gaps between invocations; active_seconds excludes gaps.
After an abrupt stop, active time is recoverable through the last committed
checkpoint. The duplicate wall_seconds field is removed.

Re-run the same script with identical settings to resume. Successful API results
and completed inference/predictions are checkpointed separately. An interruption
between an external request and its local commit may require repeating that
request. The latest complete session leads to a fresh timestamped directory.
--new explicitly starts a fresh session. Changed code/settings/input fingerprints
prevent accidental mixing of results.

## Upgrade and verification

Back up or commit your existing project. Replace src/ and experiments/ with the
new versions (keep any custom experiments backed up and reapply their settings).
Merge pools/ rather than deleting custom JSON files. Keep data/, results/, .env,
.venv/ and .git/. Do not resume a partially completed older-code session with
this release.

The unit tests run without real API requests or Spider files. They include
regression comparisons to the preceding implementation on a fixed fixture,
mock Router and evaluator contracts, 30-run resume and independent pool reuse.
A real Spider/API/evaluator run must still be validated on your machine.
