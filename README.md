# ARAS Few-shot Text-to-SQL

A sequential, checkpointed research pipeline for Spider 1. Pool construction
and experiment execution are independent. No Django, ORM, Celery, training,
planner or SQL-repair agent is required.

## Research design

| Method | Selection | Pools | Draft SQL |
|---|---|---|---|
| 01_zero_shot | No example | none | final SQL is the shared draft |
| 02_random | Seeded random | all selected variants | no |
| 03_jaccard | Question-token Jaccard | all selected variants | no |
| 04_skeleton | Difficulty-aware structural ranking | all selected variants | yes |
| 05_hybrid | SQL skeleton first, question Jaccard backfill | all selected variants | yes |
| 06_adaptive | Use draft difficulty to choose zero-shot, Skeleton, or Jaccard | each selected pool independently | yes |

Each Method 6 group uses a fixed final model and one selected pool. The
official Spider hardness classifier labels the draft SQL using the target
schema. Easy questions return the draft, medium and hard questions use
method 4's Skeleton selector, and extra-hard questions use method 3's
Jaccard selector. Drafts unsupported by Spider's parser fall back to the
local structural heuristic and then to question wording if needed.
Predictions record the difficulty source, method and pool. Method 6 needs
the Spider Test Suite scripts and evaluation dependencies in local evaluation
mode as well.

The old `05_proposed` is now named `05_hybrid` because the retrieval algorithm
can work with any pool. Its algorithm, and the other selectors, are retained.
The previous results remain separate and valid for the earlier protocol.

With two models and five pools, the design has (1 + 5 × 5) × 2 models × 3 repeats
= 156 runs. Zero-shot runs only once per model/repeat,
not per pool. Draft-based methods reuse exactly the zero-shot SQL for the
same final model, repeat, and question, across every selected pool. Drafts
are NOT shared between final models or repeats. The generator model used to
construct a pool does not generate its inference-time draft. If zero-shot
is excluded, the draft is independently cached per final model/repeat/question.
Draft-based predictions with a separate final request count two logical model
calls. Method 6 counts one when the draft is the final answer. The experiment
pays for the shared draft once.
Each final SQL prompt uses the same full schema and instructions, with only
the selected examples changing. Random selection seeds: 42, 123, 456.

All methods see the same sampled evaluation questions (seed 42).
Original is cross-domain; ICRL and deterministic are in-domain (target
schema/database only). Generation never receives evaluation question text or
gold SQL. The split annotations are read solely to enumerate target DB IDs
during pool preparation. Pool sizes differ; report pool sizes and generation
cost. Generator model and final model are separate experimental factors. Equal-size subsampling, matched domain conditions and generation-budget
controls can be separate ablations; do not interpret this as isolating
generation alone when the domain/size also differ.

## Install

Python >= 3.12. Keep your current `.venv`, `.env`, `data`, `results` and
any previous pool artifacts; do not overwrite historical experiments.

Windows CMD:

```bat
.venv\Scripts\activate
python -m pip install -e ".[evaluation]"
python -m pip check
python -m unittest discover -s tests -v
```

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[evaluation]"
python -m unittest discover -s tests -v
```

Set the API endpoint and key in local `.env` (see `.env.example`).
For official evaluation, install NLTK `punkt_tab` if needed
(`python -m nltk.downloader punkt_tab` on a trusted direct connection;
alternatively install the official NLTK data archive manually).
Keep credentials out of Git.

Expected dataset:
```
data/spider_1/spider_data/
  train_spider.json
  dev.json
  tables.json
  database/<db_id>/<db_id>.sqlite
data/evaluators/spider_test_suite/
  evaluation.py
  exec_eval.py
  database/<db_id>/*.sqlite
```

## 00 — Prepare pools once

Edit `experiments/00_prepare_pools.py` for generation settings and
`experiments/pool_catalog.py` for pool definitions, filenames, and generator
models (shared by 00 and 01). Default: all databases in Spider Dev,
independent of the pilot's sample size. The catalog contains these pools:

| Pool alias | Generator model | Question generation | Default |
|---|---|---|---|
| original | none | human-annotated Spider Train | yes |
| icrl_qwen36 | Qwen 3.6 | ICRL-inspired | yes |
| deterministic_qwen36 | Qwen 3.6 | deterministic SQL + LLM rephrase | yes |
| icrl_qwen38 | Qwen 3.8 | ICRL-inspired | yes |
| deterministic_qwen38 | Qwen 3.8 | deterministic SQL + LLM rephrase | yes |
| icrl_deepseek | DeepSeek | ICRL-inspired | optional |
| deterministic_deepseek | DeepSeek | deterministic SQL + LLM rephrase | optional |
| icrl_gemma4 | Gemma 4 | ICRL-inspired | optional |
| deterministic_gemma4 | Gemma 4 | deterministic SQL + LLM rephrase | optional |
| deterministic_template | none | deterministic SQL + template question | optional |

All LLM-generated pools use T=0 by default. The default evaluation matches
each final model to pools produced by the same model.
Original pool copies the original annotated question and SQL into a uniform
format and excludes all databases in the target split. For Dev, this normally
retains all 7,000 train_spider.json examples.

```bat
python experiments\00_prepare_pools.py --check
python experiments\00_prepare_pools.py
```

Or build each separately:
```bat
python experiments\00_prepare_pools.py --pool original
python experiments\00_prepare_pools.py --pool icrl_qwen36 --pool deterministic_qwen36
python experiments\00_prepare_pools.py --pool icrl_qwen38 --pool deterministic_qwen38
python experiments\00_prepare_pools.py --pool icrl_deepseek --pool deterministic_deepseek
python experiments\00_prepare_pools.py --pool deterministic_template
```

Or prepare every variant (includes the template-only pool):
```bat
python experiments\00_prepare_pools.py --all-pools --check
python experiments\00_prepare_pools.py --all-pools
```

Original needs no API. Deterministic in `template` mode needs no API.
The ICRL-informed adaptation uses FK traversals and samples, then LLM pair
generation, keyword reward, textual-feedback call and revised-pair call.
Easy examples skip refinement; default 60 requested pairs per database,
balanced across the three skeleton bands. It deduplicates and validates
read-only SQL, checks structural band/table scope, and rejects empty/all-null
results. The requested quota is a target, not a guarantee; actual counts are
saved. A DB must have at least 5 valid examples by default. The deterministic
generator keeps its existing 14 template families and optional rephrasing
or direct question generation; it reports actual counts too. SQL execution and
heuristic checks are not proof of semantic question/SQL alignment.

ICRL is a **standalone ICRL-inspired implementation**, based on the schema
traversal, reward and textual feedback idea from Toteja et al. (COLING 2025,
https://aclanthology.org/2025.coling-main.692/), and the keyword weights from
the team's legacy main branch. It is NOT an exact reproduction of the paper
or the legacy Django implementation. No model parameters are updated.

Outputs:
```
pools/spider1_dev_original.json
pools/spider1_dev_icrl_<model>.json
pools/spider1_dev_deterministic_<model>.json
pools/spider1_dev_deterministic_template.json
pools/*_checkpoint/state.sqlite3
```

Each JSON contains provenance, generation settings, rows, summary, and (for
synthetic pools) per-database generation calls, prompts, responses and failures.
Each successful API call is checkpointed. If interrupted, rerun the same
command. A completed pool is reused, not regenerated or overwritten. If
generation settings/code change, choose a new filename for that pool in the shared catalog; the old pool remains untouched. The experiment
runner accepts compatible previously frozen pools without regenerating them.
It checks the saved generator model, pool kind, split, and deterministic
question mode, plus data/schema compatibility and minimum example count.

## 01 — Compare the matrix

Edit `experiments/01_first_run.py`. The pool paths must correspond to the
generated JSON files. Settings include evaluation dataset, split, limit,
models, k, repetitions, evaluation mode and timeouts.

```bat
python experiments\01_first_run.py --check
python experiments\01_first_run.py --limit 10 --repeats 1
python experiments\01_first_run.py
```

The first command verifies all inputs without inference. The second runs
10 questions with one repeat. The third uses the settings in the script.
Keep settings unchanged to resume an interrupted run, or use `--new` to
start a fresh run.

To compare only a subset of pools use e.g.:
```bat
python experiments\01_first_run.py --pool icrl_qwen36 --pool deterministic_qwen36
```
To select all configured evaluation pools in one session:

```bat
python experiments\01_first_run.py --all-pools --check
python experiments\01_first_run.py --all-pools --limit 10 --repeats 1
python experiments\01_first_run.py --all-pools
```

Run only method 6 with one pool using, for example,
`python experiments\01_first_run.py --adaptive-only --pool icrl_qwen36`.
Repeat `--pool` to run separate groups for additional pools.

Each pool-subset selection uses its own experiment name. A separate subset
run performs its own zero-shot baseline. For a shared zero-shot across all
pools, run the full matrix in one invocation. `--pilot` selects 100 questions,
first model, one repeat, local EX only. Override `--limit` if needed.

For new experiments, copy 01 to a new filename and edit settings. For full Dev,
set limit=None. For Test, use separate test data and separately prepared
test pools, and freeze configurations selected on Dev.

## Results and resumption

```
results/01_first_run/<timestamp>/
    config.json
    manifest.json
    evaluation_questions.json
    source_snapshot/
    state.sqlite3
    pools/<pool_alias>.json
    runs/<model>/01_zero_shot/repeat_01/
    runs/<model>/<pool>/<method>/repeat_01/
    summary_runs.csv / .json
    summary_mean.csv / .json
```

Each run includes predictions, prompts, draft SQL, selected examples, SQL results,
latency/tokens/API calls, official evaluator files and metrics. Summary rows
distinguish pool alias, pool kind, generator model, final model, method and repeat;
means and standard deviations are
grouped by pool/model/method. Official difficulty counts/rates are included
when the evaluator emits the standard five-column table. Test Suite Accuracy
is the primary metric; local EX remains a diagnostic. The underlying official
evaluator is unchanged. No calls to the LLM occur in the evaluator.

With the same settings, code, pools and data, interrupted runs resume from
SQLite checkpoints. `--new` starts a separate session. Old results are left
untouched. Source, settings, pool files, data, and evaluator inputs are hashed.
Physical inference time and logical inference time (including reused draft)
are both recorded. The pool construction cost is recorded separately in the
pool JSON; it is not duplicated in online inference timings.

## Offline tests

```bat
python -m unittest discover -s tests -v
```

Tests use mock LLM responses and a tiny temporary SQLite dataset. They verify
pool freezing, cross-domain exclusion, refinement, checkpointing, the 78-run
matrix, generator-model identity, all six pool variants, per-model/per-repeat
shared drafts and reporting. They are not a live Spider benchmark.
