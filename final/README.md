# Spider paper experiment

## Offline statistical analysis

Use Python 3.12 with NumPy and SciPy in the project environment. From the repository root run

```bash
python final/02_statistical_analysis.py --source-run 20261219T144030Z_dc7fdbbd --check
python final/02_statistical_analysis.py --source-run 20261219T144030Z_dc7fdbbd --iterations 20000 --seed 42 --confidence 0.95
```

The source can also be a directory. Check mode validates the seven saved inputs and runs synthetic tests without creating reports. Each full invocation writes a fresh directory under `results_final/02_statistical_analysis/`. No SQL, model or pool generation is involved. Load booktabs in IEEEtran and include the generated table* files with LaTeX input. The primary table overlaps the two detailed tables.

All effects are A minus B in percentage points. For pool comparisons A is Deterministic and B is ICRL. For within-pool comparisons A is the higher method number. Accuracy averages repeats. Sample SD uses the three repeat accuracies (each averaged over models for the aggregate). Wins, losses and ties compare each question's mean correctness, with discordance defined by unequal means. The shared Zero-Shot reference is checked and reused separately for each pool contrast.

Primary inference uses aggregate official TS with a paired database bootstrap. Each question contributes its mean paired difference across three repeats and four fixed models. Draw 20 databases with replacement and divide the sum of their question differences by their total question count, including multiplicity. This targets question-weighted performance. Only 20 clusters are available, so uncertainty estimates can be unstable and large databases influential. Results are conditional on these models and seeds. The secondary question bootstrap draws 1,034 question IDs with replacement. All contrasts share draws within a bootstrap. Both use linear percentile intervals and the two-sided null-centered p = (1 + count of absolute centered replicates at least as large as the absolute observed effect)/(B + 1), with 1e-10 pp tolerance for ties. Intervals are pointwise, not simultaneous.

Holm at 0.05 applies separately to the 10 aggregate TS DAR contrasts across both pools and the five aggregate TS pool contrasts. The other 20 within-pool comparisons form a supplementary family. Repeat this partition separately for EX, each model, each test type and each individual repeat for repeat-level McNemar. These secondary results are exploratory. Each family ID and size is exported. Significance uses adjusted p-values. The contrast-specific tables use the database bootstrap. The significance summary includes all tests.

McNemar uses 1,034 paired binary outcomes per model, either majority correctness (at least two correct repeats) or one repeat. In n01 A fails and B succeeds. The exact two-sided binomial test conditions on n01+n10 and returns p=1 for zero discordance. Majority accuracy differs from mean accuracy. Question-level tests ignore within-database dependence. No pooled McNemar is computed.

Run from the repository root with Python 3.12+, the existing virtual environment, the Spider files under `data/spider_1/spider_data`, the official evaluator under `data/evaluators/spider_test_suite`, its Python dependencies and NLTK punkt_tab. The real run uses the project's router environment variables. Keep credentials in the ignored environment file. Do not copy credentials into source or CLI arguments.

## Commands

```bash
source .venv/bin/activate
python final/01_full_run.py --check
python final/test_offline.py
python -u final/01_full_run.py --limit 10 --new
python -u final/01_full_run.py --new
python -u final/01_full_run.py --resume
```

Only the first two Python commands are offline. The ten-question run uses the same three repeats as the full run. Each run has a separate cache. Use `--resume RUN_ID` for an exact unfinished directory name. Without an ID, resume picks the latest unfinished run and restores its options. Add `--check` to validate before resuming. Matching unfinished runs require explicit resume or new. Only one writer runs at a time. Stop with Ctrl+C and wait for the pause message. Keep the same source, inputs, router and settings to resume. An API error pauses the experiment. Resume retries the failed request. Successful responses already committed to SQLite are reused, even if scoring was interrupted. As with other API clients, a crash between provider execution and the durable commit can leave an unknown outcome.

```bash
python final/01_full_run.py --check --models qwen36 qwen38 --pools deterministic icrl
python final/01_full_run.py --check --model deepseek --pool deterministic
python final/01_full_run.py --check --model gemma4 --pool icrl --pool-model qwen36 --repeats 2 --seeds 7 11
python final/01_full_run.py --check --model qwen38 --pool icrl --limit 10 --repeats 1
python final/01_full_run.py --check --split train --model qwen36 --pool deterministic
python final/01_full_run.py --check --split test --model qwen36 --pool deterministic
```

Remove `--check` only to make real requests. Model aliases and prepared pool paths come from the shared catalog. By default the generator follows the chosen model. Missing or incompatible pools stop preflight. There is no pool-building step. Sampling uses seed 42 once and keeps the original row order. Train exclusions are applied after sampling, with IDs and reasons written to excluded_questions.json. Use one distinct retrieval seed per repeat, separated by spaces. The defaults are 42, 123 and 456. Provider output can still vary at temperature zero.

## Protocol

Defaults in config.py select all 1,034 Dev questions, Qwen 3.6, Qwen 3.8, DeepSeek V4 Flash and Gemma 4 31B in that order, each with its own Deterministic and ICRL pools, K=5, temperature zero, 4096 maximum tokens and three repeats. The runner finishes all repeats of one model before starting the next. Within each repeat it processes one question at a time, first Zero-Shot, then Deterministic and ICRL. Each pool adds four requests and one offline DAR prediction. The full run has 132 method configurations, 136,488 predictions and 111,672 successful requests. The ten-question pilot has 1,320 predictions and 1,080 successful requests. Running the pilot and full experiment separately incurs both costs. An explicit single-model --pool-model override is for exploratory use only. The same saved Zero-Shot SQL is the draft for S, Joint Q+S and DAR. The shared prompt and original selectors are used. Joint Q+S calls the existing Hybrid selector unchanged.

DAR uses the official Spider parser on the draft, then the four-band SQL skeleton, then question markers (hard if present, medium otherwise). The mapping is fixed.

| Effective difficulty | Reused prediction | Logical calls |
|---|---|---:|
| easy | Zero-Shot | 1 |
| medium | SQL Skeleton Similarity (S) | 2 |
| hard | Joint Q+S | 2 |
| extra | Question Similarity (Q) | 2 |

Gold labels and reference SQL are evaluation-only. Local EX compares execution results. Official TSA uses the same per-question execution matcher, value preprocessing and default flags as the existing Dev CLI. Dev requires complete coverage. For other splits, uncovered questions have null TSA and are excluded from its denominator. Check the reported coverage before comparing scores.

## Output and accounting

Each directory under `results_final/01_full_run/` contains a manifest with hashes, Git revision, source snapshot, sanitized config, selected cases, exclusions and SQLite state. Completed runs export predictions.jsonl and predictions.csv, plus CSV and JSON tables. The summary averages repeat-level scores with sample SD (null for a single repeat). Metrics are fractions, times are seconds. Missing token usage remains null. Grouped difficulty tables have per-repeat and aggregate versions. Confusion rows are Gold and columns are effective draft levels, counted once per question per repeat within each model and pool. Zero-Shot has pool none. Its scores are also joined into paired_questions by model, repeat and question ID for each pool. Use the same question IDs across repeats when resampling. The overall, per_model and per_pool comparisons average the relevant configurations within each repeat before computing sample SD. Actual calls are summed within each repeat. Parser rates count shared drafts once, while early exits are reported per DAR configuration. cost_totals covers all repeats. Keep enough space for SQLite plus two full prediction exports. In paired_comparison positive deltas favor method B. Empty error tables are valid.

Actual API calls include failed attempts recorded before resume. Retry count records those failures per final request. DAR has zero actual requests and copies the selected prediction and evaluation. Actual tokens count successful provider usage only. Zero-Shot and easy DAR charge the only call as final, with zero separate draft cost. Draft fields for Random and Q provide context for analysis but their separate draft costs are zero. Non-easy DAR charges one draft and one final call including on the Q route. Logical latency adds retrieval, prompt preparation, final generation, applicable draft latency and routing. Evaluation is outside logical latency. Actual processing measures the successful processing pass, including evaluation for the five generated predictions. On DAR the classification was already timed with the Zero-Shot row and the copy is timed separately. The machine time spent offline between resumes is excluded from active time.

The optional replay test reads the archived Qwen Dev decisions if available. The final experiment never reads previous experiment results. Source snapshots and prediction exports contain research data and prompts. Keep the whole output tree out of Git.
