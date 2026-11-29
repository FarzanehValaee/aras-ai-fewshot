# ARAS Text-to-SQL

The installable package is in `src/aras_text2sql/`. The five notebooks use the same stages as the CLI. Study settings live in `configs/`, frozen demonstrations in `assets/pools/`, and local data and results in `data/` and `runs/`.

## Install and run the manual smoke check

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv-research
$py = ".\.venv-research\Scripts\python.exe"
& $py -m pip install -e ".[notebooks,evaluation]"
& $py -m aras_text2sql --help
& ".\.venv-research\Scripts\aras-text2sql.exe" --help
& $py -m aras_text2sql check
$pool = & $py -m aras_text2sql build-pool --limit 3
& $py -m aras_text2sql inspect-retrieval --limit 3 --pools-from $pool --draft-sql "SELECT COUNT(*) FROM singer"
```

Use an existing Python 3.12 environment if you prefer. Start the notebooks with the installed project kernel. Relative run and pool paths entered in notebooks start from the project root. Explicit relative CLI arguments start from the current shell directory. Outside the checkout, set `ARAS_PROJECT_ROOT` to the absolute checkout path before running either entry point. `pyproject.toml` defines the dependencies.

For the three-question live smoke run, set `ROUTER_BASE_URL`, `ROUTER_API_KEY` and optionally `SPIDER_CHAT_MODEL` in the project-root `.env`. The connect timeout, read timeout and SDK retry count are optional.

```powershell
$run = & $py -m aras_text2sql predict --split dev --limit 3
& $py -m aras_text2sql predict --resume $run
& $py -m aras_text2sql score --run $run
& $py -m aras_text2sql report --run $run
& $py -m aras_text2sql run --resume $run --retry-failed
```

For an interrupted command, use the run directory under `runs/spider_1/dev/` as `$run`. Resume restores the recorded model, split, cohort and profiles, then checks fingerprints for the inputs, pools and generation code. `--retry-failed` retries infrastructure failures. Invalid SQL stays recorded as a model outcome after the repair policy runs. A reply received just before the checkpoint commit can be requested again.

SQLite records pending and completed work per question and per rewrite batch. A writer lock serializes changes to a run. Completed rows are exported atomically to `predictions/<profile>.jsonl`. Evaluation outputs go to `scores/<evaluator>/`, comparison tables to `reports/` and pool artifacts to `pools/`. Evaluation and reporting need no Router key.

## Profile recipes

| Profile | Pool | Retrieval | Question text |
| --- | --- | --- | --- |
| `zero_shot_clean` | None | None | None |
| `baseline_clean` | Frozen | Structural | Existing |
| `random_clean` | Same frozen pool | Seeded random | Existing |
| `jaccard_clean` | Same frozen pool | Word Jaccard | Existing |
| `deterministic_ring_sql` | Target SQLite | Structural + Jaccard | Model rewrite with template fallback |
| `deterministic_no_rephrase` | Same SQL and IDs | Structural + Jaccard | Templates |

To try a new combination, add a recipe in `configs/profiles.yaml`, for example `extends: deterministic_ring_sql`, `strategy: jaccard`, and `rephrase: false`. Run it with `--profile <name>`. Add `--router` when building model-rephrased pools for live reuse. Pass `--pools-from <run>` to reuse compatible variants or `--base-pools-from <run>` to regenerate question text from the same SQL. The offline rephrasing preview uses templates. Build a separate labelled Train artifact with `build-pool --from-train --limit 100`. Frozen pool provenance is documented in [assets/pools/README.md](assets/pools/README.md).

## Dataset protocols

- **Spider 1.0** defaults to Dev. Freeze settings before selecting Test. `local_sqlite` reports execution against the local database. For paper metrics, install the Test Suite with its distilled databases, then run `score --run $run --evaluator spider_test_suite`. Use `--export-only` to prepare aligned inputs. The default evaluator location is `data/evaluators/spider_test_suite/`. [Spider Test Suite](https://github.com/taoyds/test-suite-sql-eval)
- **BIRD Dev 20240627** uses `check --dataset bird`. Add `--evidence` on prediction to include the released evidence. The local metric is `bird_local_sqlite`. Use `score --run $run --evaluator bird_execution --export-only` for the upstream BIRD EX input format. To invoke it, install the matching evaluator in `data/evaluators/bird/` and remove `--export-only`. The upstream driver requires all difficulty bands. [BIRD EX documentation](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird#evaluation)
- **Spider 2.0-Lite** uses `check --dataset spider_2_lite --subset sqlite` for local readiness. With the published SQLite databases installed, default scoring exports one SQL file per instance. `score --run $run --evaluator spider_2_lite` sends locally executed CSV results to the official comparator. Install its dependencies and gold resources first. BigQuery and Snowflake remain unavailable. Live cloud execution would require an explicit opt-in, verified read-only access and cost limits. Preserve the subset label on scores. [Spider 2.0-Lite evaluation suite](https://github.com/xlang-ai/Spider2/tree/main/spider2-lite/evaluation_suite)

Use `--suite-dir` for a different evaluator location and `--suite-databases` for a separate Spider Test Suite database directory. Compare scores only on matching release, split or subset, metric, and evidence policy.

## Repository migration

The canonical package contains configuration, selectors, inference and repair, SQLite access, checkpointing, evaluation, and reporting. Django service code, old import aliases, superseded benchmark scripts, duplicate notebooks, and the duplicate requirements file were removed. The forensic, leakage and decontamination tools moved under `aras_text2sql.pools`. The five notebooks under `notebooks/` cover pool inspection, retrieval, debug prediction, run or resume, and saved results. Historical prediction files can still be opened and scored with the current CLI.
