# ARAS Few-shot Text-to-SQL

## Install (Windows Command Prompt)

Install Python 3.12 or later, then run these commands from the project root. If you installed a newer version, replace `-3.12` with its version flag.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -e ".[notebooks,evaluation]"
python -m aras_text2sql --help
```

If your prompt starts with `(.venv)`, use the `python` commands directly. In a new Command Prompt window, activate the existing environment from the project root with `.venv\Scripts\activate.bat`.

- **Notebooks** — Select the `.venv` kernel in VS Code or run `python -m jupyterlab`.
- **Live model calls** — Copy `.env.example` to `.env` and set your Router URL, API key, and model.

## Dataset setup

### Spider 1.0

#### Dataset files

Download `spider_data.zip` and extract it into `data/spider_1/`. The archive creates the `spider_data/` directory shown below. These files are sufficient for `local_sqlite` scoring. [Download `spider_data.zip`](https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view) · [Spider 1.0 project page](https://yale-lily.github.io/spider#getting-started)

```text
data/spider_1/spider_data/
├── train_spider.json
├── dev.json
├── test.json
├── tables.json
├── test_tables.json
├── database/<db_id>/<db_id>.sqlite
└── test_database/<db_id>/<db_id>.sqlite
```

#### Official Test Suite

Install both components to report **Spider Test Suite Accuracy** with `--evaluator spider_test_suite`.

1. **Evaluator code** — Select **Code → Download ZIP** on GitHub. Extract the ZIP and move the contents of its top-level folder into `data/evaluators/spider_test_suite/`. [Official Test Suite evaluator](https://github.com/taoyds/test-suite-sql-eval#setting-up)
2. **Test Suite databases** — Download and extract `testsuitedatabases.zip`. Place each `<db_id>/` directory under `data/evaluators/spider_test_suite/database/` and keep all its `.sqlite` files. [Download `testsuitedatabases.zip`](https://drive.google.com/file/d/1mkCx2GOFIqNesD4y8TDAO1yX1QZORP5w/view)

```text
data/evaluators/spider_test_suite/
├── evaluation.py
├── exec_eval.py
└── database/
    └── <db_id>/
        ├── <db_id>.sqlite
        └── ... (additional .sqlite files)
```

### BIRD Dev (2024-06-27)

#### Dataset files

1. Download `dev.zip` and extract it into `data/bird/`. The archive creates `dev_20240627/`. [Download BIRD `dev.zip`](https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip) · [BIRD project page](https://bird-bench.github.io/)
2. Extract `dev_databases.zip` into `data/bird/dev_20240627/`. Check that each SQLite file is under `dev_databases/<db_id>/`.

```text
data/bird/dev_20240627/
├── dev.json
├── dev_tables.json
└── dev_databases/<db_id>/<db_id>.sqlite
```

#### Official EX evaluator

On GitHub, select **Download raw file** for `evaluation.py` and save it as `data/evaluators/bird/evaluation.py`. Use `--evaluator bird_execution` to score a Dev run with this script. [Official BIRD EX script](https://github.com/AlibabaResearch/DAMO-ConvAI/blob/main/bird/llm/src/evaluation.py)

### Spider 2.0-Lite (SQLite subset)

#### Dataset files

1. Select **Code → Download ZIP** on GitHub. Extract the ZIP and copy the `spider2-lite/` directory into `data/spider_2/`. It contains the questions, schema resources, evaluator, and reference results. [Official Spider2 repository](https://github.com/xlang-ai/Spider2)
2. Download and extract the separate SQLite archive. Place the `.sqlite` files directly in `data/spider_2/spider2-lite/resource/databases/spider2-localdb/`. [Download the official Lite SQLite databases](https://drive.google.com/file/d/1coEVsCZq-Xvj9p2TnhBFoFTsY-UoYGmG/view)

```text
data/spider_2/spider2-lite/
├── spider2-lite.jsonl
├── resource/
│   └── databases/
│       ├── sqlite/
│       └── spider2-localdb/<db_id>.sqlite
└── evaluation_suite/
    ├── evaluate.py
    └── gold/
        ├── spider2lite_eval.jsonl
        └── exec_result/
```

#### Official evaluator

The default `spider_2_lite_export` mode writes prediction files. To score the SQLite results, use `--evaluator spider_2_lite`. Install `google-cloud-bigquery` in the project environment because the evaluator imports it at startup. SQLite result comparison runs without cloud credentials. [Official Lite evaluator](https://github.com/xlang-ai/Spider2/blob/main/spider2-lite/evaluation_suite/evaluate.py)

```bat
python -m pip install google-cloud-bigquery
```

### Verify the installation

From the project root with `.venv` active, run the checks for the benchmarks you downloaded.

```bat
python -m aras_text2sql check --dataset spider_1 --split dev
python -m aras_text2sql check --dataset bird --split dev
python -m aras_text2sql check --dataset spider_2_lite --split lite --subset sqlite
```

Look for `local_ready: true` and an empty `missing_databases` list.
