"""Command-line entry point for ARAS research stages."""

import argparse
import json
from pathlib import Path

from aras_text2sql.config import PROFILES, dataset_config, load

from aras_text2sql.datasets import ROOT, Dataset, check, read_json
from aras_text2sql.experiment import Experiment, run_group, score
from aras_text2sql.pipeline import configured_router, load_environment
from aras_text2sql.reporting import report


def _study_options(parser):
    _dataset_options(parser)
    parser.add_argument("--profile", action="append", help="Repeat for a subset; defaults to the six paper profiles.")
    parser.add_argument("--db-id", help="Keep questions for one target database.")
    parser.add_argument("--model", help="Override SPIDER_CHAT_MODEL for this run.")
    parser.add_argument("--config", type=Path, help="Alternate study YAML with an experiment mapping.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    parser.add_argument("--resume", type=Path, help="Continue a run with the original experiment settings.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry recorded infrastructure failures.")
    parser.add_argument("--base-pools-from", type=Path, help="Reuse validated SQL and regenerate question variants.")


def _dataset_options(parser):
    parser.add_argument("--dataset", choices=("spider_1", "bird", "spider_2_lite"))
    parser.add_argument("--split", choices=("train", "dev", "test", "lite"))
    parser.add_argument("--subset", choices=("sqlite", "bigquery", "snowflake", "all"))
    parser.add_argument("--evidence", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--data-root", type=Path, help="Checkout or alternate local asset root.")
    parser.add_argument("--limit", type=int, help="Keep the first N matching split rows.")


def _score_options(parser):
    parser.add_argument("--evaluator", choices=("local_sqlite", "spider_test_suite", "bird_local_sqlite",
                                                "bird_execution", "spider_2_lite_export", "spider_2_lite"))
    parser.add_argument("--suite-dir", type=Path)
    parser.add_argument("--suite-databases", type=Path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("check", help="Inspect local dataset and evaluator files offline.")
    _dataset_options(preflight)
    _score_options(preflight)
    for name in ("build-pool", "inspect-retrieval", "predict", "run"):
        stage = commands.add_parser(name)
        _study_options(stage)
        if name in {"build-pool", "inspect-retrieval"}:
            stage.add_argument("--router", action="store_true", help="Enable live rephrasing for profiles that use it.")
        if name == "build-pool":
            stage.add_argument("--from-train", action="store_true", help="Build a separate labeled Spider Train pool.")
        if name != "build-pool":
            stage.add_argument("--pools-from", type=Path, help="Reuse saved pools from an earlier run folder.")
        if name == "inspect-retrieval":
            stage.add_argument("--draft-sql", help="Manual SQL draft for offline inspection.")
        if name == "run":
            _score_options(stage)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--run", dest="run_dir", required=True, type=Path)
    evaluate.add_argument("--dataset", choices=("spider_1", "bird", "spider_2_lite"))
    evaluate.add_argument("--split", choices=("dev", "test", "lite"))
    evaluate.add_argument("--export-only", action="store_true", help="Prepare official evaluator input files.")
    _score_options(evaluate)
    summarize = commands.add_parser("report")
    summarize.add_argument("--run", dest="run_dir", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            name = args.dataset or "spider_1"
            root = (args.data_root or ROOT).resolve()
            split = args.split or dataset_config(name, root)["default_split"]
            data = Dataset(name, split, evidence=args.evidence, subset=args.subset, root=root)
            print(json.dumps(check(data, limit=args.limit, evaluator=args.evaluator, suite_dir=args.suite_dir,
                                   suite_databases=args.suite_databases), indent=2))
            return
        if args.command == "report":
            output = report(args.run_dir.resolve())
        elif args.command == "score":
            output = score(args.run_dir, evaluator=args.evaluator, dataset=args.dataset, split=args.split,
                           export_only=args.export_only, suite_dir=args.suite_dir, suite_databases=args.suite_databases)
        else:
            load_environment()
            saved = read_json(args.resume / "manifest.json") if args.resume else {}
            name = args.dataset or saved.get("dataset", "spider_1")
            if args.command == "build-pool" and (args.from_train or saved.get("operation") == "build-train-pool"):
                from aras_text2sql.pool import build_train_pool

                parameters = saved.get("parameters", {})
                data = Dataset(name, args.split or "train", root=args.data_root or saved.get("dataset_root", ROOT))
                print(build_train_pool(data, limit=args.limit if args.limit is not None else parameters.get("limit"),
                                       output_root=args.output_root, resume=args.resume))
                return
            root = Path(args.data_root or saved.get("dataset_root", ROOT)).resolve()
            split = args.split or saved.get("split") or dataset_config(name, root)["default_split"]
            evidence = args.evidence if args.evidence is not None else saved.get("evidence")
            data = Dataset(name, split, evidence=evidence, subset=args.subset or saved.get("subset"),
                           root=root)
            config = load(args.config or saved.get("config_path"))
            defaults = PROFILES if name == "spider_1" else ("zero_shot_clean",)
            profiles = tuple(dict.fromkeys(args.profile or saved.get("profiles") or defaults))
            unknown = set(profiles) - config["profiles"].keys()
            if unknown:
                parser.error(f"Unknown profiles: {', '.join(sorted(unknown))}")
            live = args.command in {"predict", "run"} or args.router or saved.get("router_adapter") == "RouterClient"
            parameters = saved.get("parameters") or {}
            experiment = Experiment(
                data, profiles, limit=args.limit if args.limit is not None else parameters.get("limit"),
                db_id=args.db_id or parameters.get("db_id"),
                model=args.model or saved.get("model"), router=configured_router() if live else None,
                output_root=args.output_root, pools_from=getattr(args, "pools_from", None) or saved.get("pools_from"),
                base_pools_from=args.base_pools_from or saved.get("base_pools_from"),
                resume=args.resume, retry_failed=args.retry_failed,
                settings=config, capture_prompts=saved.get("inference_settings", {}).get("capture_prompts", False),
            )
            if args.command == "build-pool":
                output = experiment.build_pools()
            elif args.command == "inspect-retrieval":
                output = experiment.inspect(args.draft_sql)
            elif args.command == "predict":
                output = experiment.predict()
            else:
                output = run_group(experiment, evaluator=args.evaluator, suite_dir=args.suite_dir,
                                   suite_databases=args.suite_databases)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(output)


if __name__ == "__main__":
    main()
