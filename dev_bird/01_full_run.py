"""Run the Final policies on BIRD Dev with shared evidence and official EX."""
import argparse
from pathlib import Path
from common import ROOT, DATA, MODELS, SPECS, cfg, private_module, read_json
from benchmark import EVALUATOR, SHA, prepare, audit, evaluate
from bird_reports import export
from aras_text2sql.prompts import sql_prompt

OUTPUT = ROOT / "results_bird"


def settings(args, previous=None):
    opts = cfg.arguments(["--models", *MODELS, "--pool", "deterministic", "--repeats", "1", "--seeds", "42"])
    opts.limit = args.limit if args.limit is not None else (previous or {}).get("limit")
    s = cfg.settings(opts)
    s.update(dataset="BIRD 1.0", data_dir=DATA, evaluator="Official BIRD EX", evaluator_sha256=SHA,
             methods={m: label for m, label in cfg.METHODS.items() if m != cfg.RANDOM})
    for plan in s["plans"]:
        plan["pool_spec"] = SPECS[plan["pool_alias"]]
    return s


def runner():
    run = private_module("bird_final", "final/01_full_run.py")
    original_identity, original_process = run.identity, run.process

    def identity(*args):
        sig = original_identity(*args)
        for path in [*Path(__file__).resolve().parent.glob("*.py"), EVALUATOR]:
            sig["source_sha256"][path.relative_to(ROOT).as_posix()] = run.file_hash(path)
        return sig

    def process(s, group, inputs, case, *args):
        # Bind evidence by question ID, even when two questions have identical text.
        def prompt(question, schema, picked):
            template = sql_prompt(question, schema, picked)
            marker = "Benchmark evidence:\n(none)"
            if marker not in template:
                raise ValueError("Final evidence placeholder changed")
            return template.replace(marker, "Benchmark evidence:\n" + (case["evidence"] or "(none)"), 1)
        run.sql_prompt = prompt
        return original_process(s, group, inputs, case, *args)

    run.settings, run.prepare, run.identity = settings, prepare, identity
    run.process, run.evaluate, run.export = process, evaluate, export
    return run


def main(argv=None, *, output=OUTPUT, router=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int)
    p.add_argument("--check", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", nargs="?", const="latest")
    mode.add_argument("--new", action="store_true")
    args = p.parse_args(argv)
    run = runner()
    if args.check:
        previous = None
        if args.resume:
            previous = next(read_json(path)["signature"] for path in sorted(output.glob("*/manifest.json"), reverse=True)
                            if args.resume in ("latest", path.parent.name) and not read_json(path)["completed"])
        s = settings(args, previous["settings"] if previous else None)
        inputs = prepare(s, check=True)
        audit(inputs)
        if previous and run.identity(s, inputs[0], inputs[1], {}) != previous:
            raise ValueError("Resume inputs changed")
        print("Configurations, predictions, planned calls:", run.counts(s, len(inputs[1])))
        print("Pools available:", len(inputs[3]), "of", len(s["plans"]), "| No API calls")
        return
    run.arguments = lambda _: args
    return run.main(output=output, router=router)


if __name__ == "__main__":
    main()
