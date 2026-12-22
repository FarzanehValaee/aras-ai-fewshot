"""One Qwen 3.6 pass over 100 Spider Train questions using the Final generators."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final"))
run = import_module("01_full_run")


def calibration(s):
    return {**s, "methods": {k: v for k, v in s["methods"].items() if k != run.DAR},
            "routes": {}, "entry_script": "calibration/01_calibration.py"}


def main(argv=None, *, router=None, output=ROOT / "result_calibration"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", nargs="+", choices=["deterministic", "icrl"])
    parser.add_argument("--check", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", nargs="?", const="latest")
    mode.add_argument("--new", action="store_true")
    args = parser.parse_args(argv)
    options = "--model qwen36 --split train --limit 100 --repeats 1 --seeds 42".split()
    if args.pool:
        options.extend(["--pool", *args.pool])
    elif not args.resume:
        options.extend(["--pool", "deterministic", "icrl"])
    if args.check:
        options.append("--check")
    if args.resume:
        options.extend(["--resume", args.resume])
    if args.new:
        options.append("--new")
    return run.main(options, output=output, router=router, profile=calibration)


if __name__ == "__main__":
    main()
