"""Build and save a reusable synthetic pool, without running evaluations."""

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from aras_text2sql.pool_cli import prepare_pool

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="experiments/01_first_run.py")
    parser.add_argument("--output", default="pools/spider1_dev_synthetic.json")
    args = parser.parse_args()
    settings = runpy.run_path(str(ROOT / args.experiment))["SETTINGS"]
    prepare_pool(settings, ROOT / args.output)
