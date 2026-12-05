"""Shortcut for experiments/00_prepare_pools.py."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).resolve().parent/"experiments"/"00_prepare_pools.py"), run_name="__main__")
