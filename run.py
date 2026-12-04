"""Optional shortcut to the first experiment."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).resolve().parent/"experiments"/"01_first_run.py"), run_name="__main__")
