# Safe migration from v0.3 on Windows

1. Close notebooks and stop running experiments. In `H:\ARAS\New\ARAS AI Fewshot Paper`, rename `aras-ai-fewshot` to `aras-ai-fewshot_v0.3_backup` (choose another backup suffix if needed). Do not delete it.
2. Extract the ZIP into `H:\ARAS\New\ARAS AI Fewshot Paper` (the ZIP contains one top-level `aras-ai-fewshot/` folder). Do not extract into the old project directory or merge the old source tree.
3. Copy the existing `data/` directory and `.env` from the backup to the new `aras-ai-fewshot/` root. If `data/` already exists, merge only the data contents. If you have custom config files, merge their settings manually; don't overwrite the new default configs. The ZIP has the original uploaded static pools and historic runs. For any additional local runs not in the uploaded ZIP, keep them in the backup or copy them into a separate `archive/local_v0.3/` directory.
4. Create a fresh venv and install with the README commands. Do not copy a virtual environment or stale `__pycache__` folders.
5. Run `check`, then notebooks 01–04, then a three-question live smoke run. After verifying your local environment, keep or remove the old backup at your discretion; never delete the only copy of the datasets, credentials or historical results. The sibling `Papers/` is unaffected.
