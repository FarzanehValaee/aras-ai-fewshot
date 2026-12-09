# Frozen few-shot pools

Run `python experiments/00_prepare_pools.py` for the original pool and both
Qwen versions, or add `--all-pools` to prepare every catalog entry.
See the root README.
Pool filenames, kinds, generator models and modes are defined in
`experiments/pool_catalog.py`. Each pool is built/copied once, then reused
by any final Text-to-SQL model. Keep JSON files and checkpoints for
reproducibility; transfer them separately to a server if not tracked in Git.
