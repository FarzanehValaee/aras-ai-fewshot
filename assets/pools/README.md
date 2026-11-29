# Frozen pools and provenance

The baseline, seeded random and Jaccard profiles use `fewshot_pool_strict_en.json`. Its bytes are unchanged from the previous benchmark path. The SHA-256 is `a26baaad7ab229e5e2bd0865644c1ae7126b260ab6c6397bc3fb60baccc8f48d`. Train-only provenance has not been established.

The other frozen pool files are the original, English and previously filtered snapshots. New Train exports are saved as separate run artifacts with source row indices and the source split hash. They do not replace these snapshots.

```powershell
& $py -m aras_text2sql.pools.check_leakage --pool assets/pools/fewshot_pool_strict_en.json
& $py -m aras_text2sql.pools.pool_forensics --catalog path/to/source-catalog.json --report runs/pool-forensics.md
& $py -m aras_text2sql.pools.decontaminate_pool --catalog path/to/source-catalog.json --output-dir runs/pool-audit
```

The catalog tools use an exported JSON mapping of source IDs to titles and table lists. Pass `--catalog` to the leakage audit to use that mapping for its database census. By default the census matches table sets inferred from the pool SQL.
