# Current research method

1. Inspect target SQLite tables, columns, sampled values and declared foreign keys.
2. Bind existing deterministic SQL template families and filter executable, nonempty candidates. Assign stable IDs after deduplication.
3. Build template questions, LLM-rephrased template questions, or direct questions from SQL. SQL and IDs are shared; the existing frozen labeled examples instead use original questions. No human/semantic judgment is implemented.
4. At inference, optionally plan; create a draft for structural selectors only; retrieve at most the existing k cap; produce final SQL with a model. The current hybrid is Skeleton-first, then Jaccard fallback, not weighted fusion.
5. Validate read-only SQL, execute and optionally repair. Evaluate against references separately.

The prior ARAS frozen pool has uncertain train-only provenance. Exact-match SQL shortcuts are disabled, but this alone does not establish leakage-free evaluation. Paper novelty, new selection methods, coverage, and controlled ablations remain future research. This release preserves the original model defaults, profile recipes, database paths and selector families where practical, but prompt wording and inference mechanics changed; rerun comparisons rather than mixing v0.3 and v0.4 outcomes.
