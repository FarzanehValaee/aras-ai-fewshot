# Results

Each new run stores the effective configuration and manifest, hashed inputs, model, profiles, checkpoint SQLite, pool snapshots and derived feature summaries. Per-profile predictions, retrieval metadata and error records are separate JSONL files. Reference SQL is joined only by evaluation; predictions do not contain gold labels. Reports are generated from existing saved evaluator outputs, with matching prediction fingerprints. `comparison.csv`, `comparison.json`, `comparison.md`, `comparison.tex`, and `figures/` appear inside each timestamped report directory when dependencies and applicable scores are available. An accuracy chart is never generated from unscored predictions.

Historical v0.3 output is preserved under `archive/runs_v0.3`. Do not resume it with v0.4. The historical smoke metrics are not paper evidence. Latency and accuracy figures use the actual saved values, not illustrative data.
