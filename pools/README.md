# Few-shot pools

Set pool_json to a conventional JSON file or leave None to use Spider Train.

Example conventional file:

    [{"db_id":"train_database","question":"How many employees?","sql":"SELECT COUNT(*) FROM employees"}]

Use python prepare_pool.py to create a checkpointed synthetic bank. Set
synthetic_pool_json in the experiment to its output path. The format includes
generator identity, per-DB rows, metadata, timings and raw LLM responses.
See the main README.
