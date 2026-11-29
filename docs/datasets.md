# Local datasets

Copy your existing `data/` into the project root. Paths are declared in `configs/spider_1.yaml`, `bird.yaml` and `spider_2_lite.yaml`. For the initial Spider Dev workflow the expected files include `data/spider_1/spider_data/dev.json`, `tables.json`, and `database/<db_id>/<db_id>.sqlite`. `check` reports availability. See the archived v0.3 README for existing evaluator setup instructions and command examples (replace old `runs/` with `results/` for new runs).

Existing official evaluator adapters remain unchanged in purpose. Spider Test Suite requires the upstream evaluator and distilled databases. BIRD official evaluation requires its matching upstream resources. Spider 2.0-Lite inference supports only the SQLite subset; cloud execution is not available. Do not compare metrics across incompatible subsets, splits or releases.
