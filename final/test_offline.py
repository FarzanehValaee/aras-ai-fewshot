"""Run with python final/test_offline.py. No API credentials or network needed."""
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from config import (ROOT, ZERO, JOINT, SKELETON, DAR, METHODS, ROUTES,
                    settings, arguments)
from aras_text2sql.artifacts import read_json
from aras_text2sql.llm import DownstreamError
from aras_text2sql.retrieval import hybrid_fewshot
from aras_text2sql.evaluation import load_spider_hardness
from aras_text2sql.dataset import SpiderDataset

run = import_module("01_full_run")


class Fake:
    def __init__(self):
        self.calls = 0
        self.fail = True

    def request(self, model, prompt, temperature, max_tokens):
        if self.calls == 13 and self.fail:
            self.fail = False
            raise DownstreamError("simulated interruption")
        self.calls += 1
        return dict(answer="SELECT 1", duration_seconds=0.1,
                    usage=dict(prompt_tokens=20, completion_tokens=5))


class Offline(unittest.TestCase):
    def test_policies_and_cost(self):
        for band, selected in ROUTES.items():
            decision = run.route("", "", None, lambda *_: band)
            self.assertEqual(decision["dar_method"], selected)
            row = dict(selected_method=selected, final_input_tokens=20, final_output_tokens=5,
                       final_generation_seconds=0.1, final_latency_seconds=0.2,
                       decision_seconds=0.01, retry_count=0)
            run.account(row, row.copy(), DAR)
            self.assertEqual(row["logical_tokens"], 25 if selected == ZERO else 50)
            self.assertAlmostEqual(row["logical_latency_seconds"], .21 if selected == ZERO else .41)
            self.assertEqual(row["actual_api_calls"], 0)
        self.assertEqual(run.route("", "find names", None, lambda *_: None)["difficulty_source"], "question")
        self.assertEqual(run.route("SELECT a FROM t", "", None, lambda *_: None)["difficulty_source"], "skeleton")

    def test_config(self):
        for model in ("gemma4", "qwen38", "deepseek", "qwen36"):
            s = settings(arguments(["--model", model, "--pool", "deterministic", "--repeats", "1"]))
            self.assertEqual(s["pool_spec"]["model"], s["model_id"])
            self.assertEqual(s["seeds"], [42])
        cross = settings(arguments("--model deepseek --pool-model qwen36 --seeds 7 11 --repeats 2".split()))
        self.assertEqual(cross["pool_alias"], "icrl_qwen36")
        self.assertEqual(cross["seeds"], [7, 11])
        with self.assertRaises(ValueError):
            settings(arguments("--seeds 1 1 2".split()))

    def test_official_and_joint(self):
        s = settings(arguments(["--limit", "1"]))
        inputs = run.prepare(s)
        case = inputs[1][0]
        goal = case["gold_sql"]
        good = run.evaluate(s, case, goal, inputs)
        self.assertEqual((good["ex"], good["tsa"]), (1, 1))
        bad = run.evaluate(s, case, "SELECT 1, 2", inputs)
        self.assertEqual((bad["ex"], bad["tsa"]), (0, 0))
        db, q = case["db_id"], case["question"]
        pool = inputs[3][db]
        picked, meta = run.retrieve("05_hybrid", q, pool, k=5, seed=42, draft=goal, catalog=inputs[4][db][1])
        ref, scores = hybrid_fewshot(q, pool, 5, goal)
        self.assertEqual(picked, ref)
        self.assertEqual(meta["similarity_scores"], scores["similarity_scores"])

    def test_resume_and_reports(self):
        with TemporaryDirectory() as tmp, patch.object(run, "FinalClient", side_effect=AssertionError):
            output, fake = Path(tmp), Fake()
            with self.assertRaises(DownstreamError):
                run.main(["--limit", "10"], output=output, router=fake)
            with self.assertRaisesRegex(ValueError, "changed"):
                run.main(["--resume", "--seeds", "9", "8", "7"], output=output, router=fake)
            self.assertEqual(fake.calls, 13)
            folder = run.main(["--resume"], output=output, router=fake)
            self.assertEqual(fake.calls, 150)
            self.assertEqual(len(read_json(folder / "summary.json")), 6)
            self.assertEqual(len(read_json(folder / "summary_runs.json")), 18)
            self.assertEqual(len(read_json(folder / "paired_comparison.json")), 90)
            self.assertEqual(sum(r["count"] for r in read_json(folder / "difficulty_confusion_matrix.json")), 30)
            self.assertEqual(sum(r["count"] for r in read_json(folder / "routing_distribution.json")), 30)
            rows = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf8").splitlines()]
            self.assertEqual(len(rows), 180)
            self.assertEqual(sum(r["actual_api_calls"] for r in rows), 151)
            self.assertEqual(sum(r["retry_count"] for r in rows), 1)
            for i in range(0, len(rows), 6):
                batch = {r["method"]: r for r in rows[i:i+6]}
                self.assertEqual(set(batch), set(METHODS))
                dar = batch[DAR]
                chosen = batch[dar["selected_method"]]
                self.assertEqual(dar["actual_api_calls"], 0)
                for key in ("predicted_sql", "final_prompt", "ex", "tsa", "fewshots"):
                    self.assertEqual(dar[key], chosen[key])
                for method, row in batch.items():
                    self.assertEqual(row["question_id"], dar["question_id"])
                    self.assertEqual(row["draft_sql"], batch[ZERO]["predicted_sql"])
                    self.assertEqual(row["logical_tokens"], row["logical_llm_calls"] * 25)
                    if method != DAR:
                        self.assertEqual(row["logical_llm_calls"], 2 if method in (SKELETON, JOINT) else 1)
            self.assertTrue(read_json(folder / "manifest.json")["completed"])

    def test_no_tsa_and_no_new_pool(self):
        s = settings(arguments("--split test --pool deterministic --limit 1".split()))
        inputs = run.prepare(s)
        case = inputs[1][0]
        if case["db_id"] not in inputs[5]:
            self.assertIsNone(run.evaluate(s, case, case["gold_sql"], inputs)["tsa"])
        s["pool_spec"]["path"] = "pools/does_not_exist_for_offline_test.json"
        with self.assertRaises(FileNotFoundError):
            run.prepare(s)

    def test_previous_decisions_if_present(self):
        path = ROOT / "results/04_heuristic_only/20261219T084530Z_3af4783c/predictions.json"
        if not path.exists():
            self.skipTest("Optional previous Dev replay not available")
        classify = load_spider_hardness(ROOT / "data/evaluators/spider_test_suite")
        data = SpiderDataset(ROOT / "data/spider_1/spider_data", "dev")
        count = 0
        for r in read_json(path):
            if r["policy"] != "adaptive_v2" or r["pool"] != "icrl_qwen36":
                continue
            decision = run.route(r["draft_sql"], r["question"], data.schema(r["db_id"])[1], classify)
            self.assertEqual(decision["effective_draft_difficulty"], r["difficulty"])
            self.assertEqual(decision["dar_method"], JOINT if r["selected_method"] == "05_hybrid" else r["selected_method"])
            count += 1
        self.assertEqual(count, 3102)


if __name__ == "__main__":
    unittest.main(verbosity=2)
