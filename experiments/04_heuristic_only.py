"""Offline Spider Dev replay. No model, retrieval or pool generation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aras_text2sql.artifacts import file_hash, new_run_id, read_json, write_json
from aras_text2sql.dataset import SpiderDataset
from aras_text2sql.evaluation import check_suite, load_spider_hardness
from aras_text2sql.reporting import csv_file, experiment_groups
from aras_text2sql.skeleton import sql_skeleton, hard_markers

SOURCE = ROOT / "results/01_first_run__icrl_qwen36-deterministic_qwen36/20261209T161302Z_9340b06c"
MODEL = "sharif-rayen-qwen3.6-27b"
POOLS = ("icrl_qwen36", "deterministic_qwen36")
ZERO = "01_zero_shot"
ROUTE = {"easy": ZERO, "medium": "04_skeleton", "hard": "05_hybrid", "extra": "03_jaccard"}
POLICIES = ("heuristic_only", "adaptive_v2")


def heuristic(draft, question):
    skeleton = sql_skeleton(draft or "")
    if skeleton:
        return skeleton.band4, "skeleton"
    return ("hard" if hard_markers(question) else "medium"), "text"


def estimate(zero, catalog, classify):
    draft = zero["predicted_sql"]
    start = perf_counter()
    band, source = heuristic(draft, zero["question"])
    elapsed = perf_counter() - start
    start = perf_counter()
    spider = classify(draft, catalog)
    spider_time = perf_counter() - start
    return {"heuristic_only": (band, source, elapsed),
            "adaptive_v2": (spider or band, "spider" if spider else source,
                            spider_time + (0 if spider else elapsed))}


def official(key):
    suite, db, gold, pred = key
    if suite not in sys.path:
        sys.path.insert(0, suite)
    from exec_eval import eval_exec_match
    # Match the official evaluation.py CLI preprocessing and default flags.
    return eval_exec_match(str(Path(suite) / "database" / db / (db + ".sqlite")),
                           pred.replace("value", "1"), gold, False, False, False)


def load_groups(folder, config, cases, suite):
    groups = {}
    for _, _, method, pool, rep, name in experiment_groups(config):
        if method == "06_adaptive":
            continue
        base = folder / "runs" / name
        def lines(filename):
            return (base / "official" / filename).read_text(encoding="utf-8-sig").splitlines()
        group = {}
        with (base / "predictions.jsonl").open(encoding="utf-8-sig") as f:
            for line, qid, gold, pred in zip(f, lines("question_ids.txt"), lines("gold.txt"),
                                             lines("pred.txt"), strict=True):
                row = json.loads(line)
                case = cases[qid]
                sql, db = gold.split("\t")
                if (qid in group or row["model"] != MODEL or db != case["db_id"]
                        or (row["method"], row["pool"], row["repeat"]) != (method, pool, rep)
                        or any(row[k] != v for k, v in case.items())):
                    raise ValueError(f"Misaligned source: {name}/{qid}")
                group[qid] = {k: row[k] for k in (
                    "question", "predicted_sql", "draft_sql", "local_correct", "logical_llm_calls",
                    "input_tokens", "output_tokens", "llm_seconds", "logical_latency_seconds")}
                group[qid]["key"] = (str(suite), db, sql, pred.strip())
        if group.keys() != cases.keys():
            raise ValueError(f"Incomplete source: {name}")
        groups[rep, pool, method] = (group, read_json(base / "metrics.json"))
    return groups


def metrics(rows):
    n = len(rows)
    values = {"questions": n, "ex": statistics.mean(r["ex"] for r in rows),
              "tsa": statistics.mean(r["tsa"] for r in rows)}
    for key in ("input_tokens", "output_tokens", "total_tokens", "llm_seconds", "logical_seconds"):
        total = sum(r[key] for r in rows)
        values[key] = total
        values["avg_" + key] = total / n
    return values


def summarize(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return [dict(zip(fields, key), **metrics(items)) for key, items in groups.items()]


def across_repeats(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    result = []
    for key, items in groups.items():
        out = dict(zip(fields, key), repeats=len(items))
        for k in items[0].keys() - set(fields) - {"repeat"}:
            values = [r[k] for r in items]
            out[k + "_mean"] = statistics.mean(values)
            out[k + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        result.append(out)
    return result


def cost(row, draft=None, decision=0):
    # Skeleton and Hybrid already include the zero-shot call. Jaccard does not.
    calls = [row] if draft is None else [row, draft]
    values = {k: sum(c[k] for c in calls) for k in ("input_tokens", "output_tokens", "llm_seconds")}
    return dict(**values, total_tokens=values["input_tokens"] + values["output_tokens"],
                logical_seconds=sum(c["logical_latency_seconds"] for c in calls) + decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check", action="store_true", help="Validate inputs without running TSA")
    args = parser.parse_args()
    folder = args.source.resolve()
    config = read_json(folder / "config.json")
    manifest = read_json(folder / "manifest.json")
    if not (manifest["completed"] and config["split"] == "dev" and config["k"] == 5
            and config["models"] == {"qwen36": MODEL} and config["repeats"] == 3
            and set(config["pools"]) == set(POOLS)):
        raise ValueError("Expected completed Qwen36 Dev run with both pools, K=5, 3 repeats")
    data = SpiderDataset(ROOT / config["data_dir"], "dev")
    cases = {r["question_id"]: r for r in data.cases()}
    if len(cases) != 1034:
        raise ValueError("Expected 1034 Dev questions")
    catalogs = {db: data.schema(db)[1] for db in {r["db_id"] for r in cases.values()}}
    suite = check_suite(ROOT / config["suite_dir"], catalogs)
    inputs = manifest["signature"]["inputs"]
    for key, path in (("official_scripts", suite), ("distilled_databases", suite / "database")):
        for name, digest in inputs[key].items():
            if file_hash(path / name) != digest:
                raise ValueError(f"Official evaluator input changed: {name}")
    groups = load_groups(folder, config, cases, suite)
    keys = list(dict.fromkeys(r["key"] for group, _ in groups.values() for r in group.values()))
    print(f"{len(cases)} questions, {len(groups)} baseline groups, {len(keys)} unique TSA inputs", flush=True)
    if len(groups) != 27:
        raise ValueError("Expected zero-shot and four baselines per pool and repeat")
    classify = load_spider_hardness(suite)
    decisions = {}
    for rep in range(1, 4):
        for qid, case in cases.items():
            zero = groups[rep, "none", ZERO][0][qid]
            for pool in POOLS:
                for method in ("04_skeleton", "05_hybrid"):
                    row = groups[rep, pool, method][0][qid]
                    if row["draft_sql"] != zero["predicted_sql"] or row["logical_llm_calls"] != 2:
                        raise ValueError(f"Draft mismatch: {qid}/{rep}/{pool}/{method}")
            decisions[rep, qid] = estimate(zero, catalogs[case["db_id"]], classify)
    if args.check:
        print("Draft alignment and both routing policies checked.")
        return
    output = ROOT / "results" / "04_heuristic_only" / new_run_id()
    output.mkdir(parents=True)
    print("Output:", output, flush=True)
    def save(name, rows):
        csv_file(output / (name + ".csv"), rows)
        write_json(output / (name + ".json"), rows)

    tsa = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for i, (key, value) in enumerate(zip(keys, workers.map(official, keys, chunksize=4)), 1):
            tsa[key] = value
            if i % 250 == 0:
                print(f"TSA {i}/{len(keys)}", flush=True)
    for group, previous in groups.values():
        score = statistics.mean(tsa[r["key"]] for r in group.values())
        if abs(score - previous["test_suite_accuracy"]) > 0.000501:
            raise ValueError(f"TSA disagrees with source: {previous['method']} {score}")
    predictions, baselines, confusion = [], [], []
    for rep in range(1, 4):
        counts = Counter()
        for qid, case in cases.items():
            zero = groups[rep, "none", ZERO][0][qid]
            labels = decisions[rep, qid]
            gold = classify(data.records[case["row_index"]]["sql"], None)
            for policy, (band, _, _) in labels.items():
                counts[policy, gold, band] += 1
            for pool in POOLS:
                common = dict(repeat=rep, pool=pool, gold_difficulty=gold,
                              heuristic_difficulty=labels["heuristic_only"][0],
                              v2_difficulty=labels["adaptive_v2"][0])
                for method in (ZERO, "02_random", "03_jaccard", "04_skeleton", "05_hybrid"):
                    row = zero if method == ZERO else groups[rep, pool, method][0][qid]
                    baselines.append(dict(**common, method=method, ex=row["local_correct"],
                                          tsa=tsa[row["key"]], **cost(row)))
                for policy, (band, source, seconds) in labels.items():
                    method = ROUTE[band]
                    row = zero if method == ZERO else groups[rep, pool, method][0][qid]
                    extra = zero if method == "03_jaccard" else None
                    predictions.append(dict(**case, **common, policy=policy, difficulty=band,
                        difficulty_source=source, selected_method=method, draft_sql=zero["predicted_sql"],
                        predicted_sql=row["predicted_sql"], ex=row["local_correct"], tsa=tsa[row["key"]],
                        decision_seconds=seconds, **cost(row, extra, seconds)))
        for policy in POLICIES:
            for gold in ROUTE:
                for band in ROUTE:
                    confusion.append(dict(repeat=rep, policy=policy, gold=gold, estimated=band,
                                          count=counts[policy, gold, band]))
    save("predictions", predictions)
    save("confusion", confusion)
    save("confusion_summary", across_repeats(confusion, ["policy", "gold", "estimated"]))
    for label, rows, dims in (("policy", predictions, ["pool", "policy"]),
                              ("method", baselines, ["pool", "method"])):
        for level in ("", "gold_difficulty", "heuristic_difficulty", "v2_difficulty"):
            fields = dims + ([level] if level else [])
            name = label + ("_by_" + level if level else "")
            runs = summarize(rows, fields + ["repeat"])
            save(name + "_runs", runs)
            save(name + "_summary", across_repeats(runs, fields))
    write_json(output / "metadata.json", dict(source=str(folder), config=config, routing=ROUTE,
               sd="sample", accuracy_scale="0-1", tsa_unique_inputs=len(keys)))
    print("Completed:", output)


if __name__ == "__main__":
    main()
