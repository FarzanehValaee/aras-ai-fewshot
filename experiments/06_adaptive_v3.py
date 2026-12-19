"""Replay Adaptive V3 on completed Dev and RRF runs. No model or retrieval calls."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
v2 = import_module("04_heuristic_only")
from aras_text2sql.artifacts import file_hash, fingerprint, new_run_id, read_json, write_json
from aras_text2sql.dataset import SpiderDataset
from aras_text2sql.evaluation import check_suite, load_spider_hardness
from aras_text2sql.reporting import csv_file, experiment_groups, group_name

RRF = ROOT / "results/05_rrf/20261219T090317Z_13c34a81"
V3 = {**v2.ROUTE, "hard": "07_rrf"}
BASE = (v2.ZERO, "02_random", "03_jaccard", "04_skeleton", "05_hybrid", "07_rrf", "06_adaptive")


def validate(folder, rrf, data, cases, suite):
    signatures = []
    for path, n in ((folder, 33), (rrf, 6)):
        manifest = read_json(path / "manifest.json")
        if not manifest.get("completed") or manifest.get("completed_runs") != n:
            raise ValueError(f"Wait for all {n} groups to complete: {path}")
        sig = manifest["signature"]
        s = read_json(path / "config.json")
        if (s != sig["settings"] or s["split"] != "dev" or s["limit"] is not None
                or s["models"] != {"qwen36": v2.MODEL} or set(s["pools"]) != set(v2.POOLS)
                or s["k"] != 5 or s["repeats"] != 3 or s["evaluator"] != "both"
                or sig["cases_sha256"] != fingerprint(list(cases.values())) or len(cases) != 1034):
            raise ValueError(f"Unexpected Dev settings or questions: {path}")
        signatures.append(sig)
    a, b = signatures
    for key in ("inputs", "prompt_version", "pool_sha256", "router_base_url_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"Source mismatch: {key}")
    for key in ("pools", "random_seeds", "sample_seed", "temperature", "max_tokens", "sql_timeout"):
        if a["settings"][key] != b["settings"][key]:
            raise ValueError(f"Setting mismatch: {key}")
    if s["draft_run"] != folder.name or s["rrf_c"] != 60 or s["methods"] != ["07_rrf"]:
        raise ValueError("Expected c=60 RRF using the original zero-shot run")
    inputs = a["inputs"]
    if file_hash(data.questions_path) != inputs["questions"] or file_hash(data.tables_path) != inputs["tables"]:
        raise ValueError("Dev dataset changed")
    for key, path in (("official_scripts", suite), ("distilled_databases", suite / "database")):
        for name, digest in inputs[key].items():
            if file_hash(path / name) != digest:
                raise ValueError(f"Official evaluator input changed: {name}")
    return a["settings"], b["settings"]


def load_extra(folder, config, groups, cases, suite, wanted):
    """Add the real V1 predictions or the separately recorded RRF predictions."""
    for _, _, method, pool, rep, name in experiment_groups(config):
        if method != wanted:
            continue
        path = folder / "runs" / name
        group = {}
        with (path / "predictions.jsonl").open(encoding="utf-8-sig") as f:
            for r in map(json.loads, f):
                qid = r["question_id"]
                if (qid in group or any(r[k] != val for k, val in cases[qid].items())
                        or (r["model"], r["method"], r["pool"], r["repeat"]) != (v2.MODEL, method, pool, rep)
                        or r["draft_source_group"] != group_name("qwen36", v2.ZERO, rep)):
                    raise ValueError(f"Misaligned prediction: {name}/{qid}")
                if method == "07_rrf" and (r["retrieval"]["rrf_c"] != 60 or r["actual_k"] != 5
                                            or not r["draft_from_baseline"] or r["tsa"] not in (0, 1)):
                    raise ValueError(f"Invalid RRF row: {name}/{qid}")
                group[qid] = {k: r[k] for k in ("predicted_sql", "draft_sql", "local_correct",
                    "logical_llm_calls", "input_tokens", "output_tokens", "llm_seconds", "logical_latency_seconds")}
                group[qid]["selected"] = r["retrieval"].get("routed_method", method)
                if method == "07_rrf":
                    group[qid]["tsa"] = r["tsa"]
        if group.keys() != cases.keys():
            raise ValueError(f"Incomplete group: {name}")
        if method == "06_adaptive":
            def lines(filename):
                return (path / "official" / filename).read_text(encoding="utf-8-sig").splitlines()
            for qid, gold, pred in zip(lines("question_ids.txt"), lines("gold.txt"), lines("pred.txt"), strict=True):
                sql, db = gold.split("\t")
                if db != cases[qid]["db_id"] or "key" in group[qid]:
                    raise ValueError(f"Misaligned official input: {qid}")
                group[qid]["key"] = (str(suite), db, sql, pred.strip())
        groups[rep, pool, method] = group, read_json(path / "metrics.json")


def evaluate(groups, workers):
    keys = list(dict.fromkeys(r["key"] for group, _ in groups.values()
                              for r in group.values() if "tsa" not in r))
    scores = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, score in enumerate(executor.map(v2.official, keys, chunksize=4), 1):
            scores[keys[i-1]] = score
            if i % 500 == 0:
                print(f"TSA {i}/{len(keys)}", flush=True)
    for name, (group, old) in groups.items():
        for r in group.values():
            if "tsa" not in r:
                r["tsa"] = scores[r["key"]]
        for field, metric in (("local_correct", "local_execution_accuracy"), ("tsa", "test_suite_accuracy")):
            if abs(statistics.mean(r[field] for r in group.values()) - old[metric]) > 0.000501:
                raise ValueError(f"Source score mismatch: {name}/{field}")


def replay(groups, cases, labels, gold):
    for (rep, qid), estimates in labels.items():
        case = cases[qid]
        effective, source, seconds = estimates["adaptive_v2"]
        heuristic, _, h_seconds = estimates["heuristic_only"]
        for pool in v2.POOLS:
            saved = {m: groups[rep, "none" if m == v2.ZERO else pool, m][0][qid] for m in BASE}
            zero = saved[v2.ZERO]
            routes = {m: (m, 0) for m in BASE}
            routes.update(adaptive_v2=(v2.ROUTE[effective], seconds), adaptive_v3=(V3[effective], seconds),
                          heuristic_only=(v2.ROUTE[heuristic], h_seconds))
            for method, (chosen, decision) in routes.items():
                row = saved[chosen]
                # Only Jaccard routed by a policy needs an additional logical draft.
                extra = zero if method != chosen and chosen == "03_jaccard" else None
                yield dict(**case, repeat=rep, pool=pool, method=method, selected_method=row.get("selected", chosen),
                           gold_difficulty=gold[qid], effective_difficulty=effective, difficulty_source=source,
                           heuristic_difficulty=heuristic, draft_sql=zero["predicted_sql"],
                           predicted_sql=row["predicted_sql"], ex=row["local_correct"], tsa=row["tsa"],
                           logical_calls=row["logical_llm_calls"] + int(extra is not None),
                           decision_seconds=decision, **v2.cost(row, extra, decision))


def paired(rows):
    pairs = defaultdict(dict)
    for r in rows:
        if r["method"] in ("adaptive_v2", "adaptive_v3"):
            pairs[r["pool"], r["repeat"], r["question_id"]][r["method"]] = r
    for (pool, rep, qid), pair in pairs.items():
        a, b = pair["adaptive_v2"], pair["adaptive_v3"]
        hard = a["effective_difficulty"] == "hard"
        if not hard and any(a[k] != b[k] for k in ("selected_method", "predicted_sql", "ex", "tsa", "total_tokens")):
            raise ValueError(f"Non-Hard prediction changed: {qid}")
        yield dict(pool=pool, repeat=rep, question_id=qid, gold_difficulty=a["gold_difficulty"],
                   effective_difficulty=a["effective_difficulty"], v2_sql=a["predicted_sql"],
                   v3_sql=b["predicted_sql"], v2_ex=a["ex"], v3_ex=b["ex"], v2_tsa=a["tsa"],
                   v3_tsa=b["tsa"], ex_delta=b["ex"]-a["ex"], tsa_delta=b["tsa"]-a["tsa"])


def report(output, rows):
    def save(name, table):
        csv_file(output / (name + ".csv"), table)
        write_json(output / (name + ".json"), table)

    save("predictions", rows)
    hard = [r for r in rows if r["effective_difficulty"] == "hard" and r["method"] in ("05_hybrid", "07_rrf")]
    for name, subset, extra in (("comparison", rows, []), ("by_gold", rows, ["gold_difficulty"]),
                                ("by_effective", rows, ["effective_difficulty"]), ("hard_only", hard, [])):
        fields = ["pool", "method"] + extra
        groups = defaultdict(list)
        for r in subset:
            groups[tuple(r[k] for k in fields + ["repeat"])].append(r)
        runs = [dict(zip(fields + ["repeat"], key), **v2.metrics(items),
                     avg_logical_calls=statistics.mean(r["logical_calls"] for r in items))
                for key, items in groups.items()]
        save(name + "_runs", runs)
        save(name, v2.across_repeats(runs, fields))
    pairs = list(paired(rows))
    save("v3_vs_v2", pairs)
    save("hard_pairs", [r for r in pairs if r["effective_difficulty"] == "hard"])
    changes = []
    for pool in v2.POOLS:
        for rep in range(1, 4):
            subset = [r for r in pairs if r["pool"] == pool and r["repeat"] == rep]
            counts = dict(pool=pool, repeat=rep, questions=len(subset))
            for metric in ("ex", "tsa"):
                for label, delta in (("fixed", 1), ("broken", -1), ("unchanged", 0)):
                    counts[metric + "_" + label] = sum(r[metric + "_delta"] == delta for r in subset)
            changes.append(counts)
    save("changes_runs", changes)
    save("changes", v2.across_repeats(changes, ["pool"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rrf", type=Path, default=RRF)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = SpiderDataset(ROOT / "data/spider_1/spider_data", "dev")
    cases = {c["question_id"]: c for c in data.cases()}
    catalogs = {db: data.schema(db)[1] for db in {r["db_id"] for r in cases.values()}}
    suite = check_suite(ROOT / "data/evaluators/spider_test_suite", catalogs)
    config, rrf = validate(v2.SOURCE, args.rrf, data, cases, suite)
    groups = v2.load_groups(v2.SOURCE, config, cases, suite)
    load_extra(v2.SOURCE, config, groups, cases, suite, "06_adaptive")
    load_extra(args.rrf, rrf, groups, cases, suite, "07_rrf")
    if len(groups) != 39:
        raise ValueError("Expected 33 original groups and 6 RRF groups")
    classify = load_spider_hardness(suite)
    labels = {}
    for rep in range(1, 4):
        for qid, case in cases.items():
            zero = groups[rep, "none", v2.ZERO][0][qid]
            for pool in v2.POOLS:
                for method in ("04_skeleton", "05_hybrid", "07_rrf", "06_adaptive"):
                    row = groups[rep, pool, method][0][qid]
                    calls = 1 if row.get("selected") == v2.ZERO else 2
                    if row["draft_sql"] != zero["predicted_sql"] or row["logical_llm_calls"] != calls:
                        raise ValueError(f"Draft/call mismatch: {rep}/{qid}/{pool}/{method}")
            labels[rep, qid] = v2.estimate(zero, catalogs[case["db_id"]], classify)
    print("Verified 39 groups and 3,102 shared draft decisions.", flush=True)
    if args.check:
        return
    gold = {qid: classify(data.records[c["row_index"]]["sql"], None) for qid, c in cases.items()}
    evaluate(groups, args.workers)
    rows = list(replay(groups, cases, labels, gold))
    output = ROOT / "results/06_adaptive_v3" / new_run_id()
    output.mkdir(parents=True)
    report(output, rows)
    write_json(output / "metadata.json", dict(dev=str(v2.SOURCE), rrf=str(args.rrf.resolve()),
               routes_v2=v2.ROUTE, routes_v3=V3, settings=rrf, sd="sample", accuracy_scale="0-1",
               adaptive_v1="saved 06_adaptive", draft_cost="included once for draft-dependent choices"))
    print("Completed:", output)


if __name__ == "__main__":
    main()
