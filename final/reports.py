"""Stream large prediction records and keep only compact fields for paired analysis."""
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean, stdev

from config import DAR, METHODS, ROUTES
from aras_text2sql.artifacts import write_json
from aras_text2sql.reporting import csv_file

TOKENS = ("draft_input_tokens", "draft_output_tokens", "final_input_tokens", "final_output_tokens",
          "logical_tokens", "actual_tokens")
TIMES = ("retrieval_seconds", "draft_generation_seconds", "final_generation_seconds",
         "routing_seconds", "logical_latency_seconds", "actual_processing_seconds",
         "predicted_sql_execution_seconds", "tsa_seconds")
MEASURES = ("ex", "tsa", "execution_success", "logical_llm_calls", *TOKENS, *TIMES)


def average(values):
    valid = [v for v in values if v is not None]
    return mean(valid) if valid else None


def metrics(rows):
    return dict(questions=len(rows), tsa_questions=sum(r["tsa"] is not None for r in rows),
                actual_api_calls=sum(r["actual_api_calls"] for r in rows),
                retry_count=sum(r["retry_count"] for r in rows),
                **{k: average(r[k] for r in rows) for k in MEASURES})


def aggregate(runs, fields):
    groups = defaultdict(list)
    for r in runs:
        groups[tuple(r[k] for k in fields)].append(r)
    for key, items in groups.items():
        out = dict(zip(fields, key), repeats=len(items))
        for metric in items[0]:
            if metric in fields or metric == "repeat":
                continue
            values = [r[metric] for r in items if r[metric] is not None]
            out[metric + "_mean"] = mean(values) if values else None
            out[metric + "_sd"] = stdev(values) if len(values) > 1 else None
        yield out


def export(folder, records):
    groups, pairs = defaultdict(list), defaultdict(dict)
    errors, routes, confusion = [], Counter(), Counter()
    keys = (*MEASURES, "gold_difficulty", "effective_draft_difficulty", "actual_api_calls", "retry_count")
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as js, \
         (folder / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = None
        for row in records:
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            js.write(json.dumps(row, ensure_ascii=False) + "\n")
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
            rep, method, qid = row["repeat"], row["method"], row["question_id"]
            compact = {k: row[k] for k in keys}
            groups[rep, method].append(compact)
            pairs[rep, qid][method] = compact
            if method == DAR:
                routes[rep, row["selected_method"]] += 1
                confusion[rep, row["gold_difficulty"], row["effective_draft_difficulty"]] += 1
            if not row["execution_success"] or row["retry_count"]:
                errors.append({k: row[k] for k in ("repeat", "question_id", "db_id", "method", "status",
                                                    "error", "retry_count", "api_errors", "predicted_sql")})

    def save(name, table):
        rows = list(table)
        write_json(folder / (name + ".json"), rows)
        if rows:
            csv_file(folder / (name + ".csv"), rows)
        else:
            (folder / (name + ".csv")).write_text(
                "repeat,question_id,db_id,method,status,error,retry_count,api_errors,predicted_sql\n",
                encoding="utf-8-sig")

    runs = [dict(method=m, label=METHODS[m], repeat=i, **metrics(rows))
            for (i, m), rows in groups.items()]
    save("summary_runs", runs)
    summary = list(aggregate(runs, ["method", "label"]))
    save("summary", summary)
    for name, fields in [("token_summary", TOKENS + ("logical_llm_calls", "actual_api_calls", "retry_count")),
                         ("latency_summary", TIMES)]:
        save(name, ({k: v for k, v in row.items() if k in ("method", "label", "repeats")
                     or k.removesuffix("_mean").removesuffix("_sd") in fields} for row in summary))
    for name, field in (("by_gold_difficulty", "gold_difficulty"),
                        ("by_effective_difficulty", "effective_draft_difficulty")):
        table = []
        for (i, m), rows in groups.items():
            for band in ROUTES:
                subset = [r for r in rows if r[field] == band]
                table.append(dict(method=m, repeat=i, difficulty=band, **metrics(subset)))
        save(name, table)
        save(name + "_summary", aggregate(table, ["method", "difficulty"]))
    repeats = sorted({i for i, _ in groups})
    save("routing_distribution", (dict(repeat=i, difficulty=b, selected_method=m,
                                       count=routes[i, m], fraction=routes[i, m] / len(groups[i, DAR]))
                                  for i in repeats for b, m in ROUTES.items()))
    save("difficulty_confusion_matrix", (dict(repeat=i, gold=g, effective=d, count=confusion[i, g, d])
                                         for i in repeats for g in ROUTES for d in ROUTES))
    save("execution_errors", errors)
    comparisons = []
    for i in repeats:
        matched = [p for (rep, _), p in pairs.items() if rep == i]
        if any(set(p) != set(METHODS) for p in matched):
            raise ValueError("Incomplete paired predictions")
        for a, b in combinations(METHODS, 2):
            for metric in ("ex", "tsa"):
                delta = [p[b][metric] - p[a][metric] for p in matched
                         if p[b][metric] is not None and p[a][metric] is not None]
                comparisons.append(dict(repeat=i, method_a=a, method_b=b, metric=metric,
                                        questions=len(delta), b_wins=delta.count(1), a_wins=delta.count(-1),
                                        ties=delta.count(0), delta_b_minus_a=average(delta)))
    save("paired_comparison", comparisons)
