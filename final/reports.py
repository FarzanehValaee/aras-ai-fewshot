"""Stream large prediction records and keep only compact fields for paired analysis."""
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean, stdev

from config import DAR, METHODS, ROUTES, ZERO
from aras_text2sql.artifacts import write_json
from aras_text2sql.reporting import csv_file

TOKENS = ("draft_input_tokens", "draft_output_tokens", "final_input_tokens", "final_output_tokens",
          "logical_tokens", "actual_tokens", "logical_input_tokens", "logical_output_tokens",
          "actual_input_tokens", "actual_output_tokens")
TIMES = ("retrieval_seconds", "inference_seconds", "draft_generation_seconds", "final_generation_seconds",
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


def export(folder, records, *, methods=METHODS):
    groups, pairs = defaultdict(list), defaultdict(lambda: defaultdict(dict))
    dims = ["model", "pool", "pool_kind"]
    errors, routes, confusion = [], Counter(), Counter()
    keys = (*MEASURES, "gold_difficulty", "effective_draft_difficulty", "actual_api_calls", "retry_count",
            "draft_parse_ok", "heuristic_fallback", "selected_method")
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
            key = tuple(row[k] for k in dims) + (rep,)
            groups[key, method].append(compact)
            pairs[key][qid][method] = compact
            if method == DAR:
                routes[key, row["selected_method"]] += 1
            if method == DAR or (DAR not in methods and method == ZERO):
                confusion[key, row["gold_difficulty"], row["effective_draft_difficulty"]] += 1
            if not row["execution_success"] or row["retry_count"]:
                errors.append({k: row[k] for k in ("model", "pool", "repeat", "question_id", "db_id", "method", "status",
                                                    "error", "retry_count", "api_errors", "predicted_sql")})

    def save(name, table):
        rows = list(table)
        write_json(folder / (name + ".json"), rows)
        if rows:
            csv_file(folder / (name + ".csv"), rows)
        else:
            (folder / (name + ".csv")).write_text(
                "model,pool,repeat,question_id,db_id,method,status,error,retry_count,api_errors,predicted_sql\n",
                encoding="utf-8-sig")

    def labels(key):
        return dict(zip([*dims, "repeat"], key))

    runs = [dict(**labels(key), method=m, label=METHODS[m], **metrics(rows))
            for (key, m), rows in groups.items()]
    save("summary_runs", runs)
    fields = [*dims, "method", "label"]
    summary = list(aggregate(runs, fields))
    save("summary", summary)
    for name, measures in [("token_summary", TOKENS + ("logical_llm_calls", "actual_api_calls", "retry_count")),
                           ("latency_summary", TIMES)]:
        save(name, ({k: v for k, v in row.items() if k in fields or k == "repeats"
                     or k.removesuffix("_mean").removesuffix("_sd") in measures} for row in summary))

    # Average configurations within each repeat first, keeping the repeat as the unit of variation.
    for name, axes in (("overall", []), ("per_model", ["model"]), ("per_pool", ["pool_kind"])):
        buckets = defaultdict(list)
        columns = axes + ["method", "label"]
        for r in runs:
            buckets[tuple(r[k] for k in columns + ["repeat"])].append(r)
        table = []
        for key, items in buckets.items():
            entry = dict(zip(columns + ["repeat"], key))
            entry.update({k: average(r[k] for r in items) for k in MEASURES})
            entry["actual_api_calls"] = sum(r["actual_api_calls"] for r in items)
            table.append(entry)
        save(name + "_comparison", aggregate(table, columns))

    for name, field in (("by_gold_difficulty", "gold_difficulty"),
                        ("by_effective_difficulty", "effective_draft_difficulty")):
        table = []
        for (key, m), rows in groups.items():
            for band in ROUTES:
                subset = [r for r in rows if r[field] == band]
                table.append(dict(**labels(key), method=m, difficulty=band, **metrics(subset)))
        save(name, table)
        save(name + "_summary", aggregate(table, [*dims, "method", "difficulty"]))
    disagreements, parsing, exits = [], [], []
    for (key, method), rows in groups.items():
        valid = [r for r in rows if r["tsa"] is not None]
        diff = sum(r["ex"] != r["tsa"] for r in valid)
        disagreements.append(dict(**labels(key), method=method, compared=len(valid), disagreements=diff,
                                  rate=diff / len(valid) if valid else None))
        if method == ZERO:
            parsing.append(dict(**labels(key), questions=len(rows), success_rate=mean(r["draft_parse_ok"] for r in rows),
                                fallback_rate=mean(r["heuristic_fallback"] for r in rows)))
        if method == DAR:
            exits.append(dict(**labels(key), questions=len(rows), early_exits=routes[key, ZERO],
                              rate=routes[key, ZERO] / len(rows)))
    save("ex_vs_ts_disagreement", disagreements)
    save("parser_rates", parsing)
    keys = [key for key in pairs if key[1] != "none"]
    if DAR in methods:
        save("early_exit_rate", exits)
        save("routing_distribution", (dict(**labels(key), difficulty=b, selected_method=m,
                                           count=routes[key, m], fraction=routes[key, m] / len(groups[key, DAR]))
                                      for key in keys for b, m in ROUTES.items()))
    confusion_keys = keys if DAR in methods else [key for key in pairs if key[1] == "none"]
    save("difficulty_confusion_matrix", (dict(**labels(key), gold=g, effective=d, count=confusion[key, g, d])
                                         for key in confusion_keys for g in ROUTES for d in ROUTES))
    save("execution_errors", errors)
    comparisons, paired = [], []
    for key in keys:
        model, pool, kind, rep = key
        zeros = pairs[model, "none", "none", rep]
        if zeros.keys() != pairs[key].keys():
            raise ValueError("Mismatched paired question IDs")
        for qid, batch in pairs[key].items():
            batch[ZERO] = zeros[qid][ZERO]
            if set(batch) != set(methods):
                raise ValueError("Incomplete paired predictions")
            paired.append(dict(**labels(key), question_id=qid, gold_difficulty=batch[ZERO]["gold_difficulty"],
                               effective_difficulty=batch[ZERO]["effective_draft_difficulty"],
                               **{f"{m}_{metric}": batch[m][metric] for m in methods for metric in ("ex", "tsa")}))
        for a, b in combinations(methods, 2):
            for metric in ("ex", "tsa"):
                delta = [p[b][metric] - p[a][metric] for p in pairs[key].values()
                         if p[b][metric] is not None and p[a][metric] is not None]
                comparisons.append(dict(**labels(key), method_a=a, method_b=b, metric=metric,
                                        questions=len(delta), b_wins=delta.count(1), a_wins=delta.count(-1),
                                        ties=delta.count(0), delta_b_minus_a=average(delta)))
    save("paired_questions", paired)
    save("paired_comparison", comparisons)
    def total(field):
        values = [r[field] for rows in groups.values() for r in rows]
        return None if None in values else sum(values)

    len_items = sum(map(len, groups.values()))
    successful = len_items - sum(len(rows) for (_, method), rows in groups.items() if method == DAR)
    failed = total("retry_count")
    save("cost_totals", [dict(predictions=len_items, successful_calls=successful,
                              failed_attempts=failed, actual_api_calls=successful + failed,
                              logical_calls=sum(r["logical_llm_calls"] for rows in groups.values() for r in rows),
                              **{k: total(k) for k in TOKENS})])
