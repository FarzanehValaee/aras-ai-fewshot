"""Keep Final exports, using native BIRD labels on the gold axis only."""
from collections import Counter, defaultdict
from benchmark import GOLD
from common import cfg, read_json
import reports
from aras_text2sql.artifacts import write_json
from aras_text2sql.reporting import csv_file


def export(folder, records, *, methods):
    groups, evaluation_errors = defaultdict(list), []

    def stream():
        for row in records:
            if row["error"]:
                evaluation_errors.append({k: row[k] for k in ("model", "pool", "method", "question_id",
                                                               "db_id", "error", "execution_success")})
            key = row["model"], row["pool"], row["pool_kind"], row["repeat"], row["method"]
            groups[key].append({k: row[k] for k in (*reports.MEASURES, "retry_count", "actual_api_calls",
                                                     "gold_difficulty", "effective_draft_difficulty")})
            yield row

    reports.export(folder, stream(), methods=methods)

    def save(name, table):
        rows = list(table)
        write_json(folder / (name + ".json"), rows)
        csv_file(folder / (name + ".csv"), rows)

    save("bird_evaluation_errors", evaluation_errors)
    dims = ["model", "pool", "pool_kind"]
    gold, matrix = [], []
    for key, rows in groups.items():
        labels = dict(zip(dims + ["repeat"], key))
        for band in GOLD:
            subset = [r for r in rows if r["gold_difficulty"] == band]
            gold.append(dict(**labels, method=key[-1], difficulty=band, **reports.metrics(subset)))
            if key[-1] == cfg.DAR:
                counts = Counter(r["effective_draft_difficulty"] for r in subset)
                matrix.extend(dict(**labels, gold=band, effective=d, count=counts[d]) for d in cfg.ROUTES)
    save("by_gold_difficulty", gold)
    save("by_gold_difficulty_summary", reports.aggregate(gold, dims + ["method", "difficulty"]))
    save("difficulty_confusion_matrix", matrix)

    details, totals, by_gold = [], [], []
    baselines = [cfg.RANDOM, cfg.JACCARD, cfg.SKELETON, cfg.JOINT]

    def summarize(model, pool, rows):
        exits = [p for p in rows if p["effective_difficulty"] == "easy"]
        wrong = [p for p in exits if not p[cfg.ZERO + "_ex"]]
        return dict(model=model, pool=pool, questions=len(rows), early_exits=len(exits),
                    false_early_exits=len(wrong), false_per_exit=len(wrong)/len(exits) if exits else None,
                    fixable_any=sum(any(p[m + "_ex"] for m in baselines) for p in wrong),
                    **{m: sum(p[m + "_ex"] for p in wrong) for m in baselines})

    paired = read_json(folder / "paired_questions.json")
    for model in sorted({p["model"] for p in paired}):
        rows = [p for p in paired if p["model"] == model]
        exits = [p for p in rows if p["effective_difficulty"] == "easy"]
        for p in exits:
            false_exit = not p[cfg.ZERO + "_ex"]
            details.append(dict(model=model, pool=p["pool"], question_id=p["question_id"],
                                gold_difficulty=p["gold_difficulty"], false_early_exit=false_exit,
                                **{m: bool(false_exit and p[m + "_ex"]) for m in baselines}))
        pool = rows[0]["pool"]
        totals.append(summarize(model, pool, rows))
        for band in GOLD:
            subset = [p for p in rows if p["gold_difficulty"] == band]
            by_gold.append(dict(gold_difficulty=band, **summarize(model, pool, subset)))
    save("false_early_exit_by_gold", by_gold)
    save("false_early_exit_summary", totals)
    save("early_exit_details", details)
