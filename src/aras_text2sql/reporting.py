"""Compare saved predictions and evaluator outputs without datasets or a router."""

import csv
from io import StringIO

from aras_text2sql.artifacts import atomic_bytes, fingerprint, new_run_id, read_json, write_json
from aras_text2sql.evaluation import prediction_counts, read_prediction_cohort
from aras_text2sql.run_state import run_lock


def _pool_costs(run, manifest):
    output = {"reused_from": manifest.get("pools_from"), "bases": {}, "variants": {}}
    pool_folder = run / "pools" if (run / "pools").is_dir() else run / "fewshot_pools"
    for path in sorted(pool_folder.glob("*.json")):
        if path.name.startswith("static_"):
            continue
        stats = read_json(path).get("stats", {})
        if path.name.endswith("_base.json"):
            output["bases"][path.stem] = stats
        else:
            output["variants"][path.stem] = {
                key: stats[key] for key in ("size", "mode", "llm_rephrased", "template_fallbacks", "rephrase_seconds")
                if key in stats
            }
    return output


def report(run):
    with run_lock(run):
        return _report(run)


def _report(run):
    manifest_path = run / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    predictions = read_prediction_cohort(run, manifest)
    metrics = {}
    for evaluator in (run / "scores").glob("*"):
        batches = sorted(path for path in evaluator.iterdir() if (path / "batch.json").is_file())
        if not batches:
            continue
        batch = batches[-1]
        for profile, rows in predictions.items():
            path = batch / profile / "summary.json"
            if path.is_file():
                summary = read_json(path)
                if summary["prediction_sha256"] == fingerprint(rows):
                    metrics.setdefault(profile, {})[evaluator.name] = summary
    comparison = []
    for profile, rows in predictions.items():
        times = [row["duration_seconds"] for row in rows if row.get("duration_seconds") is not None]
        comparison.append({
            "profile": profile, **prediction_counts(rows),
            "dataset": manifest.get("dataset"), "split": manifest.get("split"),
            "subset": manifest.get("subset"), "evidence": manifest.get("evidence"),
            "external_knowledge_used": manifest.get("external_knowledge_used"),
            "release": manifest.get("release"), "model": manifest.get("model"),
            "inference_seconds": round(sum(times), 6) if times else None,
            "seconds_per_question": round(sum(times) / len(times), 6) if times else None,
            "evaluators": metrics.get(profile, {}),
        })
    folder = run / "reports" / new_run_id()
    folder.mkdir(parents=True, exist_ok=False)
    output = {"profiles": comparison, "pool_costs": _pool_costs(run, manifest)}
    write_json(folder / "comparison.json", output)
    write_json(run / "reports" / "comparison.json", output)
    columns = [key for key in comparison[0] if key != "evaluators"]
    metric_columns = ("scored_questions", "execution_accuracy", "end_to_end_accuracy", "scoring_execution_errors")
    names = sorted({name for row in comparison for name in row["evaluators"]})
    handle = StringIO(newline="")
    writer = csv.DictWriter(handle, columns + [f"{name}_{key}" for name in names for key in metric_columns])
    writer.writeheader()
    for row in comparison:
        values = {key: row[key] for key in columns}
        for name, summary in row["evaluators"].items():
            values.update({f"{name}_{key}": summary.get(key) for key in metric_columns})
        writer.writerow(values)
    content = handle.getvalue().encode("utf-8")
    atomic_bytes(folder / "comparison.csv", content)
    atomic_bytes(run / "reports" / "comparison.csv", content)
    _paper_exports(folder, comparison, names, metric_columns)
    return folder


def _paper_exports(folder, comparison, evaluators, metric_columns):
    """Export existing metrics only. Missing scores stay missing, never zero."""
    columns = ["profile", "total_questions", "generated_sql_count", "seconds_per_question"]
    rows = []
    for row in comparison:
        values = [row.get(key) for key in columns]
        for evaluator in evaluators:
            values.append(row["evaluators"].get(evaluator, {}).get("execution_accuracy"))
        rows.append(values)
    headers = columns + [f"{name}: EX" for name in evaluators]
    def cell(value):
        return "—" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))
    md = ["# Saved experiment comparison", "", "Accuracy is a fraction (0–1); missing scores are not evaluated.", "",
          "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    md.extend("| " + " | ".join(cell(v).replace("|", "\\|") for v in row) + " |" for row in rows)
    atomic_bytes(folder / "comparison.md", ("\n".join(md) + "\n").encode("utf-8"))
    try:
        import pandas as pd
        frame = pd.DataFrame(rows, columns=headers)
        latex = frame.to_latex(index=False, escape=True, na_rep="--", float_format="%.4f")
        atomic_bytes(folder / "comparison.tex", latex.encode("utf-8"))
    except ImportError:
        pass
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    series = [("latency", "Seconds per question", [(r["profile"], r["seconds_per_question"]) for r in comparison])]
    for name in evaluators:
        series.append((name + "_ex", "Execution accuracy (%)", [(r["profile"],
            100 * r["evaluators"][name]["execution_accuracy"] if r["evaluators"].get(name, {}).get("execution_accuracy") is not None else None)
            for r in comparison]))
    for slug, label, pairs in series:
        pairs = [(name, value) for name, value in pairs if value is not None]
        if not pairs:
            continue
        fig, ax = plt.subplots(figsize=(9, max(2.5, 0.5 * len(pairs))))
        ax.barh([name for name, _ in pairs], [value for _, value in pairs])
        ax.set_xlabel(label)
        if slug.endswith("_ex"):
            ax.set_xlim(0, 100)
        ax.invert_yaxis()
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(figures / f"{slug}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)
