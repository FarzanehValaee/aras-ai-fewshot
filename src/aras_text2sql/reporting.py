"""
Export experiment results and compute metrics; no model calls.
"""

import csv
import io
import json
import math
import statistics

from .artifacts import atomic_bytes, read_json, write_json, write_jsonl
from .run_state import read_done


def group_name(label,method,repeat):
    return f"{label}/{method}/repeat_{repeat:02d}"


def experiment_groups(settings):
    """Zero-shot once per model/repeat, then each matching retrieval/pool combination."""
    for label,model in settings["models"].items():
        pools = [name for name, spec in settings["pools"].items()
                 if not settings.get("match_pool_model") or spec["model"] == model]
        for repeat in range(1,settings["repeats"]+1):
            for method in sorted(settings["methods"]):
                names = ["none"] if method == "01_zero_shot" else pools
                for pool in names:
                    group = group_name(label,method,repeat) if pool=="none" else f"{label}/{pool}/{method}/repeat_{repeat:02d}"
                    yield label,model,method,pool,repeat,group


def csv_file(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    out=io.StringIO(newline="")
    writer=csv.DictWriter(out,fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k:json.dumps(v,ensure_ascii=False,default=str) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    atomic_bytes(path,out.getvalue().encode("utf-8-sig"))


def calls_for(state, group):
    return [{"key": key, "state": status, **payload}
            for key, status, payload in state.records("call", group) if payload is not None]


def latency_stats(values, name):
    ordered = sorted(values)
    return {
        f"mean_{name}_seconds": statistics.mean(ordered),
        f"median_{name}_seconds": statistics.median(ordered),
        f"sd_{name}_seconds": statistics.pstdev(ordered),
        f"p95_{name}_seconds": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def inference_stats(actual, logical):
    return {
        **latency_stats(actual, "inference"),
        **latency_stats(logical, "logical_inference"),
    }


def stats(rows):
    n=len(rows)
    def average(key):
        vals=[r[key] for r in rows if r.get(key) is not None]
        return statistics.mean(vals) if vals else None
    extra = {}
    if rows[0].get("method") == "07_rrf":
        extra = {"mean_" + key: average(key) for key in RRF_COST_FIELDS}
    return {**extra,"questions":n,"local_execution_accuracy":sum(r["local_correct"] for r in rows)/n,
            "executed_rate":sum(r["status"]=="executed" for r in rows)/n,
            "avg_actual_k":average("actual_k"),"mean_latency_seconds":average("logical_latency_seconds"),
            "mean_input_tokens":average("input_tokens"),"mean_output_tokens":average("output_tokens"),
            "mean_llm_calls":average("logical_llm_calls"),
            "actual_api_calls":sum(r["actual_api_calls"] for r in rows),
            "total_local_evaluation_seconds":sum(r["evaluation_seconds"] for r in rows),
            **inference_stats(
                (r["inference_seconds"] for r in rows),
                (r["logical_latency_seconds"] for r in rows),
            ),
            "underfilled_questions":sum(r["actual_k"]<r["requested_k"] for r in rows)}


def failed_calls(state, group):
    return [{"key": key, **payload} for key, _, payload in state.records("failure", group)]


def export_call_logs(state,folder,group):
    dest=folder/"runs"/group
    calls=calls_for(state,group)
    if calls: write_jsonl(dest/"api_calls.jsonl",calls)
    failures=failed_calls(state,group)
    if failures: write_jsonl(dest/"api_failures.jsonl",failures)


def export_group(state,folder,cases,group):
    rows=[r for case in cases if (r:=read_done(state,"prediction",group,case["question_id"])) is not None]
    dest=folder/"runs"/group
    if rows:
        write_jsonl(dest/"predictions.jsonl",rows)
        csv_file(dest/"predictions.csv",rows)
    export_call_logs(state,folder,group)
    return rows


def export_auxiliary_calls(state, folder):
    for group in state.groups("call"):
        if group.startswith("pool/") or "/shared_draft/" in group:
            export_call_logs(state, folder, group)


RRF_COST_FIELDS = ("retrieval_seconds", "draft_sql_generation_seconds", "final_sql_generation_seconds",
                   "draft_input_tokens", "draft_output_tokens", "final_input_tokens", "final_output_tokens")


def summaries(state,folder,s):
    runs=[]
    groups = list(experiment_groups(s))
    for label,model,method,pool,repeat,group in groups:
        m=read_done(state,"metrics",group,"all")
        if m is not None: runs.append(m)
    csv_file(folder/"summary_runs.csv",runs); write_json(folder/"summary_runs.json",runs)
    aggregates=[]
    for label,model,method,pool in dict.fromkeys(g[:4] for g in groups):
        subset=[r for r in runs if r["model_label"]==label and r["method"]==method and r["pool"]==pool]
        if not subset: continue
        a={"model_label":label,"model":model,"method":method,"pool":pool,"completed_runs":len(subset),
           "planned_runs":s["repeats"],"k":0 if method=="01_zero_shot" else s["k"]}
        pool_spec = s["pools"].get(pool, {})
        a.update(pool_kind=pool_spec.get("kind"),pool_model=pool_spec.get("model"),pool_question_mode=pool_spec.get("question_mode"))
        extra = tuple("mean_" + key for key in RRF_COST_FIELDS) if method == "07_rrf" else ()
        for key in (*extra, "local_execution_accuracy","test_suite_accuracy",
                    "test_suite_easy_accuracy","test_suite_medium_accuracy","test_suite_hard_accuracy","test_suite_extra_accuracy",
                    "executed_rate","avg_actual_k",
                    "mean_latency_seconds","mean_input_tokens","mean_output_tokens","mean_llm_calls",
                    "actual_api_calls","elapsed_seconds","active_seconds"):
            v=[r[key] for r in subset if r.get(key) is not None]
            a[key+"_mean"]=statistics.mean(v) if v else None
            a[key+"_sd"]=statistics.stdev(v) if len(v)>1 else None
            if "accuracy" in key: a[key+"_mean_pct"]=100*a[key+"_mean"] if v else None
        for band in ("easy","medium","hard","extra"):
            a[f"test_suite_{band}_questions"] = subset[0].get(f"test_suite_{band}_questions")
        actual, logical = zip(*(
            pair for run in subset
            for pair in read_done(state, "latencies", next(g[5] for g in groups if g[:5]==(label,model,method,pool,run["repeat"])), "all")
        ))
        a.update(inference_stats(actual, logical))
        aggregates.append(a)
    csv_file(folder/"summary_mean.csv",aggregates);write_json(folder/"summary_mean.json",aggregates)
    return runs


def export_combined_summaries(baseline, folder):
    for kind in ("runs", "mean"):
        filename = f"summary_{kind}.json"
        rows = [{**row, "source_run": str(source)}
                for source in (baseline, folder) for row in read_json(source/filename)]
        write_json(folder/f"combined_summary_{kind}.json", rows)
        csv_file(folder/f"combined_summary_{kind}.csv", rows)


def tokens(calls,key):
    vals=[c.get("usage",{}).get(key) for c in calls]
    return sum(vals) if all(isinstance(v,(int,float)) for v in vals) else None
