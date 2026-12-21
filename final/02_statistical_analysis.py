"""Offline paired inference for the complete Spider Dev paper run."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results_final"
SOURCE = "20261219T144030Z_dc7fdbbd"
MODELS = ["qwen36", "qwen38", "deepseek", "gemma4"]
POOLS = ["deterministic", "icrl"]
METHODS = "01_zero_shot 02_random 03_jaccard 04_skeleton 05_joint_qs 06_dar".split()
LABELS = ["Zero-Shot", "Random", "Jaccard", "Skeleton", "Joint Q+S", "DAR"]
METRICS = ["tsa", "ex"]
FILES = ["config.json", "manifest.json", "evaluation_questions.json", "paired_questions.csv",
         "paired_comparison.csv", "summary.csv", "summary_runs.csv"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(source):
    def read(name):
        return json.loads((source / name).read_text(encoding="utf-8-sig"))

    def rows(name, size):
        with (source / name).open(encoding="utf-8-sig", newline="") as f:
            seen = set()
            for row in csv.DictReader(f):
                model, pool = ids[row["model"]], row["pool_kind"]
                require(pool in POOLS + ["none"] and row["pool"] == (
                    "none" if pool == "none" else pool + "_" + model), "Pool mismatch")
                key = (model, pool, *(row.get(k) for k in ("repeat", "question_id", "method",
                                                          "method_a", "method_b", "metric")))
                require(key not in seen, f"Duplicate {name}: {key}")
                seen.add(key)
                rep = int(row.get("repeat", 1)) - 1
                require(0 <= rep < 3, "Invalid repeat")
                yield row, MODELS.index(model), POOLS.index(pool) if pool != "none" else -1, rep
            require(len(seen) == size, f"Incomplete {name}: {len(seen)} vs {size}")

    config, manifest = read("config.json"), read("manifest.json")
    require(manifest["completed"] and manifest["signature"]["settings"] == config and
            manifest["questions"] == manifest["tsa_questions"] == 1034 and
            config["dataset"] == "Spider 1.0" and config["split"] == "dev" and
            config["models"] == MODELS and config["pools"] == POOLS and
            config["repeats"] == 3 and list(config["methods"]) == METHODS, "Wrong run")
    ids = {p["model_id"]: p["model"] for p in config["plans"]}
    require(len(ids) == 4 and set(ids.values()) == set(MODELS), "Invalid model IDs")
    questions = read("evaluation_questions.json")
    index = {q["question_id"]: i for i, q in enumerate(questions)}
    db = [q["db_id"] for q in questions]
    require(len(index) == len(db) == 1034 and len(set(db)) == 20 and all(
        q["question_id"] == f"spider_1:dev:{q['db_id']}:{q['row_index']}" for q in questions),
        "Invalid question inventory")
    # Model, pool, method, repeat, question, metric
    x = np.full((4, 2, 6, 3, 1034, 2), -1, dtype=np.int16)
    for row, m, p, r in rows("paired_questions.csv", 24816):
        require(p >= 0, "Missing pool")
        values = [[float(row[f"{a}_{b}"]) for b in METRICS] for a in METHODS]
        require(all(v in (0, 1) for pair in values for v in pair), "Invalid correctness")
        x[m, p, :, r, index[row["question_id"]], :] = values
    require(x.min() >= 0 and np.array_equal(x[:, 0, 0], x[:, 1, 0]), "Missing or inconsistent drafts")
    for name, count in (("summary.csv", 44), ("summary_runs.csv", 132)):
        for row, m, p, r in rows(name, count):
            a = METHODS.index(row["method"])
            require((p == -1) == (a == 0), "Unshared zero-shot")
            for j, metric in enumerate(METRICS):
                acc = x[m, p, a, :, :, j].mean(axis=1)
                checks = {metric: acc[r], "questions": 1034, "tsa_questions": 1034} if count == 132 else {
                    metric + "_mean": acc.mean(), metric + "_sd": acc.std(ddof=1), "repeats": 3}
                for k, v in checks.items():
                    require(abs(float(row[k]) - v) < 1e-10, f"{name} mismatch: {m,p,a,r,k}")
    for row, m, p, r in rows("paired_comparison.csv", 720):
        a, b = [METHODS.index(row["method_" + side]) for side in "ab"]
        require(p >= 0 and a < b, "Invalid pair")
        data = x[m, p, :, r, :, METRICS.index(row["metric"])]
        diff = data[b] - data[a]
        require(all(int(row[k]) == int((diff == v).sum()) for k, v in
                    (("a_wins", -1), ("b_wins", 1), ("ties", 0))) and
                abs(float(row["delta_b_minus_a"]) - diff.mean()) < 1e-10, "Pairing mismatch")
    return x, np.unique(db, return_inverse=True)[1], config


def mcnemar(a, b):
    n00, n01, n10, n11 = map(int, np.bincount(2*a.astype(int) + b.astype(int), minlength=4))
    n = n10 + n01
    tail = sum(comb(n, k) for k in range(min(n10, n01) + 1))
    return dict(n00=n00, n01=n01, n10=n10, n11=n11, discordant=n,
                accuracy_a_pct=100*a.mean(), accuracy_b_pct=100*b.mean(),
                delta_pp=100*(a.mean()-b.mean()), p_raw=min(1., (2*tail)/(1 << n)))


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        np.asarray(values)[order] * np.arange(len(values), 0, -1)))
    return adjusted


def correct(rows, test):
    families = defaultdict(list)
    for row in rows:
        key = (test, row["metric"], row["model"], row["group"], str(row.get("repeat", "all")))
        families[key].append(row)
    for key, family in families.items():
        for row, adj in zip(family, holm([r["p_raw"] for r in family])):
            row.update(family="/".join(key), family_size=len(family), p_holm=adj,
                       raw_significant=bool(row["p_raw"] <= .05), significant=bool(adj <= .05))
    return rows


def bootstrap(delta, units, iterations, seed, confidence):
    """Rows are questions, columns are contrasts in pp. Use one draw for all columns."""
    rng = np.random.default_rng(seed)
    sizes = np.bincount(units)
    n = len(sizes)
    totals = np.zeros((n, delta.shape[1]))
    np.add.at(totals, units, delta)
    observed = delta.mean(axis=0)
    samples = np.empty((iterations, len(observed)))
    for start in range(0, iterations, 512):
        block = samples[start:start+512]
        weights = rng.multinomial(n, np.full(n, 1/n), size=len(block)).astype(float)
        block[:] = (weights @ totals) / (weights @ sizes)[:, None]
    alpha = (1-confidence)/2
    low, high = np.quantile(samples, [alpha, 1-alpha], axis=0, method="linear")
    extreme = np.abs(samples-observed) >= np.abs(observed)-1e-10
    return low, high, (1+extreme.sum(axis=0))/(iterations+1)


def contrasts():
    for p, pool in enumerate(POOLS):
        for b, a in combinations(range(6), 2):
            yield "dar" if a == 5 else "supplement", pool, (p, a), (p, b)
    for a in range(1, 6):
        yield "pool", "D vs I", (0, a), (1, a)


def analyze(x, db, args):
    desc, vote, repeats, deltas = [], [], [], []
    for j, metric in enumerate(("TS", "EX")):
        for i, model in enumerate(MODELS + ["aggregate"]):
            # Sum integers before comparing to avoid false wins on tied fractional scores.
            scores = x[i, ..., j] if i < 4 else x[..., j].sum(axis=0)
            scale = 100 / (1 if i < 4 else 4)
            for group, pool, a, b in contrasts():
                left, right = scores[a], scores[b]
                info = dict(model=model, metric=metric, group=group, pool=pool,
                            method_a=LABELS[a[1]], method_b=LABELS[b[1]], questions=len(db))
                acc_a, acc_b = [v.mean(axis=1)*scale for v in (left, right)]
                d = (left-right).sum(axis=0)
                deltas.append(d * (scale/3))
                obs = dict(**info, accuracy_a_pct=acc_a.mean(), accuracy_b_pct=acc_b.mean(),
                           sd_a_pp=acc_a.std(ddof=1), sd_b_pp=acc_b.std(ddof=1),
                           delta_pp=deltas[-1].mean(), abs_delta_pp=abs(deltas[-1].mean()),
                           wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                           ties=int((d == 0).sum()), discordant=int((d != 0).sum()))
                desc.append(obs)
                if i < 4:
                    vote.append(dict(**info, mean_a_pct=acc_a.mean(), mean_b_pct=acc_b.mean(),
                                     **mcnemar(left.sum(axis=0)>=2, right.sum(axis=0)>=2)))
                    for r in range(3):
                        repeats.append(dict(**info, repeat=r+1, **mcnemar(left[r], right[r])))
    tables = dict(descriptive_statistics=desc, mcnemar_per_model=correct(vote, "majority"),
                  mcnemar_per_repeat=correct(repeats, "repeat"))
    for name, units in (("paired_bootstrap", np.arange(len(db))), ("cluster_bootstrap", db)):
        lo, hi, p = bootstrap(np.column_stack(deltas), units, args.iterations, args.seed, args.confidence)
        tables[name] = correct([dict(**r, ci_low_pp=lo[k], ci_high_pp=hi[k], p_raw=p[k])
                                for k, r in enumerate(desc)], name)
    main = tables["cluster_bootstrap"]
    tables["dar_vs_baselines"] = [r for r in main if r["group"] == "dar"]
    tables["pool_comparison"] = [r for r in main if r["group"] == "pool"]
    tables["all_pairwise_comparisons"] = [r for r in main if r["group"] != "pool"]
    tables["significance_summary"] = [dict(test=t, **r) for t in
        ("cluster_bootstrap", "paired_bootstrap", "mcnemar_per_model", "mcnemar_per_repeat")
        for r in tables[t]]
    return tables


def self_test():
    from scipy.stats import binomtest
    for wins, losses in [(0, 0), (0, 8), (2, 8), (13, 13), (484, 550)]:
        a = np.repeat([1, 0], [wins, losses])
        expected = binomtest(wins, len(a)).pvalue if len(a) else 1
        require(abs(mcnemar(np.append(a, 1), np.append(1-a, 1))["p_raw"] - expected) < 1e-12, "Exact test")
    require(np.allclose(holm([.03, .04, .01, .003]), [.06, .06, .03, .012]), "Holm")
    d = np.array([0., 0., 0., 100.])
    data = np.column_stack((d, -d, d*0, d*0+25))
    for units in (np.arange(4), np.array([0, 0, 0, 1])):
        result = bootstrap(data, units, 1000, 42, .95)
        lo, hi, p = result
        require(lo[0] == -hi[1] and hi[0] == -lo[1] and p[0] == p[1], "Symmetry")
        require(lo[2] == hi[2] == 0 and p[2] == 1 and lo[3] == hi[3] == 25 and
                p[3] == 1/1001, "Known and null effects")
        require(np.array_equal(result, bootstrap(data, units, 1000, 42, .95)), "Seed")
    # Two equal-probability cluster draws give 0, 25, 100 with probabilities .25, .5, .25.
    require(abs(p[0] - .5) < .06, "Cluster multiplicity and denominator")


def latex(path, title, rows, confidence):
    lines = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\caption{" + title +
             r". Accuracies are percentages. Differences are A minus B in percentage points. "
             r"D and I denote Deterministic and ICRL. Significance uses Holm at 0.05.}",
             r"\label{tab:" + path.stem + "}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lllrrrrrrc}", r"\toprule",
             r"Comparison & Pool & Metric & Acc. A & Acc. B & $\Delta$ & " +
             f"{100*confidence:g}" + r"\% CI & Raw $p$ & Holm $p$ & Sig. \\", r"\midrule"]
    for r in rows:
        a, b = r["method_a"], r["method_b"]
        label = f"{a} vs {b}" if a != b else a
        pool = {"deterministic": "D", "icrl": "I", "D vs I": "D vs I"}[r["pool"]]
        lines.append(f"{label} & {pool} & {r['metric']} & {r['accuracy_a_pct']:.2f} & "
                     f"{r['accuracy_b_pct']:.2f} & {r['delta_pp']:+.2f} & "
                     f"[{r['ci_low_pp']:.2f}, {r['ci_high_pp']:.2f}] & "
                     f"{r['p_raw']:.5f} & {r['p_holm']:.5f} & " +
                     ("Yes" if r["significant"] else "No") + r" \\")
    path.write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default=SOURCE)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    require(args.iterations > 0 and args.seed >= 0 and 0 < args.confidence < 1, "Invalid parameters")
    source = Path(args.source_run).expanduser()
    if not source.is_dir():
        source = ROOT / "01_full_run" / source
    x, db, config = load(source)
    self_test()
    print("Validated 1034 questions, 20 DBs, 24816 paired rows, 132 runs, 44 summaries, 720 pairs and statistical tests.")
    if args.check:
        return
    tables = analyze(x, db, args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "02_statistical_analysis" / (stamp + "_" + uuid4().hex[:8])
    folder.mkdir(parents=True)
    tables["metadata"] = [dict(source=source.name, utc=stamp, iterations=args.iterations, seed=args.seed,
        confidence=args.confidence, questions=len(db), clusters=len(set(db)), models=MODELS,
        repeat_seeds=config["seeds"], python=sys.version.split()[0], numpy=np.__version__,
        scipy=sys.modules["scipy"].__version__, script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs={name: sha256((source/name).read_bytes()).hexdigest() for name in FILES},
        primary="TS aggregate, question-weighted DB bootstrap, only 20 clusters",
        direction="A minus B in pp; pool contrasts Deterministic minus ICRL",
        inference="Linear percentile CI; (1 + count(abs(delta* - delta) >= abs(delta))) / (B + 1)",
        families="Holm 0.05 by test, metric, model scope, repeat and group: DAR 10, pool 5, supplement 20")]
    for name, rows in tables.items():
        (folder / (name+".json")).write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf8")
        with (folder / (name+".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k,v in row.items()})
    aggregate = [r for r in tables["cluster_bootstrap"] if r["model"] == "aggregate"]
    for name, title, subset in [
        ("dar_vs_baselines", "DAR versus baselines", [r for r in aggregate if r["group"] == "dar"]),
        ("pool_comparison", "Pool comparison", [r for r in aggregate if r["group"] == "pool"]),
        ("statistical_significance", "Primary TS comparisons", [r for r in aggregate
            if r["metric"] == "TS" and r["group"] != "supplement"])]:
        latex(folder / ("table_"+name+".tex"), title+" across four models with database bootstrap",
              subset, args.confidence)
    print(folder)


if __name__ == "__main__":
    main()
