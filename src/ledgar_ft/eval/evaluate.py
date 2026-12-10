"""Score prediction runs and compare them.

    python -m ledgar_ft.eval.evaluate                    # every run in reports/runs/
    python -m ledgar_ft.eval.evaluate --set val          # only runs on val
    python -m ledgar_ft.eval.evaluate reports/runs/X     # given runs

Gold labels are re-read from the set file, not trusted from the prediction file, so a
label fixed in the review re-scores old runs and a dropped clause leaves the score. A run
that hasn't covered the whole set is marked partial.

Writes into each run folder:
  metrics.json     everything below, with per-label counts and the bootstrap intervals
  per_class.csv    label, support, tp, fp, fn, precision, recall, F1 (labels.json order)
  confusion.csv    gold label (rows) x predicted label (columns, then "(invalid)")
and the comparison tables to reports/results.md.

Columns: macro-F1, micro-F1 and accuracy, each with a bootstrap 95% interval (the set
resampled `bootstrap.resamples` times, configs/eval.yaml; constrained predictions where
the run used a constraint), invalid answers without the constraint, latency p50/p95 per
request, mean input/output tokens per request, and for API runs the cost per 1,000
requests from the prices in configs/eval.yaml. Below each table, the most confused
label pairs of every run.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from ledgar_ft.config import load_config, resolve
from ledgar_ft.eval.metrics import (INVALID, bootstrap_ci, confusion, percentile, scores,
                                    top_confusions)
from ledgar_ft.io import read_jsonl
from ledgar_ft.labels import load_labels


def cost_per_1k(rows: list[dict], prices: dict) -> float | None:
    if any(r.get("input_tokens") is None for r in rows) or not rows:
        return None
    total = 0.0
    for r in rows:
        cached = r.get("cached_input_tokens") or 0
        total += ((r["input_tokens"] - cached) * prices["input"] + cached * prices["cached_input"]
                  + (r.get("output_tokens") or 0) * prices["output"]) / 1e6
    return total / len(rows) * 1000


def score_run(run_dir: Path, cfg: dict) -> dict | None:
    meta_path, pred_path = run_dir / "run.json", run_dir / "predictions.jsonl"
    if not meta_path.exists() or not pred_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    set_path = resolve(cfg["sets"][meta["set"]])
    gold = {r["id"]: r["label"] for r in read_jsonl(set_path)}
    rows = [r for r in read_jsonl(pred_path) if r["id"] in gold]
    if not rows:
        return None
    g, p = [gold[r["id"]] for r in rows], [r["predicted"] for r in rows]
    s = scores(g, p)
    bcfg = cfg["bootstrap"]
    ci = bootstrap_ci(g, p, bcfg["resamples"], bcfg["level"], bcfg["seed"])
    labels = load_labels(set_path.parent / "labels.json")
    write_tables(run_dir, s["per_label"], confusion(g, p, labels), labels)
    free = [r for r in rows if r.get("unconstrained_valid") is not None]
    latency = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    mean = lambda key: (statistics.fmean(v) if (v := [r[key] for r in rows
                                                      if r.get(key) is not None]) else None)
    prices = cfg.get(meta.get("backend"), {}).get("price_per_million")
    return {
        "run": run_dir.name, "backend": meta.get("backend"), "model": meta.get("model"),
        "set": meta["set"], "mode": meta.get("mode"), "set_size": len(gold),
        "coverage": len(rows) / len(gold),
        **{k: v for k, v in s.items() if k != "per_label"},
        "ci": ci, "ci_level": bcfg["level"], "ci_resamples": bcfg["resamples"],
        "top_confusions": top_confusions(g, p, cfg["top_confusions"]),
        "invalid_without_constraint": sum(not r["unconstrained_valid"] for r in free),
        "run_free": len(free),
        "constraint_used": sum(bool(r.get("constrained")) for r in rows),
        "latency_p50_s": percentile(latency, 50), "latency_p95_s": percentile(latency, 95),
        "mean_input_tokens": mean("input_tokens"), "mean_output_tokens": mean("output_tokens"),
        "cost_per_1k_usd": cost_per_1k(rows, prices) if prices else None,
        "throughput_per_s": meta.get("throughput_per_s"),
        "hardware": meta.get("hardware"),
        "per_label": s["per_label"],
    }


def write_tables(run_dir: Path, per_label: dict, matrix: list[list[int]],
                 labels: list[str]) -> None:
    with open(run_dir / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "support", "tp", "fp", "fn", "precision", "recall", "f1"])
        for label in labels:
            if label not in per_label:
                continue                      # neither in gold nor predicted on this set
            c = per_label[label]
            precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
            recall = c["tp"] / c["support"] if c["support"] else 0.0
            w.writerow([label, c["support"], c["tp"], c["fp"], c["fn"],
                        f"{precision:.4f}", f"{recall:.4f}", f"{c['f1']:.4f}"])
    with open(run_dir / "confusion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gold \\ predicted", *labels, INVALID])
        for label, row in zip(labels, matrix):
            w.writerow([label, *row])


def with_ci(r: dict, metric: str) -> str:
    low, high = r["ci"][metric]
    return f"{r[metric]:.3f} [{low:.3f}–{high:.3f}]"


def confusions_md(results: list[dict]) -> str:
    out = []
    for r in sorted(results, key=lambda r: -r["macro_f1"]):
        pairs = "; ".join(f"{c['gold']} → {c['predicted']} ({c['count']})"
                          for c in r["top_confusions"]) or "none"
        out.append(f"- **{r['run']}**: {pairs}")
    return "\n".join(out) + "\n"


def fmt(v, spec: str = ".3f", none: str = "–") -> str:
    return none if v is None else format(v, spec)


def table(results: list[dict]) -> str:
    head = ("| run | model | n | macro-F1 [95% CI] | micro-F1 [95% CI] | accuracy | "
            "invalid w/o constraint | latency p50 / p95 (s) | tokens in / out | $ per 1k |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    lines = []
    for r in sorted(results, key=lambda r: -r["macro_f1"]):
        n = f"{r['n']}" + ("" if r["coverage"] == 1 else f" of {r['set_size']} (partial)")
        invalid = (f"{r['invalid_without_constraint']} ({r['invalid_without_constraint'] / r['run_free']:.1%})"
                   if r["run_free"] else "–")
        lines.append(
            f"| {r['run']} | {r['model']} | {n} | {with_ci(r, 'macro_f1')} | "
            f"{with_ci(r, 'micro_f1')} | {r['accuracy']:.3f} | "
            f"{invalid} | {fmt(r['latency_p50_s'], '.2f')} / {fmt(r['latency_p95_s'], '.2f')} | "
            f"{fmt(r['mean_input_tokens'], '.0f')} / {fmt(r['mean_output_tokens'], '.1f')} | "
            f"{fmt(r['cost_per_1k_usd'], '.2f')} |")
    return head + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--set", help="only runs on this set")
    args = ap.parse_args(argv)
    cfg = load_config("eval")
    runs_dir = resolve(cfg["runs_dir"])
    dirs = args.runs or sorted(p for p in runs_dir.iterdir() if p.is_dir())
    results = []
    for d in dirs:
        r = score_run(d, cfg)
        if r is None or (args.set and r["set"] != args.set):
            continue
        (d / "metrics.json").write_text(json.dumps(r, indent=2) + "\n")
        results.append(r)
    if not results:
        print("no runs to score")
        return 1
    b = cfg["bootstrap"]
    out = ["# Results\n", "Generated by `python -m ledgar_ft.eval.evaluate`; gold labels from "
           "the current set files. Intervals: bootstrap, the set resampled "
           f"{b['resamples']:,} times (seed {b['seed']}), {b['level']:.0%} percentile. "
           "Latency is per request on the hardware in each run's run.json. Per-class F1 and "
           "the confusion matrix of each run: reports/runs/<run>/{per_class,confusion}.csv.\n"]
    for name in dict.fromkeys(r["set"] for r in results):
        in_set = [r for r in results if r["set"] == name]
        section = (table(in_set) + f"\nMost confused pairs (gold → predicted, count):\n\n"
                   + confusions_md(in_set))
        out.append(f"\n## {name}\n\n{section}")
        print(f"\n## {name}\n\n{section}")
    if not args.runs and not args.set:
        (resolve("reports") / "results.md").write_text("".join(out))
        print("wrote reports/results.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
