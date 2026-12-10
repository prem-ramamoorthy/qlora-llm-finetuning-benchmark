"""Score prediction runs and compare them.

    python -m ledgar_ft.eval.evaluate                    # every run in reports/runs/
    python -m ledgar_ft.eval.evaluate --set val          # only runs on val
    python -m ledgar_ft.eval.evaluate reports/runs/X     # given runs

Gold labels are re-read from the set file, not trusted from the prediction file, so a
label fixed in the review re-scores old runs and a dropped clause leaves the score. A run
that hasn't covered the whole set is marked partial. Writes metrics.json into each run
folder and the comparison tables to reports/results.md.

Columns: macro-F1 and accuracy (constrained predictions where the run used a
constraint), invalid answers without the constraint, latency p50/p95 per request, mean
input/output tokens per request, and for API runs the cost per 1,000 requests from
the prices in configs/eval.yaml.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from ledgar_ft.config import load_config, resolve
from ledgar_ft.eval.metrics import percentile, scores
from ledgar_ft.io import read_jsonl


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
    gold = {r["id"]: r["label"] for r in read_jsonl(resolve(cfg["sets"][meta["set"]]))}
    rows = [r for r in read_jsonl(pred_path) if r["id"] in gold]
    s = scores([gold[r["id"]] for r in rows], [r["predicted"] for r in rows])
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


def fmt(v, spec: str = ".3f", none: str = "–") -> str:
    return none if v is None else format(v, spec)


def table(results: list[dict]) -> str:
    head = ("| run | model | n | macro-F1 | accuracy | invalid w/o constraint | "
            "latency p50 / p95 (s) | tokens in / out | $ per 1k |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
    lines = []
    for r in sorted(results, key=lambda r: -r["macro_f1"]):
        n = f"{r['n']}" + ("" if r["coverage"] == 1 else f" of {r['set_size']} (partial)")
        invalid = (f"{r['invalid_without_constraint']} ({r['invalid_without_constraint'] / r['run_free']:.1%})"
                   if r["run_free"] else "–")
        lines.append(
            f"| {r['run']} | {r['model']} | {n} | {r['macro_f1']:.3f} | {r['accuracy']:.3f} | "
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
    out = ["# Results\n", "Generated by `python -m ledgar_ft.eval.evaluate`; gold labels from "
           "the current set files. Latency is per request on the hardware in each run's run.json.\n"]
    for name in dict.fromkeys(r["set"] for r in results):
        section = table([r for r in results if r["set"] == name])
        out.append(f"\n## {name}\n\n{section}")
        print(f"\n## {name}\n\n{section}")
    if not args.runs and not args.set:
        (resolve("reports") / "results.md").write_text("".join(out))
        print("wrote reports/results.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
