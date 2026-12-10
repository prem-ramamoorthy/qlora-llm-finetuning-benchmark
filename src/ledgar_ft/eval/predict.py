"""Run a model over a set and save predictions in the shared format.

    python -m ledgar_ft.eval.predict --backend ollama --set val [--limit 50]
    python -m ledgar_ft.eval.predict --backend openai --set val

Every prediction file (this script, vllm_predict, hf_predict, the encoder baseline)
writes one JSON line per clause to reports/runs/<run>/predictions.jsonl:

    id, gold, predicted, confidence          the shared format
    unconstrained_valid   did the free answer parse to a label (None: not run free)
    constrained           was the prediction made under the label constraint
    raw                   the model's free answer (or the constrained one if not run free)
    latency_s, input_tokens, output_tokens, cached_input_tokens   per request

predicted is None only when the answer is not a label and no constraint was applied.
confidence is the model's own probability of the predicted label's tokens (product of
their token probabilities, from logprobs), or None when the backend gives none.

Modes (how the output is restricted to the 100 labels):
  free         prompt only; invalid answers stay invalid (predicted None)
  constrained  every request decoded under the label constraint
  fallback     free first; only an invalid answer is asked again under the constraint.
               With greedy decoding a valid free answer is exactly what constrained
               decoding would return, so this gives the constrained predictions and the
               invalid-without-constraint count in about one pass.
Constraint per backend: Ollama `format` = JSON schema {"type": "string", "enum": labels}
(a bare JSON string: an object wrapper pushes the model off its natural answer);
OpenAI structured outputs (strict JSON schema, object with a `label` enum); vLLM guided
choice; transformers a prefix trie over the label tokens.

A run resumes: ids already in predictions.jsonl are skipped. run.json is rewritten at
the end with counts, timing and the hardware it ran on.
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ledgar_ft.config import load_config, resolve
from ledgar_ft.io import read_jsonl
from ledgar_ft.labels import load_labels
from ledgar_ft.prompts import parse_label

MODES = ("free", "constrained", "fallback")


@dataclass
class Completion:
    text: str
    tokens: list[tuple[str, float]] | None = None   # (token text, logprob) as generated
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    latency_s: float | None = None
    extra: dict = field(default_factory=dict)


def extract_label(text: str, labels: list[str]) -> str | None:
    """A label from a free answer, a JSON string ("Notices") or a JSON object
    ({"label": "Notices"}); None if it is not one of the labels."""
    t = text.strip()
    if t[:1] in ('{', '"'):
        try:
            value = json.loads(t)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            value = value.get("label")
        if isinstance(value, str):
            t = value
    return parse_label(t, labels)


def label_confidence(tokens: list[tuple[str, float]] | None, label: str | None) -> float | None:
    """exp(sum of the logprobs of the tokens that overlap the label in the output).
    JSON quotes or braces around the label are left out, except where one shares a
    token with the label's first characters."""
    if not tokens or label is None:
        return None
    joined = "".join(piece for piece, _ in tokens)
    start = joined.lower().find(label.lower())
    if start < 0:
        return None
    end, pos, total = start + len(label), 0, 0.0
    for piece, logprob in tokens:
        a, b = pos, pos + len(piece)
        pos = b
        if a < end and b > start and logprob is not None:
            total += logprob
    return math.exp(total)


def prediction(rec: dict, labels: list[str], free: Completion | None,
               constrained: Completion | None) -> dict:
    """One shared-format row from the free and/or constrained completion of a clause."""
    free_label = extract_label(free.text, labels) if free else None
    used = free if free_label is not None or constrained is None else constrained
    label = free_label if used is free else extract_label(constrained.text, labels)
    calls = [c for c in (free, constrained) if c is not None]
    total = lambda attr: (None if all(getattr(c, attr) is None for c in calls)
                          else sum(getattr(c, attr) or 0 for c in calls))
    return {
        "id": rec["id"], "gold": rec["label"], "predicted": label,
        "confidence": label_confidence(used.tokens, label),
        "unconstrained_valid": None if free is None else free_label is not None,
        "constrained": used is constrained,
        "raw": (free or constrained).text,
        **({"raw_constrained": constrained.text} if free and constrained else {}),
        "latency_s": total("latency_s"), "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"), "cached_input_tokens": total("cached_input_tokens"),
        **({"model_version": used.extra["model_version"]} if used.extra.get("model_version") else {}),
    }


def predict_one(client, rec: dict, labels: list[str], mode: str) -> dict:
    messages = rec["messages"][:2]           # system + user: the training prompt
    free = client.complete(messages, labels, constrained=False) if mode != "constrained" else None
    need = mode == "constrained" or (mode == "fallback" and extract_label(free.text, labels) is None)
    constrained = client.complete(messages, labels, constrained=True) if need else None
    return prediction(rec, labels, free, constrained)


# ---------------------------------------------------------------- run folders

def hardware() -> dict:
    info = {"platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "cpus": os.cpu_count()}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return info


class Run:
    """reports/runs/<name>/: predictions.jsonl (appended, resumable) and run.json."""

    def __init__(self, name: str, meta: dict):
        self.dir = resolve(load_config("eval")["runs_dir"]) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "predictions.jsonl"
        self.meta = {**meta, "run": name}
        self.done = {r["id"] for r in read_jsonl(self.path)} if self.path.exists() else set()
        self.started = time.time()

    def todo(self, records: list[dict]) -> list[dict]:
        return [r for r in records if r["id"] not in self.done]

    def write(self, rows: list[dict]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.done.update(r["id"] for r in rows)

    def finish(self, extra: dict | None = None) -> dict:
        rows = read_jsonl(self.path)
        meta_path = self.dir / "run.json"
        old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        summary = {
            **old, **self.meta, **(extra or {}),
            "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hardware(), "n": len(rows),
            "correct": sum(r["predicted"] == r["gold"] for r in rows),
            "invalid_without_constraint": sum(r["unconstrained_valid"] is False for r in rows),
            "run_free": sum(r["unconstrained_valid"] is not None for r in rows),
            "constraint_used": sum(bool(r["constrained"]) for r in rows),
            "invalid_final": sum(r["predicted"] is None for r in rows),
        }
        summary["wall_s_this_session"] = round(time.time() - self.started, 1)
        meta_path.write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def print_summary(s: dict) -> None:
    print(f"\n{s['run']}: {s['n']} clauses, accuracy {s['correct'] / max(s['n'], 1):.1%}")
    if s["run_free"]:
        print(f"  invalid without the constraint: {s['invalid_without_constraint']} of "
              f"{s['run_free']} ({s['invalid_without_constraint'] / s['run_free']:.1%})")
    print(f"  predictions made under the constraint: {s['constraint_used']}; "
          f"still invalid: {s['invalid_final']}")
    print(f"  files: {resolve(load_config('eval')['runs_dir']) / s['run']}/"
          "{predictions.jsonl,run.json}  (score: python -m ledgar_ft.eval.evaluate)")


def load_set(name: str, limit: int | None) -> tuple[list[dict], list[str]]:
    cfg = load_config("eval")
    path = resolve(cfg["sets"][name])
    records = read_jsonl(path)
    return (records[:limit] if limit else records), load_labels(path.parent / "labels.json")


def slug(model: str) -> str:
    return model.split("/")[-1].replace(":", "-").replace(".", "_").lower()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=["ollama", "openai"], required=True)
    ap.add_argument("--set", default="val", choices=list(load_config("eval")["sets"]))
    ap.add_argument("--model", help="default: from configs/eval.yaml")
    ap.add_argument("--mode", choices=MODES,
                    help="default: fallback for ollama, constrained for openai")
    ap.add_argument("--limit", type=int, help="first N clauses only (a quick check)")
    ap.add_argument("--name", help="run folder name (default: backend-model-set)")
    args = ap.parse_args(argv)
    cfg = load_config("eval")
    bcfg = cfg[args.backend]
    model = args.model or bcfg["model"]
    mode = args.mode or ("fallback" if args.backend == "ollama" else "constrained")

    if args.backend == "ollama":
        from ledgar_ft.eval.ollama_client import OllamaClient
        client = OllamaClient(bcfg["host"], model, bcfg["num_ctx"], cfg["max_new_tokens"],
                              bcfg["timeout_s"])
    else:
        from ledgar_ft.eval.openai_client import OpenAIClient
        client = OpenAIClient(bcfg["base_url"], model, cfg["max_new_tokens"], bcfg["timeout_s"])

    records, labels = load_set(args.set, args.limit)
    name = args.name or f"{args.backend}-{slug(model)}-{args.set}" + (
        f"-first{args.limit}" if args.limit else "")
    run = Run(name, {"backend": args.backend, "model": model, "set": args.set, "mode": mode,
                     "prompt": "ledgar_ft.prompts (system: instruction + labels, user: clause)"})
    todo = run.todo(records)
    print(f"{name}: {len(records)} clauses, {len(records) - len(todo)} already done, mode {mode}")
    t0, correct, invalid = time.time(), 0, 0
    for i, rec in enumerate(todo, 1):
        row = predict_one(client, rec, labels, mode)
        run.write([row])
        correct += row["predicted"] == row["gold"]
        invalid += row["unconstrained_valid"] is False
        if i % 10 == 0 or i == len(todo):
            rate = (time.time() - t0) / i
            print(f"  {i}/{len(todo)}  acc {correct / i:.1%}  invalid-free {invalid}  "
                  f"{rate:.1f}s/clause  ~{rate * (len(todo) - i) / 60:.0f} min left", flush=True)
    print_summary(run.finish())
    return 0


if __name__ == "__main__":
    sys.exit(main())
