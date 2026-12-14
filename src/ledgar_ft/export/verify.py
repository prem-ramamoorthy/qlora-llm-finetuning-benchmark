"""Check the exported GGUF in Ollama before it is published.

    python -m ledgar_ft.export.verify [--examples 100] [--reference hf-qwen3-8b-base-lora-val]

Needs `ollama serve` running (the Kaggle bootstrap starts it). Steps:
  1. `ollama create <model> -f Modelfile` in the GGUF folder;
  2. the first val clause: Ollama's prompt token count must equal the transformers count
     of the training prompt (same template, same tokens; reported, a mismatch is a warning);
  3. the first `verify_examples` val clauses, greedy, label constraint as fallback (like
     every other run), saved as reports/runs/ollama-<model>-val-first<N>;
  4. fails if fewer than `min_valid` of the free answers are a label, or (when the
     transformers run on val exists) fewer than `min_agreement` equal its predictions.
Q4_K_M is not fp16, so a few answers may differ; a broken template or a merge that lost
the chat-token rows shows up as invalid or never-stopping answers.
"""
import argparse
import subprocess
import sys
import time

from ledgar_ft.config import load_config, resolve
from ledgar_ft.eval.predict import Run, load_set, predict_one, print_summary, slug
from ledgar_ft.io import read_jsonl


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoTokenizer

    from ledgar_ft.eval.ollama_client import OllamaClient
    from ledgar_ft.export.gguf import gguf_path
    from ledgar_ft.train.tokenization import render_prompt

    cfg, ecfg = load_config("export"), load_config("eval")
    oc = cfg["ollama"]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--examples", type=int, default=oc["verify_examples"])
    ap.add_argument("--reference", default=f"hf-{slug(ecfg['finetuned']['base_model'])}-lora-val",
                    help="run folder in reports/runs to compare with")
    ap.add_argument("--host", default=ecfg["ollama"]["host"])
    args = ap.parse_args(argv)

    gguf = gguf_path(cfg)
    if not gguf.exists() or not (gguf.parent / "Modelfile").exists():
        sys.exit(f"VERIFY STOPPED: {gguf} or its Modelfile is missing")
    print(f"$ ollama create {oc['model']} -f Modelfile   (in {gguf.parent})", flush=True)
    subprocess.run(["ollama", "create", oc["model"], "-f", "Modelfile"], cwd=gguf.parent,
                   check=True)

    records, labels = load_set("val", args.examples)
    client = OllamaClient(args.host, oc["model"], oc["num_ctx"], ecfg["max_new_tokens"],
                          ecfg["ollama"]["timeout_s"])

    tokenizer = AutoTokenizer.from_pretrained(ecfg["finetuned"]["base_model"])
    hf_tokens = len(tokenizer(render_prompt(tokenizer, records[0]["messages"][:2]),
                              add_special_tokens=False)["input_ids"])
    first = client.complete(records[0]["messages"][:2], labels, constrained=False)
    template_ok = first.input_tokens == hf_tokens
    print(f"prompt tokens, first clause: Ollama {first.input_tokens}, transformers {hf_tokens}"
          + ("" if template_ok else "  WARNING: they differ, check the Modelfile TEMPLATE"))

    name = f"ollama-{slug(oc['model'])}-val-first{len(records)}"
    run = Run(name, {"backend": "ollama", "model": f"{oc['model']} ({gguf.name})",
                     "set": "val", "mode": "fallback", "purpose": "GGUF export check"})
    t0 = time.time()
    for rec in run.todo(records):
        run.write([predict_one(client, rec, labels, "fallback")])
    summary = run.finish({"template_tokens_match": template_ok})
    print_summary(summary)
    rows = read_jsonl(run.path)
    valid = sum(r["unconstrained_valid"] is True for r in rows) / len(rows)
    print(f"free answers that are a label: {valid:.1%} (need {oc['min_valid']:.0%}); "
          f"{(time.time() - t0) / max(len(rows), 1):.2f} s/clause")

    problems = []
    if valid < oc["min_valid"]:
        problems.append(f"only {valid:.1%} of the free answers are a label")
    ref_path = resolve(ecfg["runs_dir"]) / args.reference / "predictions.jsonl"
    if ref_path.exists():
        ref = {r["id"]: r["predicted"] for r in read_jsonl(ref_path)}
        both = [r for r in rows if r["id"] in ref]
        if both:
            agree = sum(r["predicted"] == ref[r["id"]] for r in both) / len(both)
            print(f"same answer as {args.reference}: {agree:.1%} of {len(both)} "
                  f"(need {oc['min_agreement']:.0%})")
            if agree < oc["min_agreement"]:
                problems.append(f"only {agree:.1%} of the answers match the fp16 model")
    else:
        print(f"no {args.reference} run to compare with; agreement not checked")
    if problems:
        sys.exit("VERIFY FAILED: " + "; ".join(problems))
    print("\nVERIFY OK: the GGUF answers like the fine-tuned model\n"
          "next: python -m ledgar_ft.export.publish")
    return 0


if __name__ == "__main__":
    sys.exit(main())
