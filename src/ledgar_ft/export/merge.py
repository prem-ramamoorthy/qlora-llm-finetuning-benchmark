"""Adapter -> merged fp16 weights (base + LoRA + trained chat-token rows).

    python -m ledgar_ft.export.merge [--adapter outputs/lora/adapter | <user>/<repo>]

Training used the same fp16 base weights, so merging is exact up to fp16 rounding of
W + BA. PEFT's merge_and_unload folds in the LoRA layers and the trainable token rows of
embed_tokens and lm_head (the <|im_end|> row is what makes the model stop).

Check: greedy answers on merge_check_examples val clauses before and after the merge
(on the GPUs, base in fp16 split over both like training). The run stops if more than one
answer changes or the merged model stops less often than the adapter did, so a broken
merge never reaches the GGUF.

Writes <work_dir>/merged (safetensors, 5 GB shards, tokenizer, merge_report.json).
With drop_base_cache, the downloaded base model is deleted from the Hugging Face cache
afterwards to make room for the GGUF conversion.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

from ledgar_ft.config import load_config, resolve
from ledgar_ft.eval.hf_predict import generate, resolve_adapter
from ledgar_ft.eval.predict import extract_label, load_set

GB = 1024 ** 3


def answers(model, tokenizer, records, labels) -> list[dict]:
    outs = generate(model, tokenizer, records, labels, batch_size=4, max_new_tokens=24)
    return [{"text": c.text.strip(), "label": extract_label(c.text, labels),
             "stopped": c.extra["stopped"]} for c in outs]


def drop_from_cache(repo_id: str) -> None:
    """Delete a model from the Hugging Face cache (frees ~16 GB for the 8B base)."""
    try:
        from huggingface_hub import scan_cache_dir
        cache = scan_cache_dir()
        revs = [r.commit_hash for repo in cache.repos if repo.repo_id == repo_id
                for r in repo.revisions]
        if revs:
            strategy = cache.delete_revisions(*revs)
            strategy.execute()
            print(f"deleted {repo_id} from the HF cache ({strategy.expected_freed_size / GB:.1f} GB)")
    except Exception as e:                           # never fail the export over the cache
        print(f"could not clean the HF cache: {type(e).__name__}: {e}")


def main(argv: list[str] | None = None) -> int:
    from peft import PeftModel
    from transformers import AutoTokenizer

    from ledgar_ft.train.adapter import add_fp16_guards, load_model, nonfinite_params

    cfg, tcfg, ecfg = load_config("export"), load_config("train"), load_config("eval")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapter", default=cfg["adapter"])
    ap.add_argument("--subfolder")
    ap.add_argument("--base", default=ecfg["finetuned"]["base_model"])
    ap.add_argument("--out", type=Path, default=resolve(cfg["work_dir"]) / "merged")
    ap.add_argument("--check-examples", type=int, default=cfg["merge_check_examples"])
    ap.add_argument("--keep-base-cache", action="store_true")
    args = ap.parse_args(argv)

    adapter, subfolder = resolve_adapter(args.adapter, args.subfolder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.out.parent).free
    if free < 18 * GB:
        sys.exit(f"MERGE STOPPED: {free / GB:.1f} GB free in {args.out.parent}; the merged "
                 "fp16 model needs ~16.4 GB")
    if args.out.exists():
        shutil.rmtree(args.out)

    t0 = time.time()
    records, labels = load_set("val", args.check_examples)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = load_model(args.base, tcfg)
    model = PeftModel.from_pretrained(model, adapter, subfolder=subfolder)
    if torch.cuda.is_available():
        add_fp16_guards(model)
    bad = nonfinite_params(model, trainable_only=False)
    if bad:
        sys.exit(f"MERGE STOPPED: the adapter holds NaN/inf weights ({bad[0]}): it comes "
                 "from a diverged training run")
    model.eval()
    print(f"adapter {adapter}{'/' + subfolder if subfolder else ''} loaded on {args.base}")

    before = answers(model, tokenizer, records, labels)
    model = model.merge_and_unload()
    after = answers(model, tokenizer, records, labels)

    changed = [(r["label"], b["text"], a["text"]) for r, b, a in zip(records, before, after)
               if b["text"] != a["text"]]
    stopped_b, stopped_a = sum(b["stopped"] for b in before), sum(a["stopped"] for a in after)
    correct_b = sum(b["label"] == r["label"] for b, r in zip(before, records))
    correct_a = sum(a["label"] == r["label"] for a, r in zip(after, records))
    n = len(records)
    print(f"merge check on {n} val clauses: adapter {correct_b}/{n} correct, {stopped_b} "
          f"stopped | merged {correct_a}/{n} correct, {stopped_a} stopped | "
          f"{len(changed)} answers changed")
    for gold, b, a in changed:
        print(f"    gold={gold!r} adapter={b[:50]!r} merged={a[:50]!r}")
    if len(changed) > 1 or stopped_a < stopped_b:
        sys.exit("MERGE STOPPED: the merged model answers differently from base + adapter")

    model.config.use_cache = True
    t = time.time()
    model.save_pretrained(str(args.out), safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(str(args.out))
    report = {"base": args.base, "adapter": adapter, "subfolder": subfolder,
              "check_examples": n, "changed": len(changed),
              "correct_adapter": correct_b, "correct_merged": correct_a,
              "stopped_adapter": stopped_b, "stopped_merged": stopped_a}
    (args.out / "merge_report.json").write_text(json.dumps(report, indent=2) + "\n")
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
    print(f"saved {args.out} ({size / GB:.1f} GB) in {time.time() - t:.0f}s")

    del model
    torch.cuda.empty_cache()
    if load_config("export")["drop_base_cache"] and not args.keep_base_cache:
        drop_from_cache(args.base)
    print(f"\nMERGE DONE in {time.time() - t0:.0f}s: {args.out}\n"
          "next: python -m ledgar_ft.export.gguf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
