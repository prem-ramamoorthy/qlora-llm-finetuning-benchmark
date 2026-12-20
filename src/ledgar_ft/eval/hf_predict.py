"""Predictions from the fine-tuned model (base + LoRA adapter) with transformers.

    python -m ledgar_ft.eval.hf_predict --adapter outputs/lora/adapter --set val
    python -m ledgar_ft.eval.hf_predict --adapter <user>/<repo> --subfolder last-checkpoint
    python -m ledgar_ft.eval.hf_predict --set val          # no adapter: Qwen3-8B-Base as is

Without --adapter it scores the untuned base model with exactly the same prompt,
decoding and label constraint, so base vs fine-tuned differ only by the adapter. The base
model never learned the chat format (it rarely answers with a bare label and doesn't
stop), so expect nearly every answer to be invalid without the constraint: its score is
what the label constraint gets out of it.

Runs on the Kaggle GPUs (base in fp16 split over both, like training). The prompt is
rendered exactly as in training (tokenization.render_prompt). Greedy, batched, stops at
<|im_end|>. Mode fallback (default): clauses whose free answer is not a label are
decoded again under a prefix trie of the label token sequences, which allows only a
label followed by <|im_end|>. Confidence comes from the raw (unconstrained) logits.

Latency in this file is batch wall time / batch size, not a per-request latency; serving
latency is measured later with Ollama on the merged GGUF.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

from ledgar_ft.config import load_config
from ledgar_ft.eval.predict import (MODES, Completion, Run, extract_label, load_set,
                                    prediction, print_summary, slug)
from ledgar_ft.train.tokenization import IM_END, render_prompt


class LabelTrie:
    """Allowed next tokens so that the answer is exactly one label, then the stop token."""

    def __init__(self, tokenizer, labels: list[str], stop_id: int):
        self.root, self.stop_id = {}, stop_id
        for label in labels:
            node = self.root
            for t in tokenizer(label, add_special_tokens=False)["input_ids"]:
                node = node.setdefault(t, {})
            node[stop_id] = {}

    def allowed(self, generated: list[int]) -> list[int]:
        node = self.root
        for t in generated:
            node = node.get(t)
            if node is None:              # finished (stop, then padding)
                return [self.stop_id]
        return list(node) or [self.stop_id]


def generate(model, tokenizer, records: list[dict], labels: list[str], batch_size: int,
             max_new_tokens: int, constrained: bool = False) -> list[Completion]:
    """Greedy answers for records (chat records; the assistant turn is ignored)."""
    from ledgar_ft.train.adapter import input_device

    stop_id = tokenizer.convert_tokens_to_ids(IM_END)
    stops = {stop_id, tokenizer.eos_token_id, tokenizer.pad_token_id} - {None}
    trie = LabelTrie(tokenizer, labels, stop_id) if constrained else None
    tokenizer.padding_side = "left"
    prompts = [render_prompt(tokenizer, r["messages"][:2]) for r in records]
    lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = sorted(range(len(records)), key=lambda i: lengths[i])
    results: list[Completion | None] = [None] * len(records)
    was_training = model.training
    model.eval()
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(input_device(model))
        width = enc["input_ids"].shape[1]
        kwargs = {}
        if trie:
            kwargs["prefix_allowed_tokens_fn"] = (
                lambda _b, ids: trie.allowed(ids[width:].tolist()))
        t = time.time()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=list(stops), pad_token_id=tokenizer.pad_token_id,
                                 use_cache=True, output_logits=True,
                                 return_dict_in_generate=True, **kwargs)
        per_request = (time.time() - t) / len(idx)
        new = out.sequences[:, width:]
        # raw logits, so a constrained answer keeps the model's own probability. One step at
        # a time: stacking every step's fp32 log-softmax (batch x steps x 152k vocab) costs
        # hundreds of MB, and the untuned base model always runs to max_new_tokens.
        chosen = torch.stack([
            torch.log_softmax(step.float(), -1)
            .gather(-1, new[:, k:k + 1].to(step.device)).squeeze(-1).cpu()
            for k, step in enumerate(out.logits)], 1)
        del out
        for row, i in enumerate(idx):
            ids, lps = [], []
            for tok, lp in zip(new[row].tolist(), chosen[row].tolist()):
                if tok in stops:
                    break
                ids.append(tok)
                lps.append(lp)
            results[i] = Completion(
                text=tokenizer.decode(ids),
                tokens=[(tokenizer.decode([t]), lp) for t, lp in zip(ids, lps)],
                input_tokens=lengths[i], output_tokens=len(ids) + 1,
                latency_s=round(per_request, 3),
                extra={"stopped": len(ids) < new.shape[1]})
    model.train(was_training)
    return results


def predict(model, tokenizer, records, labels, batch_size, max_new_tokens, mode) -> list[dict]:
    free = (generate(model, tokenizer, records, labels, batch_size, max_new_tokens)
            if mode != "constrained" else [None] * len(records))
    need = [i for i, f in enumerate(free)
            if mode == "constrained" or (mode == "fallback" and extract_label(f.text, labels) is None)]
    forced = [None] * len(records)
    if need:
        print(f"  constrained decoding for {len(need)} clauses")
        done = generate(model, tokenizer, [records[i] for i in need], labels, batch_size,
                        max_new_tokens, constrained=True)
        for i, c in zip(need, done):
            forced[i] = c
    return [prediction(r, labels, f, c) for r, f, c in zip(records, free, forced)]


def is_local_path(adapter: str) -> bool:
    """A Hub repo id is exactly `namespace/name`; anything else, or a path that exists, is
    a local folder."""
    return Path(adapter).exists() or Path(adapter).is_absolute() or adapter.count("/") != 1


def resolve_adapter(adapter: str, subfolder: str | None,
                    hub_repo: str | None = None) -> tuple[str, str | None]:
    """Where to load the adapter from, as (folder or repo id, subfolder).

    A local folder without adapter_config.json is what a new Kaggle session sees:
    /kaggle/working starts empty, so outputs/lora/adapter only exists if `train` finished in
    this same session. Then fall back to, in order:
      1. the newest checkpoint-N next to it (a run that stopped on its time budget here);
      2. the Hub repo the training run pushed to: the final adapter at its root when the
         run finished (training_complete.json is there), else last-checkpoint/. The root
         holds the latest checkpoint's adapter during training too, so without the
         completion file it is not a final result.
    hub_repo: the training repo; None means look it up (needs HF_TOKEN)."""
    if not is_local_path(adapter):
        return adapter, subfolder                    # Hub repo id: PEFT checks it itself
    folder = Path(adapter) / (subfolder or "")
    if (folder / "adapter_config.json").exists():
        return adapter, subfolder

    checkpoints = sorted(Path(adapter).parent.glob("checkpoint-*/adapter_config.json"),
                         key=lambda p: int(p.parent.name.split("-")[-1]))
    if checkpoints:
        ckpt = str(checkpoints[-1].parent)
        print(f"WARNING: no final adapter in {folder}; using the latest checkpoint {ckpt} "
              "(training did not finish: not a final result)")
        return ckpt, None

    if hub_repo is None:
        from ledgar_ft.train.lora import hub_repo as find_repo
        hub_repo = find_repo(load_config("train")["run"]["hub_repo"])
    if hub_repo:
        from huggingface_hub import list_repo_files
        try:
            files = set(list_repo_files(hub_repo))
        except Exception as e:                       # repo missing, no access, offline
            files = set()
            print(f"could not list Hub repo {hub_repo}: {type(e).__name__}: {e}")
        from ledgar_ft.train.lora import DONE_FILE
        if "adapter_config.json" in files and DONE_FILE in files:
            print(f"no adapter in {folder}; using the final adapter from the Hub: {hub_repo}")
            return hub_repo, None
        if "last-checkpoint/adapter_config.json" in files:
            print(f"WARNING: no adapter in {folder} and no final adapter on the Hub; using "
                  f"{hub_repo}/last-checkpoint (training did not finish: not a final result)")
            return hub_repo, "last-checkpoint"

    sys.exit(
        f"PREDICTION STOPPED: no adapter_config.json in {folder}, no checkpoint-N next to it"
        + (f", and no adapter in the Hub repo {hub_repo}" if hub_repo else
           ", and no HF_TOKEN to look on the Hub") + ".\n"
        "On Kaggle /kaggle/working is empty in every new session, so the local adapter only "
        "exists if `train` finished in this same session. Either add the HF_TOKEN secret "
        "(training pushes the adapter to <your HF user>/ledgar-qwen3-8b-lora), pass a Hub "
        "repo id with --adapter (ADAPTER=<user>/<repo> in the bootstrap), or run "
        "STAGES=train,predict_ft in one session.")


def main(argv: list[str] | None = None) -> int:
    from peft import PeftModel
    from transformers import AutoTokenizer

    from ledgar_ft.train.adapter import add_fp16_guards, load_model, nonfinite_params

    ecfg, tcfg = load_config("eval"), load_config("train")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapter", help="local folder or Hugging Face repo id; "
                    "omit to score the base model without an adapter")
    ap.add_argument("--subfolder", help="adapter subfolder in the repo, e.g. last-checkpoint")
    ap.add_argument("--base", default=ecfg["finetuned"]["base_model"])
    ap.add_argument("--set", default="val", choices=list(ecfg["sets"]))
    ap.add_argument("--mode", choices=MODES, default="fallback")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=ecfg["finetuned"]["batch_size"])
    ap.add_argument("--name")
    args = ap.parse_args(argv)

    if args.adapter:                     # before loading 16 GB of weights, so it fails fast
        args.adapter, args.subfolder = resolve_adapter(args.adapter, args.subfolder)
    records, labels = load_set(args.set, args.limit)
    kind = "lora" if args.adapter else "base"
    name = args.name or (f"hf-{slug(args.base)}-{kind}-{args.set}"
                         + (f"-first{args.limit}" if args.limit else ""))
    run = Run(name, {"backend": "hf", "model": args.base + (
                         f" + {args.adapter}" + (f"/{args.subfolder}" if args.subfolder else "")
                         if args.adapter else " (no adapter)"),
                     "set": args.set, "mode": args.mode, "batch_size": args.batch_size})
    todo = run.todo(records)
    print(f"{name}: {len(records)} clauses, {len(records) - len(todo)} already done")
    if not todo:
        print_summary(run.finish())
        return 0
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = load_model(args.base, tcfg)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, subfolder=args.subfolder)
        if torch.cuda.is_available():
            add_fp16_guards(model)          # the LoRA wrappers are new modules
        bad = nonfinite_params(model, trainable_only=False)
        if bad:
            sys.exit(f"PREDICTION STOPPED: the adapter holds NaN/inf weights ({bad[0]}, "
                     f"{len(bad)} tensors): it comes from a diverged training run")
    t0, chunk = time.time(), 200
    for start in range(0, len(todo), chunk):          # write as it goes, so a cut resumes
        part = todo[start:start + chunk]
        run.write(predict(model, tokenizer, part, labels, args.batch_size,
                          ecfg["max_new_tokens"], args.mode))
        print(f"  {start + len(part)}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    n = len(todo)
    print_summary(run.finish({"throughput_per_s": round(n / (time.time() - t0), 2) if n else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
