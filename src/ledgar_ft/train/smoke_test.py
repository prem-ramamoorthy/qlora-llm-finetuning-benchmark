"""Smoke test: LoRA on 100 examples for a few steps, end to end.

Proves the pipeline runs: chat JSONL -> Qwen3 chat template -> answer-only labels ->
16-bit base + LoRA -> optimizer steps that really update the adapter -> greedy
generation -> parse label -> save adapter. It does not measure quality.

Runs only on data that passed validation: data_report.json next to the chat file must
say "ok" and be newer than the chat file and labels.json (python -m ledgar_ft.data.pipeline
writes it). --skip-data-check is for a hand-made file that has no report.

Fails if the loss is not finite, if no step produced a finite gradient norm (with fp16,
the loss scaler skips a step whose gradients overflow, so a run can "finish" without
learning anything), or if the LoRA weights did not change.

Kaggle (T4 x2, the real model split over both GPUs):
    python -m ledgar_ft.train.smoke_test --data /kaggle/input/<dataset>/train_chat.jsonl

Locally on CPU, with a small model of the same family (same tokenizer and template):
    python -m ledgar_ft.train.smoke_test --model Qwen/Qwen3-0.6B-Base --max-length 1024
"""
import argparse
import json
import math
import statistics
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainerCallback, TrainingArguments)

from ledgar_ft.config import load_config, resolve
from ledgar_ft.data.validate import REPORT_NAME, report_problem
from ledgar_ft.io import read_jsonl
from ledgar_ft.labels import load_labels
from ledgar_ft.prompts import parse_label
from ledgar_ft.train.tokenization import IGNORE_INDEX, IM_END, check_template, encode


class LogRecorder(TrainerCallback):
    def __init__(self):
        self.losses, self.grad_norms = [], []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.losses.append(float(logs["loss"]))
            self.grad_norms.append(float(logs.get("grad_norm", "nan")))


def lora_b_norm(model) -> float:
    """LoRA initialises B to zero, so this stays 0.0 until an optimizer step is applied."""
    return sum(p.detach().float().abs().sum().item()
               for n, p in model.named_parameters() if "lora_B" in n)


def parse_args(cfg: dict) -> argparse.Namespace:
    smoke = cfg["smoke"]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=cfg["base_model"])
    p.add_argument("--data", default=cfg["train_path"])
    p.add_argument("--labels", default=None,
                   help="default: labels.json in the same folder as --data")
    p.add_argument("--n", type=int, default=smoke["n_examples"])
    p.add_argument("--steps", type=int, default=smoke["max_steps"])
    p.add_argument("--max-length", type=int, default=cfg["max_seq_length"])
    p.add_argument("--n-generate", type=int, default=smoke["n_generate"])
    p.add_argument("--output", default=smoke["output_dir"])
    p.add_argument("--skip-data-check", action="store_true",
                   help=f"run without a passing {REPORT_NAME} next to --data")
    return p.parse_args()


def load_model(name: str, cfg: dict):
    if torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        max_memory = {i: cfg["max_memory"][i] for i in range(n_gpu) if i in cfg["max_memory"]}
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, device_map="auto",
            max_memory=max_memory or None, attn_implementation="sdpa")
        print(f"GPUs: {n_gpu} | device map: {sorted(set(model.hf_device_map.values()), key=str)}")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        print("No CUDA: running on CPU in fp32")
    return model


def main() -> None:
    cfg = load_config("train")
    args = parse_args(cfg)
    t0 = time.time()
    on_gpu = torch.cuda.is_available()

    # 1. Data, only if it passed validation
    data_path = resolve(args.data)
    labels_path = resolve(args.labels) if args.labels else data_path.parent / "labels.json"
    if args.skip_data_check:
        checked = "data check skipped"
    else:
        problem = report_problem(data_path.parent, [data_path, labels_path])
        if problem:
            sys.exit(f"SMOKE TEST STOPPED: {problem}")
        report = json.loads((data_path.parent / REPORT_NAME).read_text())
        n_warn = sum(w["count"] for w in report["warnings"].values())
        checked = f"{REPORT_NAME}: ok, {n_warn} warnings"
    labels = load_labels(labels_path)
    records = read_jsonl(data_path)[: args.n]
    print(f"[1/6] data: {len(records)} records from {args.data} ({checked})")

    # 2. Tokenize with the chat template, loss on the answer only
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    check_template(tokenizer, records[0]["messages"])
    encoded = [encode(tokenizer, r["messages"], args.max_length) for r in records]
    lengths = [len(e["input_ids"]) for e in encoded]
    print(f"[2/6] tokens per example: median {statistics.median(lengths):.0f}, "
          f"max {max(lengths)}, truncated {sum(e['truncated'] for e in encoded)}")

    first = encoded[0]
    supervised = [t for t, lab in zip(first["input_ids"], first["labels"]) if lab != IGNORE_INDEX]
    target = tokenizer.decode(supervised)
    expected = records[0]["label"] + IM_END
    assert target == expected, f"loss mask wrong: {target!r} != {expected!r}"
    print(f"      loss covers only: {target!r}")
    dataset = [{k: e[k] for k in ("input_ids", "attention_mask", "labels")} for e in encoded]

    # 3. Model + LoRA (adapter weights are kept in fp32 by PEFT on a 16-bit base)
    model = load_model(args.model, cfg)
    model.config.use_cache = False
    # Works on transformers 4.x and 5.x (5.x warns it is renamed to activation_checkpointing_*)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], bias="none", task_type="CAUSAL_LM"))
    print("[3/6] ", end="")
    model.print_trainable_parameters()

    # 4. A few training steps
    recorder = LogRecorder()
    assert lora_b_norm(model) == 0.0
    output_dir = resolve(args.output)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir), max_steps=args.steps,
            per_device_train_batch_size=1, gradient_accumulation_steps=1,
            learning_rate=cfg["training"]["learning_rate"], warmup_steps=0,
            logging_steps=1, save_strategy="no", report_to="none",
            fp16=on_gpu, remove_unused_columns=False, dataloader_num_workers=0),
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True,
                                             label_pad_token_id=IGNORE_INDEX),
        callbacks=[recorder],
    )
    trainer.train()
    losses, norms = recorder.losses, recorder.grad_norms
    applied = sum(math.isfinite(g) for g in norms)
    scaler = getattr(trainer.accelerator, "scaler", None)
    print(f"[4/6] train: {len(losses)} steps, {applied} applied "
          f"({len(norms) - applied} skipped: gradient overflow)"
          + (f", final fp16 loss scale {scaler.get_scale():.0f}" if scaler else ""))
    print("      loss      " + " ".join(f"{x:.2f}" for x in losses))
    print("      grad_norm " + " ".join(f"{g:.2f}" for g in norms))
    assert losses and all(math.isfinite(x) for x in losses), f"non-finite loss: {losses}"
    assert applied > 0, (
        "every step was skipped (gradient norm nan/inf): the adapter never updated. "
        "If the fp16 loss scale above fell to ~1, it is a real overflow, not scaler warm-up.")
    b_norm = lora_b_norm(model)
    assert b_norm > 0, "LoRA B weights are still zero: no update reached the adapter"
    print(f"      LoRA B |w| sum: 0 -> {b_norm:.4f} (adapter was updated)")
    if on_gpu:
        peaks = [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]
        print("      peak GPU memory: " + ", ".join(f"GPU{i} {g:.1f} GiB" for i, g in enumerate(peaks)))

    # 5. Generate on a few examples and parse the label
    model.eval()
    stop_ids = [tokenizer.convert_tokens_to_ids(IM_END), tokenizer.eos_token_id]
    print(f"[5/6] generate on {args.n_generate} examples:")
    for rec in records[: args.n_generate]:
        prompt = tokenizer.apply_chat_template(rec["messages"][:-1], tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(model.get_input_embeddings().weight.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=16, do_sample=False,
                                 eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
                                 use_cache=True)
        reply = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_label(reply, labels)
        print(f"      gold={rec['label']!r} reply={reply.strip()!r} parsed={pred!r}")

    # 6. Save the adapter
    model.save_pretrained(output_dir / "adapter")
    saved = sorted(p.name for p in (output_dir / "adapter").iterdir())
    assert "adapter_config.json" in saved, saved
    print(f"[6/6] adapter saved to {output_dir / 'adapter'}: {saved}")
    print(f"\nSMOKE TEST PASSED in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
