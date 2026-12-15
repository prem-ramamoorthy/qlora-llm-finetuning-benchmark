"""Full 16-bit LoRA run: Qwen3-8B-Base on the 10,000 training clauses, Kaggle T4 x2.

    python -m ledgar_ft.train.lora              # starts, or resumes from the last checkpoint

Settings are in configs/train.yaml (lora, training, run). One process, the fp16 base
split over both GPUs, LoRA r64 on all linear layers plus the four chat-token rows (see
adapter.py), fp16 mixed precision with fp32 adapter weights, gradient checkpointing.

Two epochs take ~14 h, more than one Kaggle session (12 h). So:
  - a checkpoint every run.save_steps optimizer steps, each pushed to the Hugging Face
    Hub (private repo, `last-checkpoint/` holds optimizer and scheduler state too);
  - after run.time_budget_hours, counted from SESSION_START (set by the Kaggle bootstrap
    when the session begins) or else from now, the run saves, pushes and stops cleanly;
  - the next run resumes from the local checkpoint, or from the Hub one in a new session;
  - a finished run writes training_complete.json next to the final adapter, locally and at
    the root of the Hub repo. Until then the root adapter is only the latest checkpoint
    (the Trainer copies every save there), so training_done() looks for that file.
W&B: one run id per configuration, so the sessions of one training run log to one curve.

NaN protection (fp16 on T4): activations are clamped to fp16's range (adapter.py); before
training, the loss of the longest clauses must be finite; an optimizer step whose
gradients are not finite is skipped (on top of the fp16 loss scaler); after every step
NanGuard stops the run, before anything is saved, if an adapter weight is NaN/inf or if
too many steps in a row were skipped; a checkpoint with NaN weights is never resumed.

Logged (W&B when WANDB_API_KEY is set, and the notebook output): loss, learning rate,
grad norm, peak memory per GPU, val loss on run.eval_examples clauses every
run.eval_steps, and at 50% and at the end greedy answers on run.sample_examples val
clauses (accuracy, valid-label rate, stop rate, a few examples).

Refuses to start on data that hasn't passed validation or differs from data/frozen.json.

The W&B sweep (train/sweep.py) calls train() with its own learning rate, rank, epochs and
a train subset, without checkpoints or Hub pushes.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import torch
from transformers import (AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments)

from ledgar_ft.config import load_config, resolve
from ledgar_ft.data import freeze
from ledgar_ft.data.validate import report_problem
from ledgar_ft.eval.predict import extract_label
from ledgar_ft.io import read_jsonl
from ledgar_ft.labels import load_labels
from ledgar_ft.train.adapter import add_lora, input_device, load_model, nonfinite_params
from ledgar_ft.train.tokenization import IGNORE_INDEX, check_template, encode

DONE_FILE = "training_complete.json"


class LoggingTrainer(Trainer):
    """Adds the peak memory of each GPU to every training log line, and never lets the
    optimizer apply non-finite gradients."""

    nonfinite_skips = 0
    last_step_skipped = False

    def create_optimizer(self, *args, **kwargs):
        return guard_optimizer(super().create_optimizer(*args, **kwargs), self)

    def log(self, logs: dict, *args, **kwargs) -> None:
        if torch.cuda.is_available() and "loss" in logs:
            for i in range(torch.cuda.device_count()):
                logs[f"gpu{i}_peak_gb"] = round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
        super().log(logs, *args, **kwargs)


def guard_optimizer(opt, owner):
    """Make opt.step() a no-op when any gradient is NaN/inf; sets owner.last_step_skipped
    and counts owner.nonfinite_skips. Stays a bound method, which LR schedulers require."""
    if getattr(opt, "_finite_guard", False):
        return opt
    inner = opt.step

    def guarded_step(self_opt, *a, **kw):
        by_device: dict = {}
        for g in self_opt.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    by_device.setdefault(p.grad.device, []).append(torch.isfinite(p.grad).all())
        finite = all(bool(torch.stack(v).all()) for v in by_device.values())
        owner.last_step_skipped = not finite
        if not finite:
            owner.nonfinite_skips += 1
            return None
        return inner(*a, **kw)

    opt.step = types.MethodType(guarded_step, opt)
    opt._finite_guard = True
    return opt


class NanGuard(TrainerCallback):
    """Stop the run, before the step is saved, when the adapter weights are no longer
    finite or when no update has been applied for max_skipped steps in a row (the
    gradients are inf/NaN on every step: fp16 overflow). The fp16 loss scaler skips a few
    steps at the start while it finds its scale; that is normal."""

    def __init__(self, max_skipped: int = 30):
        self.max_skipped, self.in_a_row, self.trainer = max_skipped, 0, None

    def on_step_end(self, args, state, control, model=None, optimizer=None, **kwargs):
        skipped = bool(getattr(optimizer, "step_was_skipped", False)) or \
            bool(self.trainer and self.trainer.last_step_skipped)
        self.in_a_row = self.in_a_row + 1 if skipped else 0
        bad = nonfinite_params(model)
        if bad:
            raise RuntimeError(
                f"TRAINING STOPPED at step {state.global_step}: {len(bad)} adapter tensors "
                f"hold NaN/inf (e.g. {bad[0]}). Nothing from this step was saved.")
        if self.in_a_row >= self.max_skipped:
            raise RuntimeError(
                f"TRAINING STOPPED at step {state.global_step}: the last {self.in_a_row} "
                "optimizer steps were all skipped because the gradients were inf/NaN, so "
                "the model is not learning (fp16 overflow). Lower training.learning_rate "
                "or max_seq_length in configs/train.yaml.")


def check_forward(model, dataset: list[dict], n: int = 6) -> None:
    """Loss of the n longest examples must be finite before an 11 h run starts."""
    if not torch.cuda.is_available():
        return
    longest = sorted(dataset, key=lambda e: -len(e["input_ids"]))[:n]
    dev = input_device(model)
    was_training = model.training
    model.eval()
    losses = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for e in longest:
            out = model(input_ids=torch.tensor([e["input_ids"]], device=dev),
                        labels=torch.tensor([e["labels"]], device=dev))
            losses.append(float(out.loss))
    model.train(was_training)
    print("forward check, longest clauses: loss " + " ".join(f"{x:.2f}" for x in losses),
          flush=True)
    if not all(math.isfinite(x) for x in losses):
        sys.exit("TRAINING STOPPED: the fp16 forward pass gives a NaN/inf loss on the "
                 "longest clauses even with the overflow guards; nothing was trained.")


class TimeBudget(TrainerCallback):
    """Save (and push) and stop once the session has used its budget."""

    def __init__(self, hours: float, save: bool = True):
        self.deadline, self.hours, self.stopped = time.time() + hours * 3600, hours, False
        self.save = save

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() > self.deadline and not self.stopped:
            print(f"\ntime budget of {self.hours:.2f} h reached at step {state.global_step}: "
                  + ("saving, pushing and stopping" if self.save else "stopping"), flush=True)
            control.should_save = self.save
            control.should_training_stop = True
            self.stopped = True


class SampleOutputs(TrainerCallback):
    """Greedy answers on a few val clauses at 50% of training and at the end."""

    def __init__(self, tokenizer, records: list[dict], labels: list[str]):
        self.tokenizer, self.records, self.labels = tokenizer, records, labels
        self.trainer = None
        self.done_half = False

    def run(self, model, tag: str, step: int) -> None:
        from ledgar_ft.eval.hf_predict import generate
        t = time.time()
        outs = generate(model, self.tokenizer, self.records, self.labels, batch_size=4,
                        max_new_tokens=24)
        preds = [extract_label(c.text, self.labels) for c in outs]
        n = len(outs)
        metrics = {f"sample/accuracy": sum(p == r["label"] for p, r in zip(preds, self.records)) / n,
                   f"sample/valid_label": sum(p is not None for p in preds) / n,
                   f"sample/stopped": sum(c.extra["stopped"] for c in outs) / n}
        print(f"\n[{tag} @ step {step}] {n} val clauses in {time.time() - t:.0f}s: "
              + ", ".join(f"{k.split('/')[1]} {v:.0%}" for k, v in metrics.items()))
        for c, r in list(zip(outs, self.records))[:6]:
            print(f"    gold={r['label']!r} answer={c.text.strip()[:60]!r} stopped={c.extra['stopped']}")
        if self.trainer is not None:
            self.trainer.log(metrics)

    def on_train_begin(self, args, state, control, **kwargs):
        # resumed past the halfway point: that sample was taken in an earlier session
        self.done_half = state.global_step >= state.max_steps // 2

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not self.done_half and state.global_step >= state.max_steps // 2:
            self.done_half = True
            self.run(model, "halfway", state.global_step)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if state.global_step >= state.max_steps:
            self.run(model, "end", state.global_step)


def hub_repo(cfg_repo: str | None) -> str | None:
    if not os.environ.get("HF_TOKEN"):
        return None
    if cfg_repo:
        return cfg_repo
    from huggingface_hub import whoami
    return f"{whoami()['name']}/ledgar-qwen3-8b-lora"


def training_done(output_dir, repo: str | None) -> dict | None:
    """The completion record of a finished run (local or on the Hub), else None."""
    local = output_dir / DONE_FILE
    if local.exists() and (output_dir / "adapter" / "adapter_config.json").exists():
        return json.loads(local.read_text())
    if repo:
        from huggingface_hub import hf_hub_download
        try:
            return json.loads(open(hf_hub_download(repo, DONE_FILE)).read())
        except Exception:
            return None
    return None


def session_hours_left(hours: float) -> float:
    """hours minus the time this Kaggle session has already used (SESSION_START)."""
    start = float(os.environ.get("SESSION_START") or time.time())
    return hours - (time.time() - start) / 3600


def wandb_run_id(cfg: dict, model_name: str, repo: str | None) -> str:
    """Same id for every session of the same training run (resumes the W&B run)."""
    key = json.dumps([model_name, repo, cfg["lora"], cfg["training"]], sort_keys=True)
    return "lora-" + hashlib.sha1(key.encode()).hexdigest()[:12]


def checkpoint_finite(path) -> bool:
    """False if the checkpoint's adapter weights hold NaN/inf (a diverged run)."""
    f = Path(path) / "adapter_model.safetensors"
    if not f.exists():
        return True
    from safetensors.torch import load_file
    return all(bool(torch.isfinite(t).all()) for t in load_file(str(f)).values())


def find_checkpoint(output_dir, repo: str | None) -> str | None:
    """A checkpoint to resume from, or None. Never one with NaN weights."""
    path = _find_checkpoint(output_dir, repo)
    if path and not checkpoint_finite(path):
        print(f"WARNING: checkpoint {path} has NaN/inf adapter weights (a diverged run): "
              "ignoring it and starting fresh; the next checkpoints replace it on the Hub")
        return None
    return path


def _find_checkpoint(output_dir, repo: str | None) -> str | None:
    """Latest local checkpoint-N, else the Hub repo's last-checkpoint/, else None.
    The Hub copy goes next to output_dir, not inside it: the Trainer uploads output_dir."""
    local = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if local:
        return str(local[-1])
    if repo:
        from huggingface_hub import list_repo_files, snapshot_download
        try:
            files = list_repo_files(repo)
        except Exception:
            return None                      # repo not created yet: a fresh start
        if any(f.startswith("last-checkpoint/") for f in files):
            print(f"downloading {repo}/last-checkpoint to resume")
            local = output_dir.parent / f"{output_dir.name}-from-hub"
            snapshot_download(repo, allow_patterns=["last-checkpoint/*"], local_dir=local)
            return str(local / "last-checkpoint")
    return None


def check_data(*paths) -> None:
    problem = report_problem(paths[0].parent, paths)
    if problem:
        sys.exit(f"TRAINING STOPPED: {problem}")
    diffs = freeze.check()
    if diffs:
        sys.exit("TRAINING STOPPED: the data differs from data/frozen.json:\n  " + "\n  ".join(diffs))


def with_overrides(cfg: dict, learning_rate: float | None = None, r: int | None = None,
                   alpha: int | None = None, epochs: float | None = None) -> dict:
    """A copy of configs/train.yaml with the sweep's (or the command line's) values."""
    cfg = copy.deepcopy(cfg)
    if learning_rate is not None:
        cfg["training"]["learning_rate"] = learning_rate
    if r is not None:
        cfg["lora"]["r"] = r
    if alpha is not None:
        cfg["lora"]["alpha"] = alpha
    if epochs is not None:
        cfg["training"]["epochs"] = epochs
    return cfg


def train(cfg: dict, *, model_name: str, output: str, limit_train: int | None = None,
          max_steps: int | None = None, push: bool = True, fresh: bool = False,
          checkpoints: bool = True, samples: bool = True, periodic_eval: bool = True,
          time_budget_hours: float | None = None) -> dict:
    """Train one adapter. Returns the trainer and what callers need afterwards.

    checkpoints=False (the sweep): no checkpoints, no Hub, no resume, and the time budget
    stops the run without saving. periodic_eval=False: no val loss during training (the
    sweep computes it once at the end, so every trial is measured the same way)."""
    tr, run = cfg["training"], cfg["run"]
    on_gpu = torch.cuda.is_available()

    train_path, val_path = resolve(cfg["train_path"]), resolve(cfg["val_path"])
    labels_path = train_path.parent / "labels.json"
    check_data(train_path, val_path, labels_path)
    labels = load_labels(labels_path)
    train_records = read_jsonl(train_path)[:limit_train]
    val_records = read_jsonl(val_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    check_template(tokenizer, train_records[0]["messages"])
    t = time.time()
    keys = ("input_ids", "attention_mask", "labels")
    train_ds = [{k: e[k] for k in keys} for e in
                (encode(tokenizer, r["messages"], cfg["max_seq_length"]) for r in train_records)]
    eval_ds = [{k: e[k] for k in keys} for e in
               (encode(tokenizer, r["messages"], cfg["max_seq_length"])
                for r in val_records[: run["eval_examples"]])]
    print(f"tokenized {len(train_ds):,} train + {len(eval_ds)} val clauses in {time.time() - t:.0f}s")

    per_step = tr["per_device_batch_size"] * tr["gradient_accumulation_steps"]
    total_steps = max_steps or math.ceil(len(train_ds) / per_step) * tr["epochs"]
    repo = hub_repo(run["hub_repo"]) if push and checkpoints else None
    if repo:                       # fail now, not after loading 16 GB of weights
        from ledgar_ft.hub import ensure_writable
        ensure_writable(repo)
    if push and checkpoints and not repo:
        print("WARNING: no HF_TOKEN, so checkpoints stay on this machine only: a run cut off "
              "by the Kaggle session limit cannot resume in a new session")
    output_dir = resolve(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = None if fresh or not checkpoints else find_checkpoint(output_dir, repo)
    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", run["wandb_project"])
        if checkpoints:                      # the full run: one W&B run across sessions
            os.environ.setdefault("WANDB_RUN_ID", wandb_run_id(cfg, model_name, repo))
            os.environ.setdefault("WANDB_RESUME", "allow")
    print(f"{total_steps} optimizer steps of {per_step} clauses | lr {tr['learning_rate']} | "
          f"r {cfg['lora']['r']} alpha {cfg['lora']['alpha']} | epochs {tr['epochs']} | "
          f"hub: {repo or 'off'} | W&B: {'on' if use_wandb else 'off'} | "
          + (f"resuming from {checkpoint}" if checkpoint else "fresh start"))

    model = load_model(model_name, cfg)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = add_lora(model, tokenizer, cfg["lora"])
    model.print_trainable_parameters()
    check_forward(model, train_ds)

    if time_budget_hours is None:
        time_budget_hours = session_hours_left(run["time_budget_hours"])
    print(f"time budget: {time_budget_hours:.2f} h left for training in this session")
    budget = TimeBudget(time_budget_hours, save=checkpoints)
    nan_guard = NanGuard()
    callbacks = [budget, nan_guard]
    sampler = None
    if samples:
        sampler = SampleOutputs(tokenizer, val_records[: run["sample_examples"]], labels)
        callbacks.append(sampler)
    targs = TrainingArguments(
        output_dir=str(output_dir), run_name=output_dir.name, seed=tr["seed"],
        num_train_epochs=tr["epochs"], max_steps=max_steps or -1,
        per_device_train_batch_size=tr["per_device_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=tr["learning_rate"], lr_scheduler_type=tr["lr_scheduler"],
        warmup_steps=max(1, round(tr["warmup_ratio"] * total_steps)),
        max_grad_norm=tr["max_grad_norm"], fp16=on_gpu,
        logging_steps=run["logging_steps"], logging_first_step=True,
        logging_nan_inf_filter=False,      # show a NaN loss as nan, not as 0
        eval_strategy="steps" if periodic_eval else "no", eval_steps=run["eval_steps"],
        prediction_loss_only=True,
        save_strategy="steps" if checkpoints else "no", save_steps=run["save_steps"],
        save_total_limit=run["save_total_limit"],
        report_to=["wandb"] if use_wandb else "none",
        push_to_hub=bool(repo), hub_model_id=repo, hub_strategy="checkpoint",
        hub_private_repo=True,
        # without this, a save made while the previous upload is still running is not
        # pushed at all, e.g. the time-budget save that a new session resumes from
        hub_always_push=True,
        remove_unused_columns=False, dataloader_num_workers=0,
    )
    trainer = LoggingTrainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True,
                                             label_pad_token_id=IGNORE_INDEX),
        callbacks=callbacks,
    )
    nan_guard.trainer = trainer
    if sampler:
        sampler.trainer = trainer
    result = trainer.train(resume_from_checkpoint=checkpoint)
    return {"trainer": trainer, "train_metrics": result.metrics, "tokenizer": tokenizer, "labels": labels,
            "val_records": val_records, "stopped": budget.stopped, "repo": repo,
            "output_dir": output_dir, "steps": trainer.state.global_step,
            "max_steps": trainer.state.max_steps}


def main(argv: list[str] | None = None) -> int:
    cfg = load_config("train")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=cfg["base_model"])
    ap.add_argument("--limit-train", type=int, help="first N train clauses (a local check)")
    ap.add_argument("--max-steps", type=int, help="stop after N optimizer steps (a local check)")
    ap.add_argument("--output", default=cfg["run"]["output_dir"])
    ap.add_argument("--no-push", action="store_true", help="don't push checkpoints to the Hub")
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    ap.add_argument("--learning-rate", type=float, help="override training.learning_rate")
    ap.add_argument("--lora-r", type=int, help="override lora.r")
    ap.add_argument("--lora-alpha", type=int, help="override lora.alpha")
    ap.add_argument("--epochs", type=float, help="override training.epochs")
    args = ap.parse_args(argv)
    cfg = with_overrides(cfg, args.learning_rate, args.lora_r, args.lora_alpha, args.epochs)

    if not args.fresh and not args.max_steps and not args.limit_train:
        output_dir = resolve(args.output)
        repo = hub_repo(cfg["run"]["hub_repo"]) if not args.no_push else None
        done = training_done(output_dir, repo)
        if done:
            print(f"TRAINING ALREADY DONE ({done.get('finished_at')}, {done.get('steps')} steps, "
                  f"adapter at {done.get('adapter')}); --fresh retrains from scratch")
            return 0
    out = train(cfg, model_name=args.model, output=args.output, limit_train=args.limit_train,
                max_steps=args.max_steps, push=not args.no_push, fresh=args.fresh)
    trainer, repo = out["trainer"], out["repo"]
    if out["stopped"]:
        print(f"\nstopped at step {out['steps']}/{out['max_steps']} on the time "
              f"budget; checkpoint saved{' and pushed to ' + repo if repo else ''}. "
              "Run the same command again (a new session is fine) to resume.")
        return 0
    final = out["output_dir"] / "adapter"
    trainer.save_model(str(final))
    out["tokenizer"].save_pretrained(str(final))
    if not args.max_steps and not args.limit_train:     # a real run, not a local check
        from datetime import datetime, timezone
        record = {"finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "steps": out["steps"], "max_steps": out["max_steps"],
                  "adapter": repo or str(final), "base_model": args.model,
                  "lora": cfg["lora"], "training": cfg["training"],
                  "train_metrics": out["train_metrics"]}
        (out["output_dir"] / DONE_FILE).write_text(json.dumps(record, indent=2) + "\n")
    if repo:
        # uploads output_dir: the final adapter at the root, training_complete.json with it
        trainer.push_to_hub(commit_message="final adapter")
    print(f"\nTRAINING DONE: adapter in {final}" + (f" and at https://huggingface.co/{repo}" if repo else ""))
    print(f"next: python -m ledgar_ft.eval.hf_predict --adapter {repo or final} --set val")
    return 0


if __name__ == "__main__":
    sys.exit(main())
