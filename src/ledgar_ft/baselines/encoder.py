"""Encoder baseline: fine-tune Legal-BERT (or DeBERTa-v3) as a 100-way classifier.

    python -m ledgar_ft.baselines.encoder                 # train, keep the best epoch, predict val
    python -m ledgar_ft.baselines.encoder --sets val,test

Settings in configs/encoder.yaml. Same frozen splits as the LLMs: trains on
data/processed/train.jsonl (10,000 clauses), picks the epoch with the best val macro-F1,
then writes predictions in the shared format to reports/runs/encoder-<model>-<set>/
(confidence = softmax probability of the predicted class). The input is the clause only,
cut at max_length tokens. This is the classic LexGLUE setup, and the cheap model to beat.

One GPU is plenty (T4: a few minutes per epoch); on CPU only for a tiny local check.
"""
import argparse
import inspect
import math
import sys
import time

import numpy as np
import torch
from torch.utils.data import SequentialSampler
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from ledgar_ft.config import load_config, resolve
from ledgar_ft.data import freeze
from ledgar_ft.data.validate import report_problem
from ledgar_ft.eval.metrics import scores
from ledgar_ft.eval.predict import Run, print_summary, slug
from ledgar_ft.io import read_jsonl
from ledgar_ft.labels import load_labels


def length_grouping() -> dict:
    """Batch clauses of similar length together (less padding, faster epochs). The
    argument was renamed in transformers 5: group_by_length=True became
    train_sampling_strategy="group_by_length". Pass whichever this version has."""
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "train_sampling_strategy" in params:
        return {"train_sampling_strategy": "group_by_length"}
    if "group_by_length" in params:
        return {"group_by_length": True}
    return {}


class OrderedEvalTrainer(Trainer):
    """Evaluation and prediction in dataset order. In transformers 5 the length grouping
    also reorders the eval/predict batches, so trainer.predict() returns rows in a
    different order than the clauses: zipped back onto the clauses, every prediction
    landed on the wrong clause (the val score during training was fine, test 1.3%)."""

    def _get_eval_sampler(self, eval_dataset, *args, **kwargs):
        return SequentialSampler(eval_dataset)


def training_args(cfg: dict, output_dir, epochs: float, warmup_steps: int) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(output_dir), seed=cfg["seed"], num_train_epochs=epochs,
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=64,
        learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear", fp16=torch.cuda.is_available(),
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        logging_steps=50, report_to="none", **length_grouping())


def main(argv: list[str] | None = None) -> int:
    cfg = load_config("encoder")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=cfg["model"])
    ap.add_argument("--sets", default="val", help="comma-separated: val, test, official_test")
    ap.add_argument("--epochs", type=float, default=cfg["epochs"])
    ap.add_argument("--limit", type=int, help="first N clauses of each set (a local check)")
    ap.add_argument("--output", default=cfg["output_dir"])
    args = ap.parse_args(argv)

    processed = resolve(load_config("data")["processed_dir"])
    problem = report_problem(processed, [processed / "train_chat.jsonl"])
    if problem or freeze.check():
        sys.exit(f"ENCODER STOPPED: {problem or 'data differs from data/frozen.json'}")
    labels = load_labels(processed / "labels.json")
    index = {label: i for i, label in enumerate(labels)}
    sets = {name: read_jsonl(processed / f"{name}.jsonl")[: args.limit]
            for name in ["train", "val", *args.sets.split(",")]}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    def encode(rows):
        enc = tokenizer([r["text"] for r in rows], truncation=True, max_length=cfg["max_length"])
        return [{"input_ids": ids, "attention_mask": am, "labels": index[r["label_name"]]}
                for ids, am, r in zip(enc["input_ids"], enc["attention_mask"], rows)]
    data = {name: encode(rows) for name, rows in sets.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, id2label=dict(enumerate(labels)), label2id=index)  # sets num_labels (100)

    def compute_metrics(p):
        pred = p.predictions.argmax(-1)
        s = scores([labels[i] for i in p.label_ids], [labels[i] for i in pred])
        return {"macro_f1": s["macro_f1"], "accuracy": s["accuracy"]}

    output_dir = resolve(args.output) / slug(args.model)
    per_step = cfg["batch_size"] * max(1, torch.cuda.device_count())
    warmup_steps = round(cfg["warmup_ratio"] * math.ceil(len(data["train"]) / per_step) * args.epochs)
    trainer = OrderedEvalTrainer(
        model=model,
        args=training_args(cfg, output_dir, args.epochs, warmup_steps),
        train_dataset=data["train"], eval_dataset=data["val"],
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics,
    )
    trainer.train()
    best = trainer.state.best_metric
    print(f"best val macro-F1 {best:.4f} ({trainer.state.best_model_checkpoint})")
    trainer.save_model(str(output_dir / "best"))

    for name in args.sets.split(","):
        rows = sets[name]
        t = time.time()
        out = trainer.predict(data[name])
        per_request = (time.time() - t) / len(rows)
        gold = np.array([d["labels"] for d in data[name]])
        if out.label_ids is None or not np.array_equal(np.asarray(out.label_ids), gold):
            sys.exit(f"ENCODER STOPPED: predictions for {name} are not in clause order "
                     "(their gold labels don't line up with the clauses); nothing written")
        probs = torch.softmax(torch.tensor(out.predictions, dtype=torch.float32), -1).numpy()
        pred = probs.argmax(-1)
        run = Run(f"encoder-{slug(args.model)}-{name}"
                  + (f"-first{args.limit}" if args.limit else ""),
                  {"backend": "encoder", "model": args.model, "set": name, "mode": "classifier",
                   "best_val_macro_f1": best, "max_length": cfg["max_length"]})
        run.path.unlink(missing_ok=True)          # a retrained model replaces old predictions
        run.done = set()
        run.write([{"id": r["id"], "gold": r["label_name"], "predicted": labels[int(p)],
                    "confidence": float(np.max(pr)), "unconstrained_valid": None,
                    "constrained": False, "raw": labels[int(p)],
                    "latency_s": round(per_request, 4), "input_tokens": len(d["input_ids"]),
                    "output_tokens": None, "cached_input_tokens": None}
                   for r, p, pr, d in zip(rows, pred, probs, data[name])])
        print_summary(run.finish({"throughput_per_s": round(len(rows) / (time.time() - t), 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
