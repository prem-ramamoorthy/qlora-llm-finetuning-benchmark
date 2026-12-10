"""W&B sweep over learning rate, LoRA rank and epochs (configs/sweep.yaml), on Kaggle.

    python -m ledgar_ft.train.sweep agent --sweep-id new        # create the sweep, run trials
    python -m ledgar_ft.train.sweep agent --sweep-id ENTITY/PROJECT/ID   # next session
    python -m ledgar_ft.train.sweep status --sweep-id ENTITY/PROJECT/ID  # trials by score
    python -m ledgar_ft.train.sweep trial --trial lr1e-04_r16_ep2        # one trial (W&B agent)

The sweep is a W&B grid over `trial`, one value per row of `trials` in sweep.yaml, so
every chosen combination runs exactly once. `agent` runs trials one at a time
(`wandb agent --count 1`, each trial in its own process so GPU memory is freed) while the
next one fits in the session: Kaggle stops at 12 h, and a trial cut off half-way gives no
score. Rerun the stage in new sessions with the printed sweep id until all are done.

A trial: train.lora.train() with the trial's learning rate, rank (alpha = alpha_ratio x
rank) and epochs on the first `train_examples` train clauses, no checkpoints; then the
val loss and greedy predictions on the first `val_examples` val clauses (label
constraint as fallback, like predict_ft). Logged to W&B: sweep/val_macro_f1 (what the
sweep maximizes), micro-F1, accuracy, the invalid-answer rate without the constraint,
val loss and seconds per step. Also written to reports/sweep/<sweep id>/<trial>.json,
with the predictions next to it.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from ledgar_ft.config import load_config, resolve

METRIC = "sweep/val_macro_f1"


# ---------------------------------------------------------------- trials

def trial_name(t: dict) -> str:
    return f"lr{t['learning_rate']:.0e}_r{t['r']}_ep{t['epochs']}"


def trials(cfg: dict) -> dict[str, dict]:
    out = {trial_name(t): t for t in cfg["trials"]}
    if len(out) != len(cfg["trials"]):
        raise ValueError("configs/sweep.yaml: two trials have the same settings")
    return out


def wandb_spec(cfg: dict) -> dict:
    """The W&B sweep: a grid over the trial names, each run launched as `trial`."""
    return {
        "name": "lr-rank-epochs",
        "method": "grid",
        "metric": {"name": METRIC, "goal": "maximize"},
        "parameters": {"trial": {"values": list(trials(cfg))}},
        "command": ["${env}", "${interpreter}", "-m", "ledgar_ft.train.sweep", "trial", "${args}"],
    }


def estimate_hours(t: dict, cfg: dict, seconds_per_step: float) -> float:
    tcfg = load_config("train")["training"]
    per_step = tcfg["per_device_batch_size"] * tcfg["gradient_accumulation_steps"]
    steps = -(-cfg["train_examples"] // per_step) * t["epochs"]
    return (steps * seconds_per_step) / 3600 + cfg["score_minutes"] / 60


def next_trial(names: list[str], started: set[str]) -> str | None:
    """The grid runs the values in order; the first one not started yet is next."""
    return next((n for n in names if n not in started), None)


def session_deadline(cfg: dict) -> float:
    """SESSION_START (set by the Kaggle bootstrap) + session_hours; else from now."""
    start = float(os.environ.get("SESSION_START") or time.time())
    return start + cfg["session_hours"] * 3600


def results_dir(sweep_id: str | None):
    d = resolve("reports/sweep") / (sweep_id.split("/")[-1] if sweep_id else "local")
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_trial(name: str) -> int:
    import torch
    import wandb

    from ledgar_ft.eval.hf_predict import predict
    from ledgar_ft.eval.metrics import bootstrap_ci, scores
    from ledgar_ft.train.lora import train, with_overrides

    cfg = load_config("sweep")
    t = trials(cfg)[name]
    tcfg = with_overrides(load_config("train"), learning_rate=t["learning_rate"], r=t["r"],
                          alpha=t["r"] * cfg["alpha_ratio"], epochs=t["epochs"])
    os.environ.setdefault("WANDB_PROJECT", cfg["project"])
    run = wandb.init(project=cfg["project"], name=name, group="sweep",
                     config={"trial": name, "learning_rate": t["learning_rate"],
                             "lora_r": t["r"], "lora_alpha": tcfg["lora"]["alpha"],
                             "epochs": t["epochs"], "train_examples": cfg["train_examples"],
                             "val_examples": cfg["val_examples"]})
    hours_left = (session_deadline(cfg) - time.time()) / 3600 - cfg["score_minutes"] / 60
    if hours_left <= 0:
        print(f"{name}: no time left in this session")
        wandb.finish(exit_code=1)
        return 1

    out = train(tcfg, model_name=tcfg["base_model"], output=f"outputs/sweep/{name}",
                limit_train=cfg["train_examples"], push=False, fresh=True,
                checkpoints=False, samples=False, periodic_eval=False,
                time_budget_hours=hours_left)
    if out["stopped"]:
        print(f"{name}: stopped by the session limit after {out['steps']}/{out['max_steps']} "
              "steps; no score. It is marked failed in W&B.")
        wandb.finish(exit_code=1)
        return 1
    trainer, tokenizer, labels = out["trainer"], out["tokenizer"], out["labels"]
    train_s = out["train_metrics"].get("train_runtime", 0.0)
    eval_loss = trainer.evaluate()["eval_loss"]

    trainer.optimizer = trainer.lr_scheduler = None      # free memory for generation
    torch.cuda.empty_cache()
    records = out["val_records"][: cfg["val_examples"]]
    t0 = time.time()
    rows = predict(trainer.model, tokenizer, records, labels, cfg["batch_size"],
                   load_config("eval")["max_new_tokens"], "fallback")
    gold, pred = [r["gold"] for r in rows], [r["predicted"] for r in rows]
    s, ci = scores(gold, pred), bootstrap_ci(gold, pred)
    result = {
        "trial": name, **t, "lora_alpha": tcfg["lora"]["alpha"],
        "train_examples": cfg["train_examples"], "val_examples": len(rows),
        "val_macro_f1": s["macro_f1"], "val_macro_f1_ci": ci["macro_f1"],
        "val_micro_f1": s["micro_f1"], "val_accuracy": s["accuracy"],
        "invalid_without_constraint": sum(r["unconstrained_valid"] is False for r in rows) / len(rows),
        "val_loss": eval_loss, "steps": out["steps"],
        "seconds_per_step": train_s / max(out["steps"], 1),
        "train_hours": train_s / 3600, "score_minutes": (time.time() - t0) / 60,
        "wandb_run": run.url if run else None,
    }
    wandb.log({f"sweep/{k}": result[k] for k in
               ("val_macro_f1", "val_micro_f1", "val_accuracy", "invalid_without_constraint",
                "val_loss", "seconds_per_step", "train_hours")})
    sweep_id = os.environ.get("WANDB_SWEEP_ID")
    d = results_dir(f"{run.entity}/{run.project}/{sweep_id}" if sweep_id and run else None)
    (d / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(d / f"{name}.predictions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{name}: val macro-F1 {s['macro_f1']:.3f} [{ci['macro_f1'][0]:.3f}-"
          f"{ci['macro_f1'][1]:.3f}], accuracy {s['accuracy']:.3f}, invalid without "
          f"constraint {result['invalid_without_constraint']:.0%}, val loss {eval_loss:.3f}, "
          f"{result['seconds_per_step']:.1f} s/step")
    wandb.finish()
    return 0


# ---------------------------------------------------------------- agent and status

def started_trials(api, sweep_path: str) -> dict[str, str]:
    """trial name -> W&B state, for the runs the sweep has launched so far."""
    return {r.config.get("trial"): r.state for r in api.sweep(sweep_path).runs
            if r.config.get("trial")}


def create(cfg: dict) -> str:
    import wandb
    sweep_id = wandb.sweep(wandb_spec(cfg), project=cfg["project"])
    path = f"{wandb.Api().default_entity}/{cfg['project']}/{sweep_id}"
    (results_dir(path) / "sweep_id.txt").write_text(path + "\n")
    print(f"\ncreated sweep {path}\nNEXT SESSIONS: set SWEEP_ID={path}\n", flush=True)
    return path


def agent(sweep_path: str, count: int) -> int:
    import wandb
    cfg = load_config("sweep")
    if sweep_path == "new":
        sweep_path = create(cfg)
    api, names = wandb.Api(), list(trials(cfg))
    deadline = session_deadline(cfg)
    speed = cfg["seconds_per_step"]
    for _ in range(count):
        started = started_trials(api, sweep_path)
        name = next_trial(names, set(started))
        if name is None:
            print("all trials have been launched; status:")
            break
        need = estimate_hours(trials(cfg)[name], cfg, speed)
        left = (deadline - time.time()) / 3600
        if need > left:
            print(f"next trial {name} needs ~{need:.1f} h, {left:.1f} h left in this session: "
                  f"stopping. Rerun the stage in a new session with SWEEP_ID={sweep_path}")
            break
        print(f"\n=== trial {name} (~{need:.1f} h; {left:.1f} h left in this session)", flush=True)
        subprocess.run([sys.executable, "-m", "wandb", "agent", "--count", "1", sweep_path],
                       check=False)
        done = results_dir(sweep_path) / f"{name}.json"
        if done.exists():                          # measured speed for the next estimate
            speed = json.loads(done.read_text())["seconds_per_step"] or speed
        api = wandb.Api()                          # fresh cache of the sweep's runs
    status(sweep_path)
    return 0


def status(sweep_path: str) -> int:
    import wandb
    cfg = load_config("sweep")
    runs = {r.config.get("trial"): r for r in wandb.Api().sweep(sweep_path).runs}
    rows = []
    for name in trials(cfg):
        r = runs.get(name)
        score = r.summary.get(METRIC) if r else None
        rows.append((score if score is not None else -1, name, r.state if r else "not started",
                     r.summary.get("sweep/val_accuracy") if r else None))
    print(f"\n{sweep_path}: {sum(1 for x in rows if x[0] >= 0)}/{len(rows)} trials scored")
    print("| trial | state | val macro-F1 | val accuracy |\n|---|---|---:|---:|")
    for score, name, state, acc in sorted(rows, reverse=True):
        print(f"| {name} | {state} | {score:.3f} | {acc:.3f} |" if score >= 0 else
              f"| {name} | {state} | – | – |")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("agent", help="create (--sweep-id new) or continue the sweep")
    a.add_argument("--sweep-id", required=True, help='"new" or ENTITY/PROJECT/ID')
    a.add_argument("--count", type=int, default=99, help="at most this many trials now")
    st = sub.add_parser("status")
    st.add_argument("--sweep-id", required=True)
    tr = sub.add_parser("trial", help="one trial (launched by the W&B agent)")
    tr.add_argument("--trial", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "trial":
        return run_trial(args.trial)
    if not os.environ.get("WANDB_API_KEY") and not os.environ.get("WANDB_MODE") == "offline":
        sys.exit("the sweep needs W&B: set the Kaggle Secret WANDB_API_KEY")
    return agent(args.sweep_id, args.count) if args.cmd == "agent" else status(args.sweep_id)


if __name__ == "__main__":
    sys.exit(main())
