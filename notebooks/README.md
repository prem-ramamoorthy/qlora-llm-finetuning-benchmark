# Kaggle notebook

Settings: **Accelerator → GPU T4 x2**, **Internet → on**. Secrets (Add-ons → Secrets,
switch each on for the notebook): `HF_TOKEN` (needed for training to push and resume),
`WANDB_API_KEY` (training curves), `OPENAI_API_KEY` (GPT-4o stage only), `GITHUB_TOKEN`
(only if the repo is private).

One cell pulls the latest code, installs, rebuilds the data if needed and runs the stages:

```python
import os
os.environ["STAGES"] = "data,smoke"   # see the list below
os.environ["EVAL_SET"] = "val"        # val | test | official_test (prediction stages)
os.environ["LIMIT"] = ""              # e.g. "50" for a quick check of a prediction stage
os.environ["ADAPTER"] = ""            # predict_ft: Hub repo id of the trained adapter
os.environ["SWEEP_ID"] = ""           # sweep: empty = new sweep; next sessions: the printed id

!wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
%run bootstrap.py
```

| STAGES | What | Time on T4 x2 (val) |
|---|---|---|
| `data` | rebuild + validate the splits (skipped when current) | ~5 min |
| `review` | write `data/review/label_review.csv` to review by hand | ~2 min |
| `freeze` | write `data/frozen.json` after the review | seconds |
| `smoke` | LoRA smoke test | ~5 min |
| `ollama` | qwen3:8b baseline (installs Ollama, pulls 5 GB) | ~15-30 min |
| `vllm` | same model in vLLM (installs vLLM in a virtualenv first) | ~15 min + install |
| `openai` | GPT-4o baseline (~$2 for val) | ~20 min |
| `encoder` | Legal-BERT classifier | ~20 min |
| `train` | full LoRA run, stops after 11 h, rerun resumes | 11 h + ~3 h |
| `sweep` | W&B sweep, 8 trials over lr / rank / epochs; runs those that fit | ~11 h per session, 2 sessions |
| `predict_base` | Qwen3-8B-Base, no adapter, on `EVAL_SET` | ~30 min |
| `predict_ft` | fine-tuned model on `EVAL_SET` | ~15 min |
| `evaluate` | score all runs: macro/micro-F1 with 95% intervals, per-class F1, confusion matrix → `reports/results.md` | seconds |
| `export` | adapter → merged fp16 (checked against the adapter) → GGUF Q4_K_M → Modelfile | ~1 h |
| `verify` | the GGUF in Ollama on 100 val clauses vs the transformers answers | ~10 min |
| `publish` | GGUF + Modelfile + model card + scored runs → HF Hub (private) | ~10 min |
| `production` | all of it: `data,train,predict_ft` (val, test)`,evaluate,export,verify,publish`; rerun until it prints `PRODUCTION DONE` | 2 sessions |

Day 3: `data,review` → review the sheet, commit it → `data,freeze` → commit
`data/frozen.json`, both sign (`python -m ledgar_ft.data.freeze --sign NAME`, local) →
`ollama,vllm,evaluate` on val.
Day 4: `openai,encoder,evaluate` on val; `train` as a background run.
Day 5: P1 `predict_base,predict_ft,openai,evaluate` on val (`ADAPTER` = first run's Hub
repo). P2 `sweep` as a background run (needs `WANDB_API_KEY`); the first session prints
`SWEEP_ID`, set it for the second session.

Results (predictions, scores, the review sheet) are zipped to
`/kaggle/working/ledgar_outputs.zip`: download it and commit `reports/runs/`,
`reports/results.md` and `data/review/`. Kaggle keeps nothing between sessions.

**Long runs (`train`):** use **Save Version → Save & Run All (Commit)** so the run doesn't
depend on the browser tab. It stops itself after 11 h with a checkpoint on the Hub; commit
again to resume. Each session uses ~11-12 of the ~30 weekly GPU hours.

Loop: edit locally → `git push` → re-run the cell.
