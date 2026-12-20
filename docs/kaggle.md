# Running on Kaggle

All GPU work runs on a free Kaggle notebook with **2 x T4** (16 GB each). A single cell
downloads [`scripts/kaggle_bootstrap.py`](../scripts/kaggle_bootstrap.py) from GitHub
`main`. That script pulls the latest code, installs it, rebuilds the data when needed and
runs the stages you name. Kaggle only sees what is pushed to `main`, so push before you
run.

## Notebook settings

- **Accelerator:** GPU T4 x2. Leave it off for the CPU-only stages (`evaluate`,
  `publish_cards`) so they don't use GPU quota.
- **Internet:** on.
- **Add-ons → Secrets** (switch each one on for the notebook):

| Secret | Needed for |
|---|---|
| `HF_TOKEN` | a **write** token: training checkpoints (resume), `publish`, `publish_cards` |
| `WANDB_API_KEY` | optional: training curves; required by `sweep` |
| `OPENAI_API_KEY` | only the `openai` baseline |
| `GITHUB_TOKEN` | only if you fork the repo and make it private |

## The cell

```python
import os
os.environ["STAGES"] = "production"   # comma-separated, run in this order; see the table below
os.environ["EVAL_SET"] = "test"        # val | test | official_test (prediction stages)
os.environ["LIMIT"] = ""               # e.g. "50" for a quick check of a prediction stage
os.environ["ADAPTER"] = ""             # predict_ft: Hub repo of the adapter ("" = this pipeline's own)
os.environ["HUB_PUBLIC"] = "0"         # 1 = publish / publish_cards make the Hub repos public
!wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
%run bootstrap.py
```

For anything longer than a few minutes, use **Save Version → Save & Run All (Commit)** so
the run keeps going after you close the browser tab.

## Recipes

| Goal | `STAGES` | Time on T4 x2 |
|---|---|---|
| Train, score, export and publish the model | `production`, run twice (see below) | ~11 h + ~6.5 h |
| Baselines on the test set | `data,predict_base,encoder,ollama,evaluate` with `EVAL_SET=test` | ~1.5–2 h |
| Refresh the model cards after new runs, and make the repos public | `publish_cards` with `HUB_PUBLIC=1` | ~2 min, CPU |
| Re-score saved runs | `evaluate` | seconds, CPU |

**Production** needs two sessions, because training takes about 14 hours and a Kaggle
session stops at 12:

1. The first session builds the data, then trains until its time budget runs out. Each
   checkpoint is pushed to `<your HF user>/ledgar-qwen3-8b-lora`. The session ends with
   `PRODUCTION PAUSED`.
2. The second session resumes training from the Hub checkpoint and finishes it. It then
   scores val and test, merges the adapter, converts the model to GGUF Q4_K_M, checks it
   in Ollama and publishes it to `<your HF user>/ledgar-qwen3-8b-gguf`. It ends with
   `PRODUCTION DONE`.

Every step skips work that is already done, so a rerun only does what is left.

## All stages

| Stage | What it does | GPU | Time |
|---|---|:---:|---|
| `data` | clean → split → format → validate (skipped when the built data is current) | | ~5 min |
| `review` | write `data/review/label_review.csv` for a manual label review | | ~2 min |
| `freeze` | write `data/frozen.json` (hashes of the splits) after the review | | seconds |
| `smoke` | LoRA on 100 clauses for 20 steps, end to end | ✓ | ~5 min |
| `train` | the full LoRA run; stops after 11 h, a rerun resumes | ✓ | ~14 h total |
| `sweep` | W&B sweep, 8 trials over learning rate / rank / epochs | ✓ | 2 × ~11 h |
| `predict_ft` | fine-tuned model on `EVAL_SET` | ✓ | ~15–20 min |
| `predict_base` | Qwen3-8B-Base without the adapter, same prompt and decoding | ✓ | ~45 min (test) |
| `ollama` | `qwen3:8b` (instruct) zero-shot in Ollama | ✓ | ~30 min (test) |
| `encoder` | Legal-BERT classifier trained on the same 10,000 clauses | ✓ | ~20 min |
| `vllm` | `Qwen/Qwen3-8B` fp16 in vLLM | ✓ | ~15 min + install |
| `openai` | GPT-4o zero-shot (paid API) | | ~20 min |
| `evaluate` | score every run → `reports/results.md` | | seconds |
| `export` | adapter → merged fp16 (checked) → GGUF Q4_K_M → Modelfile | ✓ | ~1 h |
| `verify` | the GGUF in Ollama on 100 val clauses against the fp16 answers | ✓ | ~10 min |
| `publish` | GGUF + Modelfile + model cards + scored runs → Hugging Face Hub | | ~10 min |
| `publish_cards` | model cards + results + scored runs only (no GGUF needed) | | ~2 min |
| `production` | `data, train, predict_ft (val, test), evaluate, export, verify, publish` | ✓ | 2 sessions |

## After every run

Download `/kaggle/working/ledgar_outputs.zip` from the **Output** panel before the session
ends. It holds the predictions, scores and model card. Kaggle keeps nothing between
sessions, so unzip it into the repo and commit `reports/`.

## When something goes wrong

- **One baseline fails.** The cell prints the error and carries on with the next stages,
  so `evaluate` and the zip still cover everything that finished. The last line names the
  stages that failed.
- **CUDA out of memory right at the start of a stage.** Another process is holding GPU
  memory. Before every stage that loads a model with PyTorch, the bootstrap unloads Ollama
  (which keeps a model on the GPU for 30 minutes) and warns about any other process using
  GPU memory. If the warning shows up, restart the session.
- **The output stops updating.** Kaggle's live view often freezes during long runs while
  the job keeps going. Reload the page and check the timestamp of `ledgar_outputs.zip`;
  it is rewritten after every stage.
- **Out of GPU quota.** About 30 GPU hours a week. A full production run uses ~17.5 of
  them, the baselines ~2.
