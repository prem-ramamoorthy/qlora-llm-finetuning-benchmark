# Running on Kaggle

Everything runs from one notebook cell. The cell downloads `scripts/kaggle_bootstrap.py`
from GitHub `main`, which pulls the latest code, installs it, rebuilds the data if needed
and runs the stages you pick. Push your changes to GitHub before running: Kaggle only sees
what is on `main`.

## Notebook settings

- **Accelerator:** GPU T4 x2
- **Internet:** on
- **Add-ons → Secrets** (switch each on for this notebook):
  - `HF_TOKEN`: model downloads and pushing training checkpoints
  - `WANDB_API_KEY`: training curves; needed by `sweep`
  - `OPENAI_API_KEY`: only for the `openai` stage
  - `GITHUB_TOKEN`: only if the repo is private

## Production: the whole pipeline in one cell

Train, score, export and publish the fine-tuned model. Nothing to edit:

```python
# ===== LEDGAR fine-tuning: production run (Kaggle, GPU T4 x2, Internet on) =====
# Secrets (Add-ons -> Secrets, switched on for this notebook): HF_TOKEN (write), WANDB_API_KEY (optional)
import os
os.environ["STAGES"] = "production"
!wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
%run bootstrap.py
```

Run it with **Save Version -> Save & Run All (Commit)**, twice:

1. Session 1 (~11 h): data, then training until the session's time budget. The
   checkpoint is pushed to `<your HF user>/ledgar-qwen3-8b-lora`. Ends with
   `PRODUCTION PAUSED`.
2. Session 2 (~5 h): training resumes from the Hub and finishes, then the fine-tuned model
   is scored on val and test, merged, converted to GGUF Q4_K_M, checked in Ollama, and
   published to `<your HF user>/ledgar-qwen3-8b-gguf` (private). Ends with
   `PRODUCTION DONE`.

If a session ends with `PRODUCTION PAUSED`, run it again: finished steps are skipped.
Results: `reports/results.md` and `reports/model_card.md` in `ledgar_outputs.zip`, and the
Hub repo (GGUF, Modelfile, model card, every scored run).

## The cell for single stages

```python
# ===== LEDGAR fine-tuning: Kaggle runner =====
# Settings -> Accelerator: GPU T4 x2, Internet: on
# Add-ons -> Secrets (switch on for this notebook): HF_TOKEN, WANDB_API_KEY, OPENAI_API_KEY
import os

# ---- pick ONE line for this session ----
os.environ["STAGES"] = "data,predict_base,predict_ft,openai,evaluate"  # P1: base vs fine-tuned vs GPT-4o on val (~1-2 h)
# os.environ["STAGES"] = "data,sweep"                                 # P2: W&B sweep (~11 h; use Save & Run All)
# os.environ["STAGES"] = "data,evaluate"                              # only re-score existing runs

os.environ["EVAL_SET"] = "val"   # val | test | official_test
os.environ["LIMIT"] = ""         # e.g. "50" for a quick check first, "" for the full set
os.environ["ADAPTER"] = ""       # predict_ft: Hub repo of the first fine-tuned run, e.g. "your-hf-user/ledgar-qwen3-8b-lora"
os.environ["SWEEP_ID"] = ""      # sweep: "" in the first session; then paste the id it prints (ENTITY/PROJECT/ID)
os.environ["SWEEP_COUNT"] = ""   # sweep: "" = as many trials as fit in the session
os.environ["FORCE_DATA"] = "0"   # 1 = rebuild the data even if it is current

!wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
%run bootstrap.py
```

## Person 1: scoring on validation

1. Keep the first `STAGES` line.
2. Set `ADAPTER` to the Hub repo of the first fine-tuned run (`predict_ft` needs it).
   `openai` needs the `OPENAI_API_KEY` secret.
3. For a quick check, run once with `LIMIT = "50"`, then again with `LIMIT = ""`.

`evaluate` writes `reports/results.md`: macro-F1 and micro-F1 with 95% bootstrap
intervals, and the most confused label pairs per run. Each run folder also gets
`per_class.csv` and `confusion.csv`.

## Person 2: the sweep

1. Switch to the `sweep` line.
2. Use **Save Version → Save & Run All (Commit)** so the run doesn't depend on the
   browser tab. A session takes about 11 h.
3. **First session:** leave `SWEEP_ID` empty. The output prints
   `NEXT SESSIONS: set SWEEP_ID=...`.
4. **Next session:** paste that id into `SWEEP_ID` and run again, until all 8 trials are done.
5. Put the best trial's learning rate, rank, alpha and epochs into `configs/train.yaml`
   for the full training run.

The stage only starts a trial that can finish before Kaggle's 12 h limit. Trials and their
scores are in W&B (project `ledgar-ft`) and in `reports/sweep/<sweep id>/`.

## After every run

Download `/kaggle/working/ledgar_outputs.zip` from the Output panel. It holds the
predictions, scores and sweep results. Kaggle keeps nothing between sessions, so commit
what you need to the repo.

Both stage groups need the GPUs: run them in separate sessions, not at the same time.

The full list of stages is in [notebooks/README.md](notebooks/README.md).
