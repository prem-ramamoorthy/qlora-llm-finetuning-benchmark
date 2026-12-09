# Fine-tuning Qwen3-8B to label contract clauses

16-bit **LoRA** fine-tune of **Qwen3-8B-Base** (the pretrained model, before any chat or
instruction tuning) on **LEDGAR** (contract clause types). Training
runs on **Kaggle T4 x2**, with the model split across both GPUs. The code is written here,
pushed to GitHub and pulled into the Kaggle notebook. The fine-tuned model is served
locally with **Ollama**.

The question: how close does a fine-tuned 8B model get to a frontier model on a narrow,
high-traffic task, and what does the remaining gap cost?

Headline metric: **macro-F1** on a fixed held-out set of 1,500 clauses (each clause type
scored separately, then averaged, so rare types count as much as common ones).

## How the pieces fit

```
local (this repo)                 GitHub                Kaggle notebook (T4 x2)
write code, prep data  ── push ──> repo ── git clone ──> 16-bit LoRA → merge → GGUF
                                                              │
local Ollama  <── download Q4_K_M GGUF / pull from HF Hub ────┘
ollama create ledgar-qwen3:8b → evaluate against the baselines (step 2)
```

## Layout

```
configs/            data.yaml, train.yaml, sweep.yaml, eval.yaml
data/{raw,interim,processed}/    (git-ignored; processed files go to Kaggle as a Dataset)
src/ledgar_ft/
  prompts.py        the single prompt definition used by training AND inference
  data/             clean.py → split.py → format.py → validate.py (pipeline.py runs all four)
  train/tokenization.py  Qwen3 chat template + answer-only loss mask
  train/smoke_test.py    LoRA on 100 examples, a few steps, end to end
  train/lora.py     full training run (16-bit base split over 2 GPUs, logs to W&B)
  export/merge.py   adapter → merged fp16 weights
  eval/             ollama_client.py, metrics.py, evaluate.py, report.py
scripts/export_gguf.sh   merged → GGUF → quantize → Modelfile
notebooks/          kaggle_finetune.ipynb (thin driver: clone, install, run src/)
requirements-kaggle.txt  extra packages for the Kaggle image
ollama/             generated Modelfile
outputs/            adapters, merged weights, GGUFs (git-ignored)
reports/            results.md + per-run predictions
tests/
```

## Step by step

### 0. Setup
- Local: Python env (uv), `ollama serve`, `ollama pull qwen3:8b`.
- GitHub: push this repo (if private, add a GitHub token as a Kaggle Secret).
- Kaggle: notebook with **GPU T4 x2**, **Internet on**, and Secrets `HF_TOKEN`,
  `WANDB_API_KEY`.

### 1. Data (local)
```bash
uv sync
uv run python -m ledgar_ft.data.pipeline   # all four steps below; or `make data`
```
or step by step:
```bash
uv run python -m ledgar_ft.data.clean      # → data/interim/ + dedup_stats.json
uv run python -m ledgar_ft.data.split      # → data/processed/{train,val,test}.jsonl
uv run python -m ledgar_ft.data.format     # → data/processed/{train,val,test}_chat.jsonl
uv run python -m ledgar_ft.data.validate   # → data/processed/data_report.json, exit 1 on error
```
When new raw data arrives, drop it in `data/raw/` and rerun the pipeline: nothing is checked
by hand. A malformed raw row stops `clean` with its file and line number; a problem in the
processed data stops `validate`.
1. **clean**: exact duplicates (hash of normalized text; copies that disagree on the
   label are all dropped), near-duplicates (MinHash LSH, word 5-grams, Jaccard ≥ 0.9,
   one kept per group), val/test clauses that match the raw train split, and val clauses
   that match a test clause (test is frozen, so the copy leaves val). The LSH index is built
   0.1 below the threshold so pairs just above it aren't missed; every candidate is checked
   against 0.9. Counts per step go to `data/interim/dedup_stats.json`; label disagreements to
   `label_conflicts.jsonl`; a 5-per-label spot-check sheet to `label_review.csv`.
2. **split**: 10,000 train / 1,000 val / 1,500 test, stratified by label with a per-label
   floor so rare types are present. Freeze the test set.
3. **format**: chat JSONL (system = instruction + all 100 labels, user = clause,
   assistant = label only), built with `prompts.py`. Examples are ~510 tokens median,
   ~1,010 at p99, so `max_seq_length` is 1024 (only the clause is ever cut).
4. **validate**: re-checks everything the later stages rely on and fails the run on an
   error: fields and labels, chat records equal to what `prompts.py` builds, Qwen control
   text inside a clause, exact or near (Jaccard ≥ 0.9) duplicates within or across sets,
   and, when `transformers` is installed, the chat template, label tokenization, and that
   every row fits `max_seq_length` with its answer intact. Warnings (pipeline goes on):
   similar clauses across sets at Jaccard 0.8–0.9, labels missing or under their floor,
   odd characters, very short clauses, too many truncated rows. Everything, including
   similar clauses whose labels disagree, goes to `data/processed/data_report.json`.

`data/raw/` is committed, so Kaggle rebuilds `data/processed/` itself (same seed, same output).

### 1b. Smoke test (Kaggle first, before any real run)
One notebook cell pulls the latest code from GitHub, installs, rebuilds the data from
`data/raw/` and runs the smoke test (see `notebooks/README.md`):
```python
!wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
%run bootstrap.py
```
LoRA on 100 examples for 20 steps with the real model on both GPUs: checks the template,
the loss mask, finite loss, that optimizer steps were applied and the adapter changed,
generation and adapter saving. It runs only on data that passed `validate`
(`data/processed/data_report.json` says ok and is newer than the chat files). The
bootstrap reruns the data stage when that report is missing or failed, or when a commit
changed the data code. Locally (CPU) the same script runs with a small model of the same
family: `--model Qwen/Qwen3-0.6B-Base`.

### 2. Baselines (local, Ollama)
A base model doesn't follow instructions, so zero-shot on Qwen3-8B-Base would mostly
measure formatting failures. Two baselines instead:

1. **Off-the-shelf alternative:** `qwen3:8b` (the instruct release), zero-shot with the
   label list in the prompt, `think: false`. This is what you'd use without fine-tuning.
2. **Untuned starting point (optional):** Qwen3-8B-Base, few-shot (a handful of labelled
   clauses in the prompt), from a GGUF you convert yourself with llama.cpp.

Both: temperature 0, output constrained to the label set with an Ollama JSON schema.
Smoke-test on 50 clauses, then run the full 1,500.

### 3. Fine-tune (Kaggle, T4 x2)
Notebook cells only drive the repo: `git clone` → `pip install -r requirements-kaggle.txt`
→ `python -m ledgar_ft.train.lora`.

| Setting | Value |
|---|---|
| Base | `Qwen/Qwen3-8B-Base`, `torch_dtype=float16` (no quantization) |
| Placement | `device_map="auto"`, `max_memory={0: "13GiB", 1: "13GiB"}` (one process) |
| LoRA | rank 64, alpha 128, dropout 0.05, all linear layers; adapter weights in fp32 |
| Precision | `fp16=True` (T4 has no bf16) |
| Memory | gradient checkpointing, batch 1–2, gradient accumulation 8–16 |
| Loss | answer tokens + `<|im_end|>` only; Qwen3 ChatML template, `enable_thinking=False` |
| Selection | best run by **val** macro-F1, never test |

Push the adapter to the HF Hub at every checkpoint (Kaggle storage does not survive the
session).

### 4. Export (Kaggle, then local)
On Kaggle: merge the adapter into the fp16 base (exact, since training used the same fp16
weights), convert to GGUF with llama.cpp, quantize to Q4_K_M (~5 GB). Locally: download
the GGUF, generate the Modelfile, `ollama create ledgar-qwen3:8b`. The Modelfile's
`TEMPLATE` must render the same ChatML text as training, including the empty
`<think>\n\n</think>\n\n` after the assistant header, with `PARAMETER stop "<|im_end|>"`.

### 5. Evaluate (local, Ollama)
Same 1,500 clauses, same client settings, base vs fine-tuned. Optional GPT-4o run as the
upper bound.

### 6. Report and publish
`reports/results.md`: macro-F1, median/p95 latency, tokens/s, cost per 1,000 requests,
and the clause types with the biggest gaps. Adapter + GGUF on the HF Hub with a model card.

### 7. Next
- Per-class error analysis: if the loss sits in a few look-alike types, add data for them.
- Route low-confidence predictions to the frontier model.

## Kaggle constraints (16-bit on T4 x2)

- **One process, not DDP.** The fp16 model is ~16.4 GB, so it can't be copied to each
  GPU. Run plain `python`, not `accelerate launch` / `torchrun`; `device_map="auto"` puts
  half the layers on each GPU. Only one GPU computes at a time, so expect it to be slower
  than single-GPU QLoRA.
- **Tight memory.** ~8 GB of weights per GPU leaves ~7 GB for activations, adapter and
  optimizer. Start at batch 1 and a short `max_seq_length`, then grow.
- **fp16 overflow.** Qwen was trained in bf16; in fp16 the loss can turn to NaN. Watch the
  first ~100 steps. Fixes: lower the learning rate, keep the adapter in fp32, or fall back
  to 4-bit QLoRA (same code path, one config switch).
- **12 h per session, ~30 GPU h per week.** Measure speed on 50 steps first. Checkpoint
  every few hundred steps and push to the Hub so a cut-off run can resume. Tune rank and
  learning rate on a 2k subset, then do one or two full runs.
- **Disk.** The merged fp16 model (~16 GB) plus the f16 GGUF (~16 GB) won't fit the
  `/kaggle/working` output limit. Write intermediates to a temporary folder and save only
  the adapter and the Q4_K_M GGUF.
- **Pin versions** in `requirements-kaggle.txt` (`transformers>=4.56` for Qwen3 and `dtype=`); install
  only what the Kaggle image lacks.

## Base-model specifics (Qwen3-8B-Base)

- **No thinking mode, no chat habits.** The base model only continues text; LoRA teaches
  it the task and the answer format.
- **ChatML on a base model.** We use Qwen3's chat template (it ships with the Base
  tokenizer). The `<|im_start|>`/`<|im_end|>` embeddings got their real tuning in the
  instruct release; LoRA on all linear layers usually learns to use them anyway. Check
  after the first real run that generations end with `<|im_end|>`; if they don't,
  train those two embedding rows too (PEFT `trainable_token_indices`).
- **Teach it to stop.** `<|im_end|>` is in the loss for every example. Labels are built
  in `tokenization.py`, not by masking pad tokens: Qwen3 pads with `<|endoftext|>`, and
  id-based masking could hide stop tokens.
- **Expect a slower start.** The base model needs a few hundred steps to lock onto the
  format; judge runs on val macro-F1 after that, not on early loss.

## Gotchas

- **Same prompt everywhere.** Change wording only in `prompts.py`; the Ollama Modelfile
  template and the eval client must render the exact training format.
- **Fair comparison.** Base and fine-tuned at the same quantization (Q4_K_M), same test
  set, same constrained decoding.
- **Local speed.** This laptop (AMD RX 6500M 4 GB, 14 GB RAM) runs the 8B model mostly on
  CPU, so the base run with its 100-label prompt will be slow. If that blocks you, run the
  test-set eval on Kaggle too and keep Ollama for serving. Report latencies with the
  hardware they ran on.
