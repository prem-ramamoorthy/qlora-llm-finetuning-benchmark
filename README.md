# Fine-tuning Qwen3-8B to label contract clauses

QLoRA fine-tune of **Qwen3-8B** on **LEDGAR** (contract clause types), served with
**Ollama** as `qwen3:8b`. The question: how close does a fine-tuned 8B model get to a
frontier model on a narrow, high-traffic task, and what does the remaining gap cost?

Headline metric: **macro-F1** on a fixed held-out set of 1,500 clauses (each clause type
scored separately, then averaged, so rare types count as much as common ones).

## How the pieces fit

Ollama serves models; it does not train them. So the loop is:

```
HF Qwen/Qwen3-8B ──QLoRA (cloud GPU)──> LoRA adapter ──merge──> full weights
     ──llama.cpp──> GGUF Q4_K_M ──ollama create──> ledgar-qwen3:8b
```

The base `qwen3:8b` and the fine-tuned `ledgar-qwen3:8b` are both evaluated through the
same Ollama API, at the same quantization (Q4_K_M), with the same constrained output.

## Layout

```
configs/            data.yaml, train.yaml, sweep.yaml, eval.yaml
data/{raw,interim,processed}/    (git-ignored)
src/ledgar_ft/
  prompts.py        the single prompt definition used by training AND inference
  data/             download.py → clean.py → split.py → format.py
  train/qlora.py    PEFT + TRL + bitsandbytes, logs to W&B
  export/merge.py   adapter → merged weights
  eval/             ollama_client.py, metrics.py, evaluate.py, report.py
scripts/export_gguf.sh   merged → GGUF → quantize → ollama create
ollama/             generated Modelfile
outputs/            adapters, merged weights, GGUFs (git-ignored)
reports/            results.md + per-run predictions
tests/
```

## Step by step

### 0. Setup
```bash
cp .env.example .env          # fill in HF_TOKEN, WANDB_API_KEY
make setup                    # uv sync
make ollama                   # ollama serve + ollama pull qwen3:8b
```

### 1. Data (local)
`make data` runs four scripts:

1. **download**: `coastalcph/lex_glue`, subset `ledgar` (100 clause types). Saves raw
   splits and `labels.json`.
2. **clean**: normalize text for hashing; drop exact duplicates (and flag copies that
   disagree on the label); drop near-duplicates with MinHash (Jaccard ≥ 0.9); write
   `label_review.csv` with 5 clauses per type and **read it** before going on.
3. **split**: 10,000 train (stratified) / 1,000 val / 1,500 test, each from its
   official split. Remove any val/test clause that near-matches a train clause and
   log how many went. The test set is frozen from here on.
4. **format**: chat-format SFT records built with `prompts.py`.

### 2. Baseline (local, Ollama)
`make smoke` (50 clauses) then `make baseline`. Base `qwen3:8b`, zero-shot with the label
list in the prompt, `think: false`, temperature 0, and an Ollama JSON schema whose enum is
the label set, so every answer is a valid label. Records macro-F1, latency, tokens.

### 3. Fine-tune (cloud GPU)
This laptop has no CUDA GPU, so training runs on Colab / Kaggle / RunPod (one L4 or A100
is enough; QLoRA puts the 8B model in about 6 GB of VRAM).
```bash
pip install -e ".[train]"
python -m ledgar_ft.train.qlora                 # one run with configs/train.yaml
wandb sweep configs/sweep.yaml && wandb agent <id>   # lr × rank × epochs
```
4-bit NF4 base, LoRA rank 16 on all linear layers, loss on the answer only. Pick the
final run by **val** macro-F1, never test.

### 4. Export to Ollama
```bash
python -m ledgar_ft.export.merge                # on the GPU box
make export                                     # GGUF → Q4_K_M → ollama create ledgar-qwen3:8b
```

### 5. Evaluate (local, Ollama)
`make eval`: same 1,500 clauses, same client settings. Optional: turn on `reference` in
`configs/eval.yaml` for a GPT-4o (or other frontier) run as the upper bound.

### 6. Report and publish
`make report` writes `reports/results.md`: macro-F1, median/p95 latency, tokens/s, cost
per 1,000 requests, and the clause types with the biggest gaps. Push the adapter and the
GGUF to the Hugging Face Hub with a model card (data, splits, settings, results, limits).

### 7. Next
- Per-class error analysis: if the loss sits in a few look-alike types, add data for
  those before reaching for a bigger model.
- Route low-confidence predictions to the frontier model, so you pay its price only on
  hard cases.

## Gotchas

- **Thinking mode.** Qwen3 reasons before answering by default. Train with
  `apply_chat_template(..., enable_thinking=False)` and call Ollama with `think: false`,
  then check the rendered prompts match.
- **Same prompt everywhere.** Change wording only in `prompts.py`.
- **Fair comparison.** Same quantization, same test set, same constrained decoding for
  base and fine-tuned.
- **Local speed.** On this machine (AMD RX 6500M with 4 GB, 14 GB RAM) `qwen3:8b` runs
  mostly on CPU. The zero-shot prompt carries 100 labels, so the base run will be slow;
  keep `evaluate.py` resumable and use `--limit` first. The fine-tuned model's short
  prompt is part of its latency advantage. Report latencies with the hardware they ran on.
