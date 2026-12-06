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
  data/             download.py → clean.py → split.py → format.py
  train/lora.py     PEFT + TRL, 16-bit base split over 2 GPUs, logs to W&B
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
1. **download**: `coastalcph/lex_glue`, subset `ledgar` (100 clause types).
2. **clean**: drop exact duplicates (flag copies that disagree on the label) and
   near-duplicates (MinHash, Jaccard ≥ 0.9); write a label spot-check sheet and read it.
3. **split**: 10,000 train (stratified) / 1,000 val / 1,500 test from the official splits;
   remove val/test clauses that near-match a train clause. Freeze the test set.
4. **format**: plain-text prompt/completion records built with `prompts.py` (see
   "Base-model specifics" below), each completion ending in the EOS token. Check the token-length
   distribution and set `max_seq_length` to cover ~99% of examples (shorter = more room).

Upload `data/processed/` as a private Kaggle Dataset (new version each time it changes).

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
| Loss | completion tokens only (answer + EOS); plain-text prompt format |
| Selection | best run by **val** macro-F1, never test |

Push the adapter to the HF Hub at every checkpoint (Kaggle storage does not survive the
session).

### 4. Export (Kaggle, then local)
On Kaggle: merge the adapter into the fp16 base (exact, since training used the same fp16
weights), convert to GGUF with llama.cpp, quantize to Q4_K_M (~5 GB). Locally: download
the GGUF, generate the Modelfile, `ollama create ledgar-qwen3:8b`. The Modelfile's
`TEMPLATE` must reproduce the training prompt format exactly (not the stock qwen3
chat template), with `PARAMETER stop` set to the EOS token.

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
- **Pin versions** in `requirements-kaggle.txt` (`transformers>=4.51` for Qwen3); install
  only what the Kaggle image lacks.

## Base-model specifics (Qwen3-8B-Base)

- **No thinking mode, no chat habits.** The base model only continues text; LoRA teaches
  it the task and the answer format.
- **Use a plain-text prompt, not ChatML.** The chat tokens (`<|im_start|>`, `<|im_end|>`)
  were tuned in the instruct release, not in the base. Teaching them would mean training
  the embedding and output layers (~1.2B params), which won't fit on T4s in 16-bit. A
  simple format works:
  ```
  Classify the contract clause.
  Clause: <text>
  Label: {"label": "<clause type>"}<|endoftext|>
  ```
- **Teach it to stop.** Append the EOS token (`<|endoftext|>`) to every completion and
  make sure it is *in* the loss. The tokenizer uses the same token for padding, and many
  collators mask padding with -100, which silently masks EOS too: the model then never
  learns to stop. Set a separate pad token or check the labels of one batch by hand.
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
