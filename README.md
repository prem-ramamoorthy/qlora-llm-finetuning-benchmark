# Fine-tuning Qwen3-8B to classify contract clauses

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Model: GGUF](https://img.shields.io/badge/🤗%20model-GGUF%20Q4__K__M-yellow)](https://huggingface.co/pkrprem6380/ledgar-qwen3-8b-gguf)
[![Adapter: LoRA](https://img.shields.io/badge/🤗%20adapter-LoRA-yellow)](https://huggingface.co/pkrprem6380/ledgar-qwen3-8b-lora)

A 16-bit LoRA fine-tune of **Qwen3-8B-Base** that labels a contract clause with one of the
100 clause types in **LEDGAR** (*Governing Laws*, *Indemnifications*, *Confidentiality*,
…). The model was trained on free Kaggle GPUs (2 × T4), benchmarked against three baselines
on a cleaned, leakage-free test set, and exported to a 5 GB GGUF that runs locally in
Ollama.

The question behind the project: **how far does fine-tuning get an 8B open model on a
narrow, high-volume task, compared with prompting the same-size model or training a
classic legal classifier?**

## Results

1,500 held-out test clauses. None of them were used for training or model selection.

| Model | macro-F1 [95% CI] | accuracy | answers not a label* |
|---|---:|---:|---:|
| **Qwen3-8B-Base + LoRA (this project)** | **0.744** [0.712–0.758] | **80.3%** | 0.2% |
| Legal-BERT classifier, trained on the same 10,000 clauses | 0.675 [0.650–0.692] | 77.7% | n/a |
| Qwen3-8B instruct (`qwen3:8b`), zero-shot, no fine-tuning | 0.486 [0.455–0.502] | 59.9% | 4.1% |
| Qwen3-8B-Base without the adapter | 0.114 [0.097–0.126] | 15.5% | 99.3% |

<sub>Macro-F1 scores each clause type separately and averages them, so the rare types count
as much as the common ones. Intervals come from 1,000 bootstrap resamples of the test
set. \*The share of free answers that weren't one of the 100 labels. Those clauses are
decoded a second time under a constraint that only allows a valid label, and the second
answer is the one scored.</sub>

**What the numbers show**

- **Fine-tuning beats prompting by 26 points of macro-F1.** The same-size instruct model,
  given the full list of labels, reaches 0.486. The untrained base model almost never
  answers with a bare label (99.3% invalid), so the adapter taught it both the task and
  the answer format.
- **The biggest gain over Legal-BERT is on rare clause types.** Over all 100 types the
  fine-tuned model leads by 7 points. On the 15 types with fewer than 50 training
  examples, its average F1 is **0.51** against Legal-BERT's **0.26**. It gets at least one
  test clause right in 98 of the 100 types; Legal-BERT does in 89.

  | clause types, by training examples | count | fine-tuned | Legal-BERT | `qwen3:8b` zero-shot |
  |---|---:|---:|---:|---:|
  | rare (20–49) | 15 | **0.508** | 0.257 | 0.264 |
  | mid (50–149) | 67 | **0.765** | 0.723 | 0.484 |
  | common (150–451) | 18 | **0.864** | 0.841 | 0.678 |

  Rare types have only 2–13 test clauses each, so single per-type scores are noisy. The
  fine-tuned model is ahead on 11 of the 15 and behind on 4.
- **Legal-BERT is still the cheap option.** It has 110M parameters, takes 0.02 s per clause
  on a T4 and reaches 97% of the fine-tuned model's accuracy. The 8B model costs
  **0.2 s per clause** as a GGUF in Ollama (0.7 s in fp16 with transformers) and wins on
  macro-F1, which is where the rare types count.
- **The errors that remain are mostly the labels' fault.** The fine-tuned model, Legal-BERT
  and `qwen3:8b` share their top mistakes: *Tax Withholdings* vs *Withholdings* and
  *Defined Terms* vs *Definitions*. The fine-tuned model's other frequent ones are
  *Applicable Laws* vs *Governing Laws* and *Successors* vs *Binding Effects*. LEDGAR labels
  come from the section headings of SEC filings, and these pairs are used
  interchangeably.

Every number above comes from [`reports/results.md`](reports/results.md) and the
per-run predictions, per-class F1 and confusion matrices in
[`reports/runs/`](reports/runs).

## Use the model

The published GGUF runs in Ollama on a laptop CPU or GPU (5 GB):

```bash
hf download pkrprem6380/ledgar-qwen3-8b-gguf \
    ledgar-qwen3-8b-Q4_K_M.gguf Modelfile --local-dir ledgar
cd ledgar && ollama create ledgar-qwen3:8b -f Modelfile

ollama run ledgar-qwen3:8b "Clause:
This Agreement shall be governed by the laws of the State of New York."
# Governing Laws
```

`hf` comes with `pip install -U huggingface_hub`. Older versions call it `huggingface-cli`.
The Modelfile carries the training prompt (the instruction and all 100 labels), so a
request only needs the clause. The quantized model gives the same answer as the fp16 model
on 99 of 100 validation clauses. To use the adapter with transformers and PEFT instead, see
the [adapter card](https://huggingface.co/pkrprem6380/ledgar-qwen3-8b-lora).

## How it works

```mermaid
flowchart LR
    A[LEDGAR<br/>80k clauses] --> B[clean<br/>dedup + leakage removal]
    B --> C[split<br/>10k / 1k / 1.5k]
    C --> D[chat format<br/>one prompt for all]
    D --> E[16-bit LoRA<br/>Kaggle 2×T4, ~14 h]
    E --> F[score<br/>val + test]
    E --> G[merge → GGUF Q4_K_M<br/>verify in Ollama]
    G --> H[Hugging Face Hub]
    C --> I[baselines<br/>Legal-BERT · qwen3:8b · base]
    I --> F
```

**Data.** LEDGAR from LexGLUE: 60,000 train, 10,000 validation and 10,000 test clauses.
The cleaning step drops:

- exact duplicates (2,073 in train) and copies that disagree on the label;
- near-duplicates (MinHash on word 5-grams, Jaccard ≥ 0.9; 1,600 in train);
- every validation and test clause that matches a training clause exactly or nearly
  (821 in validation, 829 in test);
- validation clauses that match a test clause.

From what is left, a stratified sample with a minimum count per type gives 10,000 train,
1,000 validation and 1,500 test clauses, with all 100 types in train and test. A
validation step fails the run if any leakage, malformed record or over-length example
gets through.

**Training.** One process holds the fp16 base model split over both T4s; no quantization.

| | |
|---|---|
| Base | `Qwen/Qwen3-8B-Base` (the pretrained model, before chat tuning) |
| LoRA | r 64, alpha 128, dropout 0.05, all linear layers: 175M trainable parameters (2.1%) |
| Optimizer | AdamW, learning rate 1e-4, cosine schedule, 3% warmup, gradient clipping at 1.0 |
| Batch | 16 clauses per step (1 × 16 gradient accumulation), 1,250 steps = 2 epochs |
| Precision | fp16 compute, fp32 adapter weights, gradient checkpointing |
| Loss | the answer tokens and `<|im_end|>` only |
| Hardware | Kaggle 2 × T4, ~14 h over two 12-hour sessions (resumed from a Hub checkpoint) |

**Problems solved along the way.** The full story is in
[`docs/engineering-notes.md`](docs/engineering-notes.md).

- **The base model couldn't stop.** Qwen3-8B-Base ships the chat tokens but never trained
  them. Their embedding rows are about a third of the normal size and identical to each
  other, so LoRA alone never learned to emit `<|im_end|>`. The fix trains those four
  token rows directly (PEFT `trainable_token_indices`).
- **fp16 on a T4.** Qwen was trained in bf16, which the T4 doesn't support. Activations
  are clamped to fp16's range at 289 points in the network. Steps with non-finite
  gradients are skipped, and a guard stops the run before it saves a NaN checkpoint.
- **12-hour sessions.** A checkpoint is pushed to the Hub every 50 steps. The run stops
  itself before Kaggle's limit and resumes in the next session.
- **Fair comparison.** All the LLMs get the same prompt, greedy decoding and the same
  fallback to a label-only constraint. The invalid rate before the constraint is
  reported for each.
- **Export checks.** After merging, the merged model must answer 16 validation clauses
  exactly like the adapter. The GGUF in Ollama must give valid labels for at least 95% of
  100 validation clauses and match the fp16 answers on at least 90%. It scored 100% and
  99%.

## Reproduce

Everything that needs a GPU runs from a single Kaggle notebook cell; see
[`docs/kaggle.md`](docs/kaggle.md). In short:

```python
import os
os.environ["STAGES"] = "production"        # data → train → score → export → verify → publish
!wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
%run bootstrap.py
```

Run it twice (training takes longer than one session). Then run the baselines:
`STAGES="data,predict_base,encoder,ollama,evaluate"` with `EVAL_SET="test"` (~2 h).

Locally, with no GPU needed:

```bash
uv sync
uv run python -m ledgar_ft.data.pipeline   # rebuild the exact splits from data/raw
uv run python -m ledgar_ft.eval.evaluate   # re-score every run in reports/runs
uv run --with pytest pytest -q tests/      # 72 tests
```

## Repository layout

```
configs/          all settings: data, train, eval, encoder, sweep, export
data/raw/         LEDGAR as downloaded (the splits are rebuilt from it, same seed, same output)
src/ledgar_ft/
  prompts.py      the one prompt used for training and inference
  data/           clean → split → format → validate (+ label review, freeze)
  train/          chat template and loss mask, LoRA setup, fp16 guards, training, sweep
  eval/           prediction runners (transformers, Ollama, vLLM, OpenAI), metrics, reports
  baselines/      Legal-BERT classifier
  export/         merge, GGUF conversion, Modelfile, Ollama check, Hub publishing
scripts/          Kaggle bootstrap, data download, GGUF export
reports/          results.md, model_card.md, runs/<run>/ (predictions, metrics, per-class F1)
docs/             Kaggle guide, engineering notes
tests/
```

## Limitations

- **One dataset, one domain.** English clauses from SEC filings. Other contract styles,
  jurisdictions and languages are untested.
- **Noisy gold labels.** The near-synonym pairs above put a ceiling on every model. A
  manual label review is implemented (`review` / `freeze` stages) but was not done for this
  run, so the test labels are LEDGAR's own.
- **Not tuned.** The hyperparameters are reasonable defaults. A W&B sweep is implemented
  but wasn't run (it needs about 23 GPU hours).
- **Fewer baselines than planned.** GPT-4o and vLLM runners exist but weren't run, to keep
  the project free. The 10,000-clause official LexGLUE test split (for comparison with
  published numbers) wasn't run either. Expect lower scores than published LexGLUE results:
  this model saw 10,000 of the 56,000 cleaned training clauses, and near-duplicates of
  training clauses were removed from the test set.
- **The name.** The repository is called *qlora*, but the published model is a 16-bit
  LoRA. The base weights stay in fp16 and nothing is quantized until the GGUF export.
- **Not legal advice.** Use it to sort and search clauses, not to decide what a contract
  means.

## Acknowledgements and license

- **LEDGAR:** Tuggener et al., *LEDGAR: A Large-Scale Multi-label Corpus for Text
  Classification of Legal Provisions in Contracts*, LREC 2020.
- **LexGLUE:** Chalkidis et al., *LexGLUE: A Benchmark Dataset for Legal Language
  Understanding in English*, ACL 2022. See the dataset's terms before redistributing it.
- **Models:** [Qwen3](https://huggingface.co/Qwen/Qwen3-8B-Base) by the Qwen team
  (Apache-2.0) and [Legal-BERT](https://huggingface.co/nlpaueb/legal-bert-base-uncased)
  by Chalkidis et al. (2020).
- **Tools:** Transformers, PEFT, llama.cpp and Ollama.

Code: [MIT](LICENSE). The published model weights follow the base model's Apache-2.0
license.
