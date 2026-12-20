---
license: apache-2.0
language: [en]
base_model: Qwen/Qwen3-8B-Base
library_name: gguf
pipeline_tag: text-generation
datasets: [coastalcph/lex_glue]
tags: [gguf, lora, qwen3, legal, contracts, text-classification, ledgar, ollama]
---

# Qwen3-8B-Base fine-tuned for contract clause classification (LEDGAR)

`Qwen/Qwen3-8B-Base` with a 16-bit LoRA adapter trained on 10,000 LEDGAR clauses
(100 clause types), merged and quantized to **Q4_K_M** for Ollama / llama.cpp.
Give it one clause from a contract; it answers with one of the 100 clause types.

Adapter: [pkrprem6380/ledgar-qwen3-8b-lora](https://huggingface.co/pkrprem6380/ledgar-qwen3-8b-lora) · Code, data pipeline and all scored runs: [GitHub](https://github.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark)

## Use

```bash
huggingface-cli download pkrprem6380/ledgar-qwen3-8b-gguf ledgar-qwen3-8b-Q4_K_M.gguf Modelfile --local-dir ledgar
cd ledgar && ollama create ledgar-qwen3:8b -f Modelfile
ollama run ledgar-qwen3:8b "Clause:
This Agreement shall be governed by the laws of the State of New York."
# -> Governing Laws
```

The Modelfile carries the training prompt as `SYSTEM` (the instruction and all 100
labels), so a request only needs the user turn `Clause:\n<clause text>`. Greedy, stops at
`<|im_end|>`. The answer is one label, written exactly as in the list.

Prompt (Qwen3 ChatML, empty think block, identical to training):

```
<|im_start|>system
You classify clauses from legal contracts. Read the clause and choose the one clause type from the list below that best describes it. Answer with the clause type only, written exactly as it appears in the list.

Clause types:
<100 labels, one per line><|im_end|>
<|im_start|>user
Clause:
<clause><|im_end|>
<|im_start|>assistant
<think>

</think>

<label><|im_end|>
```

## Results

1,500 held-out test clauses, never used for training or model selection. Macro-F1 scores
each clause type separately and averages them, so the rare types count as much as the
common ones; 95% intervals from 1,000 bootstrap resamples.

| model | macro-F1 [95% CI] | accuracy | answers not a label (before the constraint) |
|---|---:|---:|---:|
| **Qwen3-8B-Base + this LoRA (fine-tuned)** | 0.744 [0.712–0.758] | 80.3% | 0.2% |
| Legal-BERT classifier, trained on the same 10,000 clauses | 0.675 [0.650–0.692] | 77.7% | n/a (classifier) |
| Qwen3-8B instruct (`qwen3:8b`), zero-shot, no fine-tuning | 0.486 [0.455–0.502] | 59.9% | 4.1% |
| Qwen3-8B-Base without the adapter | 0.114 [0.097–0.126] | 15.5% | 99.3% |

Every scored run (`ollama-ledgar-*` is this GGUF; fine-tuned runs in bold):

| set | run | n | macro-F1 [95% CI] | micro-F1 [95% CI] | accuracy |
|---|---|---:|---:|---:|---:|
| test | **hf-qwen3-8b-base-lora-test** | 1500 | 0.744 [0.712–0.758] | 0.803 [0.781–0.824] | 0.803 |
| test | encoder-legal-bert-base-uncased-test | 1500 | 0.675 [0.650–0.692] | 0.777 [0.755–0.797] | 0.777 |
| test | ollama-qwen3-8b-test | 1500 | 0.486 [0.455–0.502] | 0.599 [0.575–0.625] | 0.599 |
| test | hf-qwen3-8b-base-base-test | 1500 | 0.114 [0.097–0.126] | 0.155 [0.138–0.174] | 0.155 |
| val | **hf-qwen3-8b-base-lora-val** | 1000 | 0.767 [0.727–0.787] | 0.833 [0.809–0.856] | 0.833 |
| val | **ollama-ledgar-qwen3-8b-val-first100** | 100 | 0.736 [0.640–0.815] | 0.840 [0.760–0.910] | 0.840 |

## Training

| | |
|---|---|
| Base | Qwen/Qwen3-8B-Base, fp16 weights, no quantization during training |
| LoRA | r 64, alpha 128, dropout 0.05, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trained token rows | `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` (embed_tokens and lm_head) |
| Optimizer | AdamW, lr 0.0001, cosine, warmup 0.03, grad clip 1.0 |
| Batch | 1 x 16 accumulation = 16 clauses per step |
| Epochs | 2 |
| Sequence length | 1024 tokens (only the clause is ever cut) |
| Loss | answer tokens + `<|im_end|>` only |
| Hardware | Kaggle, 2 x T4 (model split over both GPUs, one process) |

Data: LEDGAR from LexGLUE, deduplicated (exact and MinHash near-duplicates, Jaccard >= 0.9,
also across splits), 10,000 train / 1,000 val / 1,500 held-out test, stratified by label.

## Limitations

- Trained on SEC-filing contract clauses in English; other contract styles and languages
  are untested.
- One label per clause; a clause that fits several types gets the most likely one.
- Most remaining errors are between near-synonym LEDGAR labels (Tax Withholdings vs
  Withholdings, Defined Terms vs Definitions, Applicable Laws vs Governing Laws), where
  the gold labels themselves are inconsistent.
- Not legal advice: use it to sort and search clauses, not to decide what a contract means.

License: Apache-2.0, as the base model. LEDGAR is part of LexGLUE (Chalkidis et al., 2022;
Tuggener et al., 2020); see the dataset card for its terms.
