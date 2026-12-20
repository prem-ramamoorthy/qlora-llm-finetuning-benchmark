---
base_model: Qwen/Qwen3-8B-Base
library_name: gguf
pipeline_tag: text-generation
tags: [gguf, lora, qwen3, legal, contracts, text-classification, ledgar]
---

# Qwen3-8B-Base fine-tuned for contract clause classification (LEDGAR)

`Qwen/Qwen3-8B-Base` with a 16-bit LoRA adapter trained on 10,000 LEDGAR clauses
(100 clause types), merged and quantized to **Q4_K_M** for Ollama / llama.cpp.
Adapter: [pkrprem6380/ledgar-qwen3-8b-lora](https://huggingface.co/pkrprem6380/ledgar-qwen3-8b-lora).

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

Macro-F1 (each clause type scored separately, then averaged) with bootstrap 95%
intervals. Fine-tuned runs in bold; `ollama-*` runs use this GGUF.

| set | run | n | macro-F1 [95% CI] | micro-F1 [95% CI] | accuracy |
|---|---|---:|---:|---:|---:|
| test | **hf-qwen3-8b-base-lora-test** | 1500 | 0.744 [0.712–0.758] | 0.803 [0.781–0.824] | 0.803 |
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

Trained on SEC-filing contract clauses in English; other contract styles and languages
are untested. One label per clause; clauses that fit several types get the most likely one.
