"""Model card for the published GGUF (and the final summary), from the scored runs.

    python -m ledgar_ft.eval.report [--out reports/model_card.md]

Reads reports/runs/*/metrics.json (written by `python -m ledgar_ft.eval.evaluate`) and
the training settings in configs/train.yaml. The card opens with the test-set comparison
against the baselines, then lists every scored run, the fine-tuned ones first.
adapter_card() is the shorter card for the LoRA adapter repo.
"""
import argparse
import json
import sys
from pathlib import Path

from ledgar_ft.config import load_config, resolve
from ledgar_ft.prompts import INSTRUCTION


def scored_runs() -> list[dict]:
    runs_dir = resolve(load_config("eval")["runs_dir"])
    out = []
    for p in sorted(runs_dir.glob("*/metrics.json")):
        try:
            out.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            continue
    return out


GITHUB = "https://github.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark"

# Readable names for the comparison table, by run-name prefix (first match wins)
DISPLAY = [
    ("hf-qwen3-8b-base-lora", "**Qwen3-8B-Base + this LoRA (fine-tuned)**"),
    ("ollama-ledgar-qwen3-8b", "**this GGUF (Q4_K_M) in Ollama**"),
    ("encoder-legal-bert", "Legal-BERT classifier, trained on the same 10,000 clauses"),
    ("ollama-qwen3-8b", "Qwen3-8B instruct (`qwen3:8b`), zero-shot, no fine-tuning"),
    ("vllm-qwen3-8b", "Qwen3-8B instruct (vLLM), zero-shot, no fine-tuning"),
    ("openai-gpt-4o", "GPT-4o, zero-shot"),
    ("hf-qwen3-8b-base-base", "Qwen3-8B-Base without the adapter"),
]


def display_name(r: dict) -> str:
    name = r.get("run", "")
    return next((label for prefix, label in DISPLAY if name.startswith(prefix)), name)


def comparison_table(runs: list[dict], set_name: str = "test") -> str:
    """Full runs on one set, best macro-F1 first, with readable model names."""
    rows = sorted((r for r in runs if r.get("set") == set_name and r.get("coverage", 1) >= 1),
                  key=lambda r: -(r.get("macro_f1") or 0))
    if not rows:
        return ""
    lines = ["| model | macro-F1 [95% CI] | accuracy | answers not a label (before the constraint) |",
             "|---|---:|---:|---:|"]
    for r in rows:
        invalid = r.get("invalid_without_constraint")
        free = r.get("run_free") or 0
        inv = f"{invalid / free:.1%}" if free and invalid is not None else "n/a (classifier)"
        acc = "–" if r.get("accuracy") is None else f"{r['accuracy']:.1%}"
        lines.append(f"| {display_name(r)} | {ci(r, 'macro_f1')} | {acc} | {inv} |")
    return "\n".join(lines) + "\n"


def is_finetuned(r: dict) -> bool:
    name = r.get("run", "")
    return "-lora-" in name or name.startswith("ollama-ledgar")


def ci(r: dict, metric: str) -> str:
    v, bounds = r.get(metric), (r.get("ci") or {}).get(metric)
    if v is None:
        return "–"
    return f"{v:.3f}" + (f" [{bounds[0]:.3f}–{bounds[1]:.3f}]" if bounds else "")


def results_table(runs: list[dict]) -> str:
    if not runs:
        return "_No scored runs yet._\n"
    order = sorted(runs, key=lambda r: (r.get("set", ""), not is_finetuned(r),
                                        -(r.get("macro_f1") or 0)))
    lines = ["| set | run | n | macro-F1 [95% CI] | micro-F1 [95% CI] | accuracy |",
             "|---|---|---:|---:|---:|---:|"]
    for r in order:
        name = f"**{r['run']}**" if is_finetuned(r) else r["run"]
        acc = "–" if r.get("accuracy") is None else f"{r['accuracy']:.3f}"
        lines.append(f"| {r.get('set', '?')} | {name} | {r.get('n', '?')} | "
                     f"{ci(r, 'macro_f1')} | {ci(r, 'micro_f1')} | {acc} |")
    return "\n".join(lines) + "\n"


def model_card(repo: str | None = None, gguf_file: str | None = None,
               adapter_repo: str | None = None) -> str:
    t, x = load_config("train"), load_config("export")
    lora, tr = t["lora"], t["training"]
    model = x["ollama"]["model"]
    gguf_file = gguf_file or f"{x['gguf_name']}-{x['quant']}.gguf"
    pull = (f"huggingface-cli download {repo} {gguf_file} Modelfile --local-dir ledgar\n"
            f"cd ledgar && ollama create {model} -f Modelfile") if repo else \
        f"ollama create {model} -f Modelfile   # in the folder with {gguf_file}"
    runs = scored_runs()
    test_table = comparison_table(runs, "test")
    return f"""---
license: apache-2.0
language: [en]
base_model: {t['base_model']}
library_name: gguf
pipeline_tag: text-generation
datasets: [coastalcph/lex_glue]
tags: [gguf, lora, qwen3, legal, contracts, text-classification, ledgar, ollama]
---

# Qwen3-8B-Base fine-tuned for contract clause classification (LEDGAR)

`{t['base_model']}` with a 16-bit LoRA adapter trained on 10,000 LEDGAR clauses
(100 clause types), merged and quantized to **{x['quant']}** for Ollama / llama.cpp.
Give it one clause from a contract; it answers with one of the 100 clause types.

{f'Adapter: [{adapter_repo}](https://huggingface.co/{adapter_repo}) · ' if adapter_repo else ''}Code, data pipeline and all scored runs: [GitHub]({GITHUB})

## Use

```bash
{pull}
ollama run {model} "Clause:
This Agreement shall be governed by the laws of the State of New York."
# -> Governing Laws
```

The Modelfile carries the training prompt as `SYSTEM` (the instruction and all 100
labels), so a request only needs the user turn `Clause:\\n<clause text>`. Greedy, stops at
`<|im_end|>`. The answer is one label, written exactly as in the list.

Prompt (Qwen3 ChatML, empty think block, identical to training):

```
<|im_start|>system
{INSTRUCTION}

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

{test_table or '_No full test-set runs yet._'}
Every scored run (`ollama-ledgar-*` is this GGUF; fine-tuned runs in bold):

{results_table(runs)}
## Training

| | |
|---|---|
| Base | {t['base_model']}, fp16 weights, no quantization during training |
| LoRA | r {lora['r']}, alpha {lora['alpha']}, dropout {lora['dropout']}, {', '.join(lora['target_modules'])} |
| Trained token rows | {', '.join(f'`{tok}`' for tok in lora.get('trainable_tokens') or [])} (embed_tokens and lm_head) |
| Optimizer | AdamW, lr {tr['learning_rate']}, {tr['lr_scheduler']}, warmup {tr['warmup_ratio']}, grad clip {tr['max_grad_norm']} |
| Batch | {tr['per_device_batch_size']} x {tr['gradient_accumulation_steps']} accumulation = {tr['per_device_batch_size'] * tr['gradient_accumulation_steps']} clauses per step |
| Epochs | {tr['epochs']} |
| Sequence length | {t['max_seq_length']} tokens (only the clause is ever cut) |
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
"""


def adapter_card(adapter_repo: str, gguf_repo: str | None = None) -> str:
    """Model card for the LoRA adapter repo (transformers + PEFT use)."""
    t = load_config("train")
    lora = t["lora"]
    test_table = comparison_table(scored_runs(), "test")
    return f"""---
license: apache-2.0
language: [en]
base_model: {t['base_model']}
library_name: peft
pipeline_tag: text-generation
datasets: [coastalcph/lex_glue]
tags: [lora, peft, qwen3, legal, contracts, text-classification, ledgar]
---

# LoRA adapter: Qwen3-8B-Base for contract clause classification (LEDGAR)

LoRA adapter (r {lora['r']}, alpha {lora['alpha']}, all linear layers, plus the trained rows of
the chat tokens {', '.join(f'`{tok}`' for tok in lora.get('trainable_tokens') or [])}) for
`{t['base_model']}`, trained in 16-bit on 10,000 LEDGAR clauses (100 clause types).
{f'Quantized GGUF for Ollama / llama.cpp: [{gguf_repo}](https://huggingface.co/{gguf_repo}) · ' if gguf_repo else ''}Code and evaluation: [GitHub]({GITHUB})

## Use with transformers + PEFT

The prompt must be the training prompt: `ledgar_ft.prompts.build_messages` in the GitHub
repo builds it (system = instruction + the 100 labels, user = `Clause:\\n<clause>`), rendered
with the Qwen3 chat template and `enable_thinking=False`.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{t['base_model']}")
base = AutoModelForCausalLM.from_pretrained("{t['base_model']}", dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "{adapter_repo}")
```

Greedy decoding, stop at `<|im_end|>`; the answer is one label. `last-checkpoint/` holds
the final training checkpoint (optimizer state included); the adapter at the root is the
finished model.

## Results (1,500 held-out test clauses)

{test_table or '_No full test-set runs yet._'}
Training settings, data cleaning and the full evaluation: see the GitHub repo.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=resolve("reports/model_card.md"))
    ap.add_argument("--repo", help="GGUF repo id shown in the download command")
    ap.add_argument("--adapter-repo", help="LoRA adapter repo id linked from the card")
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(model_card(args.repo, adapter_repo=args.adapter_repo), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
