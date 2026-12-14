"""Model card for the published GGUF (and the final summary), from the scored runs.

    python -m ledgar_ft.eval.report [--out reports/model_card.md]

Reads reports/runs/*/metrics.json (written by `python -m ledgar_ft.eval.evaluate`) and
the training settings in configs/train.yaml. The card lists every scored run, the
fine-tuned ones first, so the Hub page shows the numbers next to their baselines.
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
    return f"""---
base_model: {t['base_model']}
library_name: gguf
pipeline_tag: text-generation
tags: [gguf, lora, qwen3, legal, contracts, text-classification, ledgar]
---

# Qwen3-8B-Base fine-tuned for contract clause classification (LEDGAR)

`{t['base_model']}` with a 16-bit LoRA adapter trained on 10,000 LEDGAR clauses
(100 clause types), merged and quantized to **{x['quant']}** for Ollama / llama.cpp.
{f'Adapter: [{adapter_repo}](https://huggingface.co/{adapter_repo}).' if adapter_repo else ''}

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

Macro-F1 (each clause type scored separately, then averaged) with bootstrap 95%
intervals. Fine-tuned runs in bold; `ollama-*` runs use this GGUF.

{results_table(scored_runs())}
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

Trained on SEC-filing contract clauses in English; other contract styles and languages
are untested. One label per clause; clauses that fit several types get the most likely one.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=resolve("reports/model_card.md"))
    ap.add_argument("--repo")
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(model_card(args.repo), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
