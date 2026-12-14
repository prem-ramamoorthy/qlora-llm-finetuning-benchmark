"""Ollama Modelfile for the fine-tuned GGUF.

    python -m ledgar_ft.export.modelfile [--gguf outputs/gguf/ledgar-qwen3-8b-Q4_K_M.gguf]

The TEMPLATE renders exactly the training text (tokenization.render_prompt, Qwen3 ChatML
with enable_thinking=False):

    <|im_start|>system\\n{system}<|im_end|>\\n<|im_start|>user\\n{clause}<|im_end|>\\n
    <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n

SYSTEM is the training system prompt (instruction + the 100 labels), so a client only has
to send the user turn ("Clause:\\n<text>"); a system message in the request replaces it.
Greedy decoding, stop at <|im_end|>. render() mirrors the template in Python so the tests
can compare it with the tokenizer's chat template.
"""
import argparse
import sys
from pathlib import Path

from ledgar_ft.config import load_config, resolve
from ledgar_ft.labels import load_labels
from ledgar_ft.prompts import system_prompt

TEMPLATE = (
    "{{- range .Messages }}<|im_start|>{{ .Role }}\n"
    "{{ .Content }}<|im_end|>\n"
    "{{ end }}<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n"
)
STOPS = ["<|im_end|>", "<|endoftext|>"]


def render(messages: list[dict]) -> str:
    """What TEMPLATE produces for these messages (Python mirror, for tests)."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + \
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def modelfile(gguf_file: str, labels: list[str], num_ctx: int, num_predict: int) -> str:
    system = system_prompt(labels)
    if '"""' in system:
        raise ValueError('the system prompt contains """, which ends a Modelfile string')
    lines = [f"FROM ./{gguf_file}", f'TEMPLATE """{TEMPLATE}"""', f'SYSTEM """{system}"""']
    lines += [f'PARAMETER stop "{s}"' for s in STOPS]
    lines += ["PARAMETER temperature 0", "PARAMETER top_k 1", "PARAMETER seed 0",
              f"PARAMETER num_ctx {num_ctx}", f"PARAMETER num_predict {num_predict}"]
    return "\n".join(lines) + "\n"


def write(gguf: Path, cfg: dict) -> Path:
    labels = load_labels()
    out = gguf.parent / "Modelfile"
    out.write_text(modelfile(gguf.name, labels, cfg["ollama"]["num_ctx"],
                             cfg["ollama"]["num_predict"]), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    from ledgar_ft.export.gguf import gguf_path

    cfg = load_config("export")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", type=Path, default=gguf_path(cfg))
    args = ap.parse_args(argv)
    gguf = resolve(args.gguf)
    out = write(gguf, cfg)
    # copy for the repo (ollama/Modelfile is what the README points to)
    (resolve("ollama") / "Modelfile").write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"wrote {out} (and ollama/Modelfile)\n"
          f"local: put {gguf.name} next to it, then `ollama create {cfg['ollama']['model']} -f Modelfile`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
