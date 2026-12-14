#!/usr/bin/env bash
# Fine-tuned adapter -> merged fp16 -> GGUF (Q4_K_M) -> Ollama Modelfile. Kaggle GPU.
# The Kaggle `production` stage runs the same steps (plus verify and publish).
#
#   scripts/export_gguf.sh [ADAPTER]     # default: configs/export.yaml `adapter`
#
# Settings (work dir, quantization, llama.cpp tag) are in configs/export.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
"$PY" -m ledgar_ft.export.merge ${1:+--adapter "$1"}
"$PY" -m ledgar_ft.export.gguf
"$PY" -m ledgar_ft.export.modelfile
