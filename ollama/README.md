# Serving the fine-tuned model with Ollama

The Kaggle `production` (or `export,verify,publish`) stage publishes the quantized model to
the Hub repo `<your HF user>/ledgar-qwen3-8b-gguf` (the published one is
[pkrprem6380/ledgar-qwen3-8b-gguf](https://huggingface.co/pkrprem6380/ledgar-qwen3-8b-gguf)). Locally:

```bash
huggingface-cli login                       # only needed for a private repo
huggingface-cli download <your HF user>/ledgar-qwen3-8b-gguf \
    ledgar-qwen3-8b-Q4_K_M.gguf Modelfile --local-dir ledgar
cd ledgar && ollama create ledgar-qwen3:8b -f Modelfile
ollama run ledgar-qwen3:8b "Clause:
This Agreement shall be governed by the laws of the State of New York."
```

The Modelfile (`python -m ledgar_ft.export.modelfile` writes a copy here) renders the
exact training prompt: Qwen3 ChatML, the instruction and 100 labels as `SYSTEM`, the
empty `<think>\n\n</think>\n\n` after the assistant header, greedy, stop at `<|im_end|>`.

Score it on the same sets as the baselines:

```bash
uv run python -m ledgar_ft.eval.predict --backend ollama --model ledgar-qwen3:8b --set test
uv run python -m ledgar_ft.eval.evaluate
```
