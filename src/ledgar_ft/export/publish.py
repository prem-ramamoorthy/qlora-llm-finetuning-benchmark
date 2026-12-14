"""Upload the GGUF, its Modelfile, the model card and the results to the Hugging Face Hub.

    python -m ledgar_ft.export.publish [--repo <user>/ledgar-qwen3-8b-gguf]

Needs HF_TOKEN (write). The repo is created private; make it public on the Hub when you
are ready. Uploaded: <gguf_name>-<quant>.gguf, Modelfile, README.md (model card from
eval/report.py), results.md and the scored runs (reports/runs/*: predictions, metrics,
per-class F1, confusion matrix), so nothing from the Kaggle session is lost.
"""
import argparse
import os
import sys

from ledgar_ft.config import load_config, resolve


def default_repo(cfg_repo: str | None) -> str:
    if cfg_repo:
        return cfg_repo
    from huggingface_hub import whoami
    return f"{whoami()['name']}/ledgar-qwen3-8b-gguf"


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import HfApi

    from ledgar_ft.eval.report import model_card
    from ledgar_ft.export.gguf import gguf_path
    from ledgar_ft.train.lora import hub_repo as adapter_hub_repo

    cfg = load_config("export")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=cfg["hub_repo"])
    args = ap.parse_args(argv)
    if not os.environ.get("HF_TOKEN"):
        sys.exit("PUBLISH STOPPED: set HF_TOKEN (a write token; Kaggle Secret HF_TOKEN)")

    gguf = gguf_path(cfg)
    modelfile = gguf.parent / "Modelfile"
    for p in (gguf, modelfile):
        if not p.exists():
            sys.exit(f"PUBLISH STOPPED: {p} is missing (run the export first)")
    repo = default_repo(args.repo)
    adapter_repo = adapter_hub_repo(load_config("train")["run"]["hub_repo"])
    from ledgar_ft.hub import ensure_writable
    ensure_writable(repo)
    api = HfApi()

    card = resolve("reports/model_card.md")
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text(model_card(repo, gguf.name, adapter_repo), encoding="utf-8")

    print(f"uploading {gguf.name} ({gguf.stat().st_size / 1024 ** 3:.2f} GB) to {repo}", flush=True)
    api.upload_file(path_or_fileobj=str(gguf), path_in_repo=gguf.name, repo_id=repo,
                    commit_message=f"{gguf.name}")
    api.upload_file(path_or_fileobj=str(modelfile), path_in_repo="Modelfile", repo_id=repo,
                    commit_message="Modelfile")
    api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo,
                    commit_message="model card")
    results = resolve("reports/results.md")
    if results.exists():
        api.upload_file(path_or_fileobj=str(results), path_in_repo="results.md", repo_id=repo,
                        commit_message="results")
    runs = resolve(load_config("eval")["runs_dir"])
    if runs.exists() and any(runs.iterdir()):
        api.upload_folder(folder_path=str(runs), path_in_repo="runs", repo_id=repo,
                          allow_patterns=["*/*.json", "*/*.jsonl", "*/*.csv"],
                          commit_message="scored runs")
    print(f"\nPUBLISHED: https://huggingface.co/{repo} (private)\n"
          f"local: huggingface-cli download {repo} {gguf.name} Modelfile --local-dir ledgar && "
          f"cd ledgar && ollama create {cfg['ollama']['model']} -f Modelfile")
    return 0


if __name__ == "__main__":
    sys.exit(main())
