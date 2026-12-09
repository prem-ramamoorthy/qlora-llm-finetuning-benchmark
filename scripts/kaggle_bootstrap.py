"""Kaggle bootstrap: pull this repo from GitHub, install, prepare the data, run a stage.

Paste this whole file into the first cell of a Kaggle notebook (GPU T4 x2, Internet on),
or fetch and run it:

    !wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
    %run bootstrap.py

Re-running the cell pulls the latest commit, so the loop is: edit locally -> git push ->
re-run the cell. Settings are the constants below; for one run you can override them
with environment variables (e.g. %env STAGES=data).

Stages, in order:
  data   clean -> split -> format -> validate (skipped if data/processed/*_chat.jsonl
         already exist, unless FORCE_DATA=1); stops the run if validation finds an error
  smoke  LoRA smoke test on 100 examples with the real model (needs a GPU)

Optional Kaggle Secrets (Add-ons -> Secrets):
  GITHUB_TOKEN  only if the repo is private
  HF_TOKEN      Hugging Face token (faster, rate-limit-free model downloads)
  WANDB_API_KEY for later training runs
"""
import base64
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

REPO = os.environ.get("REPO", "prem-ramamoorthy/qlora-llm-finetuning-benchmark")
REPO_URL = os.environ.get("REPO_URL", f"https://github.com/{REPO}.git")  # override for forks
BRANCH = os.environ.get("BRANCH", "main")
WORKDIR = Path(os.environ.get("WORKDIR", "/kaggle/working/qlora-llm-finetuning-benchmark"))
STAGES = os.environ.get("STAGES", "data,smoke").split(",")
FORCE_DATA = os.environ.get("FORCE_DATA", "0") == "1"

STAGE_COMMANDS = {
    "data": [
        # clean -> split -> format -> validate; exit code 1 (run stops) on a data error.
        # --tokenizer on: transformers is installed here, so the token checks must run.
        [sys.executable, "-m", "ledgar_ft.data.pipeline", "--tokenizer", "on"],
    ],
    "smoke": [
        [sys.executable, "-m", "ledgar_ft.train.smoke_test"],
    ],
    # "train": [[sys.executable, "-m", "ledgar_ft.train.lora"]],  # once lora.py exists
}


def log(msg: str) -> None:
    print(f"\n=== {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None,
        secret: str | None = None) -> None:
    """Run a command and stream its output into the notebook cell. Raises on failure.
    `secret` is masked in anything printed."""
    shown = " ".join(cmd)
    if secret:
        shown = shown.replace(secret, "***")
    print(f"$ {shown}", flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = deque(maxlen=40)  # last lines, repeated on failure so the real error is visible
    for line in proc.stdout:
        line = line.replace(secret, "***") if secret else line
        tail.append(line)
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {shown}\n"
                           "----- last output lines -----\n" + "".join(tail))


def kaggle_secret(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None  # not on Kaggle, or the secret isn't attached to this notebook


def sync_repo(token: str | None) -> None:
    """Clone on first run; afterwards hard-reset to the latest remote commit. Local edits
    inside WORKDIR are discarded: the code of record lives on GitHub. Generated files
    that git ignores (data/processed, outputs) are kept."""
    url = REPO_URL
    git, basic = ["git"], None
    if token:  # header auth: the token never lands in .git/config
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        git += ["-c", f"http.extraHeader=Authorization: Basic {basic}"]

    if not (WORKDIR / ".git").exists():
        log(f"clone {REPO}@{BRANCH} -> {WORKDIR}")
        if WORKDIR.exists():
            shutil.rmtree(WORKDIR)
        run(git + ["clone", "--branch", BRANCH, url, str(WORKDIR)],
            secret=basic)
    else:
        log(f"pull latest {REPO}@{BRANCH}")
        run(git + ["fetch", url, BRANCH], cwd=WORKDIR, secret=basic)
        run(["git", "reset", "--hard", "FETCH_HEAD"], cwd=WORKDIR)
    run(["git", "log", "-1", "--format=commit %h  %s  (%cr)"], cwd=WORKDIR)


def install() -> None:
    log("install dependencies")
    run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"],
        cwd=WORKDIR)
    run([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], cwd=WORKDIR)
    # Kaggle's image ships an old torchao. Recent peft/transformers refuse to import when
    # an incompatible torchao is installed, even though we never use it. Remove it.
    run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"])


def show_gpus() -> int:
    log("hardware")
    if shutil.which("nvidia-smi"):
        run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"])
    code = "import torch; print(torch.cuda.device_count())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    n = int(out.stdout.strip() or 0)
    print(f"CUDA GPUs visible to torch: {n}")
    return n


def data_ready() -> bool:
    processed = WORKDIR / "data" / "processed"
    return all((processed / f"{s}_chat.jsonl").exists() for s in ("train", "val", "test"))


def main() -> None:
    start = time.time()
    token = kaggle_secret("GITHUB_TOKEN")
    for name in ("HF_TOKEN", "WANDB_API_KEY"):
        value = kaggle_secret(name)
        if value:
            os.environ[name] = value

    sync_repo(token)
    install()
    n_gpu = show_gpus()

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    for stage in [s.strip() for s in STAGES if s.strip()]:
        if stage not in STAGE_COMMANDS:
            raise ValueError(f"unknown stage {stage!r}; choose from {list(STAGE_COMMANDS)}")
        if stage == "data" and data_ready() and not FORCE_DATA:
            log("stage data: data/processed already built, skipping (FORCE_DATA=1 to rebuild)")
            continue
        if stage != "data" and n_gpu == 0:
            raise RuntimeError(f"stage {stage!r} needs a GPU: Settings -> Accelerator -> GPU T4 x2")
        log(f"stage {stage}")
        t = time.time()
        for cmd in STAGE_COMMANDS[stage]:
            run(cmd, cwd=WORKDIR, env=env)
        print(f"stage {stage} done in {time.time() - t:.0f}s", flush=True)

    log(f"all done in {time.time() - start:.0f}s | repo at {WORKDIR}")


main()
