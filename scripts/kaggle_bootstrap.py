"""Kaggle bootstrap: pull this repo from GitHub, install, prepare the data, run a stage.

Paste this whole file into the first cell of a Kaggle notebook (GPU T4 x2, Internet on),
or fetch and run it:

    !wget -q -O bootstrap.py https://raw.githubusercontent.com/prem-ramamoorthy/qlora-llm-finetuning-benchmark/main/scripts/kaggle_bootstrap.py
    %run bootstrap.py

Re-running the cell pulls the latest commit, so the loop is: edit locally -> git push ->
re-run the cell. Settings are the constants below; for one run you can override them
with environment variables (e.g. %env STAGES=data).

Stages (STAGES, comma-separated, run in the order given):
  data        clean -> split (+ review decisions, official test) -> format -> validate ->
              freeze check; stops the run on an error. Skipped when data/processed passed
              validation and was built from the current data code; FORCE_DATA=1 rebuilds.
  review      write data/review/label_review.csv (clauses to check by hand); download it,
              fill it in, commit it, then rerun `data`                              CPU
  freeze      write data/frozen.json (after the review); download, sign, commit    CPU
  smoke       LoRA smoke test, 100 clauses, 20 steps                                GPU
  ollama      qwen3:8b baseline in Ollama (installs Ollama, pulls the model)        GPU
  vllm        the same model (Qwen/Qwen3-8B fp16) in vLLM, own virtualenv           GPU
  openai      GPT-4o baseline (Secret OPENAI_API_KEY; a full val run costs ~$2)     CPU
  encoder     Legal-BERT classifier baseline                                        GPU
  train       full LoRA run; resumes from the last checkpoint (Hub) when rerun      GPU
  sweep       W&B sweep over learning rate, rank, epochs (configs/sweep.yaml); runs
              trials while they fit in the session, rerun with SWEEP_ID to go on    GPU
  predict_base  Qwen3-8B-Base without an adapter on EVAL_SET (same prompt/decoding) GPU
  predict_ft  fine-tuned model (base + adapter) on EVAL_SET                         GPU
  evaluate    score every run in reports/runs (macro/micro-F1 with bootstrap 95%
              intervals, per-class F1, confusion matrix) -> reports/results.md      CPU
  export      adapter -> merged fp16 (checked) -> GGUF Q4_K_M -> Modelfile          GPU
  verify      the GGUF in Ollama on 100 val clauses vs the transformers answers     GPU
  publish     GGUF + Modelfile + model card + scored runs -> HF Hub (private)       CPU
  publish_cards  refresh only the model cards, results.md and scored runs on the Hub
              (no GGUF, no GPU needed); HUB_PUBLIC=1 also makes both repos public  CPU

  production  everything, in one go: data -> train -> predict_ft on val and test ->
              evaluate -> export -> verify -> publish. Training takes ~14 h, more than
              one session: the first session trains until its time budget and stops;
              run the notebook again and it resumes from the Hub checkpoint, then does
              the rest. Every step skips what is already done. Needs HF_TOKEN.     GPU

Per-run settings (environment variables):
  STAGES      default "data,smoke"
  EVAL_SET    val (default), test or official_test, for the prediction stages
  LIMIT       first N clauses only, for a quick check of a prediction stage
  ADAPTER     for predict_ft: Hub repo id or folder (default outputs/lora/adapter)
              if that folder is missing (new session) predict_ft falls back to its latest
              checkpoint-N, then the Hub repo `train` pushed to (needs HF_TOKEN)
  FORCE_DATA  1 = rebuild the data even if it is current
  SWEEP_ID    for sweep: empty = create a new sweep (its id is printed and saved in
              reports/sweep/); ENTITY/PROJECT/ID = continue that sweep
  SWEEP_COUNT for sweep: at most this many trials in this session (default: as many as fit)
  HUB_PUBLIC  1 = publish / publish_cards make the GGUF and adapter repos public
  PRODUCTION_SETS  sets the production stage scores the fine-tuned model on (default
              "val,test"; add official_test for the 10,000-clause LexGLUE test, ~2 h)

Kaggle Secrets (Add-ons -> Secrets), all optional:
  GITHUB_TOKEN    only if the repo is private
  HF_TOKEN        model downloads; needed by `train` to push checkpoints (resume)
  WANDB_API_KEY   training curves in W&B; needed by `sweep`
  OPENAI_API_KEY  the `openai` stage

Results to keep (predictions, the review sheet) are zipped into
/kaggle/working/ledgar_outputs.zip at the end: download it and commit what you need.
"""
import base64
import json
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
EVAL_SET = os.environ.get("EVAL_SET", "val")
LIMIT = os.environ.get("LIMIT")
ADAPTER = os.environ.get("ADAPTER") or str(WORKDIR / "outputs" / "lora" / "adapter")
SWEEP_ID = os.environ.get("SWEEP_ID") or "new"
SWEEP_COUNT = os.environ.get("SWEEP_COUNT") or "99"
HUB_PUBLIC = ["--public"] if os.environ.get("HUB_PUBLIC") == "1" else []
PRODUCTION_SETS = [x.strip() for x in
                   (os.environ.get("PRODUCTION_SETS") or "val,test").split(",") if x.strip()]
SESSION_HOURS = 11.75     # Kaggle stops a session at 12 h
# when this session started: the sweep only starts a trial that fits before Kaggle's 12 h
os.environ.setdefault("SESSION_START", str(time.time()))

PY = sys.executable
VLLM_VENV = Path("/tmp/vllm-venv")          # vLLM pins its own torch: keep it apart
VLLM_PY = VLLM_VENV / "bin" / "python"
OLLAMA_URL = "http://127.0.0.1:11434"


def stage_commands(stage: str) -> list[list[str]]:
    m = lambda module, *args: [PY, "-m", module, *args]
    limit = ["--limit", LIMIT] if LIMIT else []
    return {
        # --tokenizer on: transformers is installed here, so the token checks must run
        "data": [m("ledgar_ft.data.pipeline", "--tokenizer", "on")],
        "review": [m("ledgar_ft.data.review")],
        "freeze": [m("ledgar_ft.data.freeze")],
        "smoke": [m("ledgar_ft.train.smoke_test")],
        "ollama": [m("ledgar_ft.eval.predict", "--backend", "ollama", "--set", EVAL_SET, *limit)],
        "vllm": [[str(VLLM_PY), "-m", "ledgar_ft.eval.vllm_predict", "--set", EVAL_SET, *limit]],
        "openai": [m("ledgar_ft.eval.predict", "--backend", "openai", "--set", EVAL_SET, *limit)],
        "encoder": [m("ledgar_ft.baselines.encoder", "--sets", EVAL_SET, *limit)],
        "train": [m("ledgar_ft.train.lora")],
        "sweep": [m("ledgar_ft.train.sweep", "agent", "--sweep-id", SWEEP_ID,
                    "--count", SWEEP_COUNT)],
        "predict_base": [m("ledgar_ft.eval.hf_predict", "--set", EVAL_SET, *limit)],
        "predict_ft": [m("ledgar_ft.eval.hf_predict", "--adapter", ADAPTER, "--set", EVAL_SET, *limit)],
        "evaluate": [m("ledgar_ft.eval.evaluate")],
        "export": [m("ledgar_ft.export.merge"), m("ledgar_ft.export.gguf"),
                   m("ledgar_ft.export.modelfile")],
        "verify": [m("ledgar_ft.export.verify")],
        "publish": [m("ledgar_ft.export.publish", *HUB_PUBLIC)],
        "publish_cards": [m("ledgar_ft.export.publish", "--cards-only", *HUB_PUBLIC)],
    }[stage]


ALL_STAGES = ["data", "review", "freeze", "smoke", "ollama", "vllm", "openai", "encoder", "train",
              "sweep", "predict_base", "predict_ft", "evaluate", "export", "verify", "publish",
              "publish_cards", "production"]
GPU_STAGES = {"smoke", "ollama", "vllm", "encoder", "train", "sweep", "predict_base", "predict_ft",
              "export", "verify", "production"}
# GPU stages that load a model with torch/vLLM: Ollama must not hold GPU memory then
TORCH_GPU_STAGES = GPU_STAGES - {"ollama", "verify", "production"}
# Stages whose failure doesn't make the later ones pointless: the run goes on without them
INDEPENDENT_STAGES = {"smoke", "ollama", "vllm", "openai", "encoder", "predict_base",
                      "predict_ft", "review"}
# Everything the processed data depends on: a new commit touching any of these rebuilds it.
DATA_SOURCES = ["data/raw", "data/review", "src/ledgar_ft/data", "src/ledgar_ft/prompts.py",
                "src/ledgar_ft/train/tokenization.py", "configs/data.yaml"]
PROCESSED = WORKDIR / "data" / "processed"
BUILT_FROM = PROCESSED / ".built_from"   # commit of DATA_SOURCES the data was built from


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
    """The Kaggle Secret first, fetched fresh on every run: an edited secret takes effect
    when the cell is rerun (os.environ still holds the value from the previous run in this
    kernel). The environment variable only when there is no Kaggle secret (local runs)."""
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret(name)
        if value:
            return value.strip()
    except Exception:
        pass  # not on Kaggle, or the secret isn't attached to this notebook
    return os.environ.get(name) or None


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


def ollama_up() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(OLLAMA_URL + "/api/version", timeout=2)
        return True
    except OSError:
        return False


def start_ollama() -> None:
    """Install Ollama (once per session) and start the server."""
    if not shutil.which("ollama"):
        run(["bash", "-c", "command -v zstd >/dev/null || (apt-get update -qq && "
             "apt-get install -y -qq zstd >/dev/null); curl -fsSL https://ollama.com/install.sh | sh"])
    if not ollama_up():
        log_file = open("/tmp/ollama.log", "w")
        subprocess.Popen(["ollama", "serve"], stdout=log_file, stderr=subprocess.STDOUT,
                         env={**os.environ, "OLLAMA_KEEP_ALIVE": "30m"})
        for _ in range(60):
            if ollama_up():
                break
            time.sleep(1)
        else:
            raise RuntimeError("ollama serve did not start; see /tmp/ollama.log")


def unload_ollama() -> None:
    """Unload every model Ollama holds on the GPUs. The server keeps a model loaded for
    OLLAMA_KEEP_ALIVE (30 min) after its last request, so an `ollama` or `verify` run
    earlier in this session would leave ~5.5 GB on GPU 0 and the next transformers stage
    (which plans for 13 GiB per GPU) runs out of memory."""
    import urllib.request
    if not ollama_up():
        return
    def call(path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(OLLAMA_URL + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"{}")
    try:
        loaded = [m["name"] for m in call("/api/ps").get("models", [])]
        for name in loaded:
            call("/api/generate", {"model": name, "keep_alive": 0})
        for _ in range(30):
            if not call("/api/ps").get("models"):
                break
            time.sleep(1)
        if loaded:
            print(f"unloaded from Ollama to free the GPUs: {', '.join(loaded)}", flush=True)
    except OSError as e:
        print(f"WARNING: could not unload Ollama models ({e}); stopping the server", flush=True)
        subprocess.run(["pkill", "-f", "ollama"], check=False)
        time.sleep(3)


def free_gpus() -> None:
    """Before a stage that loads a model with torch: unload Ollama, then show any process
    still holding GPU memory (another notebook cell, a stage killed halfway)."""
    unload_ollama()
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
    busy = [line.split(", ") for line in out.stdout.strip().splitlines() if line.strip()]
    busy = [(pid, name, int(mb)) for pid, name, mb in busy if mb.strip().isdigit() and int(mb) > 500]
    for pid, name, mb in busy:
        print(f"WARNING: process {pid} ({name}) holds {mb / 1024:.1f} GiB of GPU memory; the "
              "next stage may run out of memory. Restart the session (Run -> Restart & clear "
              "outputs) or stop that process.", flush=True)


def setup_ollama() -> None:
    """Ollama up, and the baseline model in eval.yaml pulled."""
    import yaml
    model = yaml.safe_load((WORKDIR / "configs" / "eval.yaml").read_text())["ollama"]["model"]
    start_ollama()
    run(["ollama", "pull", model])


def setup_vllm() -> None:
    """vLLM in its own virtualenv (first use per session takes a few minutes)."""
    if not VLLM_PY.exists():
        run([PY, "-m", "venv", str(VLLM_VENV)])
        run([str(VLLM_PY), "-m", "pip", "install", "-q", "vllm", "pyyaml"])
    run([str(VLLM_PY), "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], cwd=WORKDIR)


def check_openai() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("stage openai needs the Kaggle Secret OPENAI_API_KEY")


def check_wandb() -> None:
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("stage sweep needs the Kaggle Secret WANDB_API_KEY")


def check_hf() -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("this stage needs the Kaggle Secret HF_TOKEN (a write token)")


def check_hub_write() -> None:
    check_hf()
    run([PY, "-m", "ledgar_ft.hub"], cwd=WORKDIR)


SETUP = {"ollama": setup_ollama, "vllm": setup_vllm, "openai": check_openai,
         "sweep": check_wandb, "verify": start_ollama, "publish": check_hub_write,
         "publish_cards": check_hub_write,
         "train": lambda: check_hub_write() if os.environ.get("HF_TOKEN") else None}


def zip_outputs() -> None:
    """Predictions, scores and the review sheet in one file to download."""
    import zipfile
    paths = [p for pattern in ("reports/runs/*/*.json*", "reports/runs/*/*.csv",
                               "reports/results.md", "reports/model_card.md",
                               "reports/sweep/*/*", "outputs/gguf/Modelfile",
                               "outputs/lora/training_complete.json",
                               "data/review/*.csv", "data/frozen.json",
                               "data/processed/data_report.json",
                               "data/processed/label_changes.jsonl")
             for p in WORKDIR.glob(pattern)]
    if not paths:
        return
    out = WORKDIR.parent / "ledgar_outputs.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, p.relative_to(WORKDIR))
    print(f"{len(paths)} result files zipped to {out} (download it from the Output panel)")


def data_commit() -> str:
    """Last commit that changed any of DATA_SOURCES."""
    out = subprocess.run(["git", "log", "-1", "--format=%h", "--", *DATA_SOURCES],
                         cwd=WORKDIR, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def data_stale() -> str | None:
    """Why the data stage must run, or None if data/processed can be reused."""
    chat = [PROCESSED / f"{s}_chat.jsonl" for s in ("train", "val", "test", "official_test")]
    report = PROCESSED / "data_report.json"
    if not all(p.exists() for p in chat):
        return "data/processed is not built"
    if not report.exists():
        return "no data_report.json (built before validation existed, or validation crashed)"
    if json.loads(report.read_text()).get("status") != "ok":
        return "the last validation failed"
    if any(p.stat().st_mtime > report.stat().st_mtime for p in chat):
        return "chat files changed after validation"
    built = BUILT_FROM.read_text().strip() if BUILT_FROM.exists() else "unknown"
    if built != data_commit():
        return f"data code changed (built from {built}, now {data_commit()})"
    return None


def run_data_stage(env: dict) -> None:
    reason = "FORCE_DATA=1" if FORCE_DATA else data_stale()
    if reason is None:
        log(f"stage data: data/processed is validated and built from {data_commit()}, "
            "skipping (FORCE_DATA=1 to rebuild)")
        return
    log(f"stage data: rebuilding, {reason}")
    for cmd in stage_commands("data"):
        run(cmd, cwd=WORKDIR, env=env)
    BUILT_FROM.write_text(data_commit() + "\n")


def hours_left() -> float:
    return SESSION_HOURS - (time.time() - float(os.environ["SESSION_START"])) / 3600


def training_finished(env: dict) -> bool:
    code = ("import sys; from ledgar_ft.config import load_config, resolve; "
            "from ledgar_ft.train.lora import hub_repo, training_done; "
            "c = load_config('train')['run']; "
            "sys.exit(0 if training_done(resolve(c['output_dir']), hub_repo(c['hub_repo'])) else 3)")
    return subprocess.run([PY, "-c", code], cwd=WORKDIR, env=env).returncode == 0


def production(env: dict) -> None:
    """data -> train -> predict_ft (PRODUCTION_SETS) -> evaluate -> export -> verify -> publish.
    Rerunnable: each step skips finished work; a step that would not fit in what is left
    of the session is left for the next run."""
    check_hf()
    t0 = time.time()
    log("production: Hugging Face token check (can it create and write the model repos?)")
    run([PY, "-m", "ledgar_ft.hub"], cwd=WORKDIR, env=env)
    run_data_stage(env)

    log("production: train (resumes from the Hub checkpoint; skipped when already done)")
    free_gpus()                   # a rerun in the same session: `verify` left Ollama loaded
    run(stage_commands("train")[0], cwd=WORKDIR, env=env)
    if not training_finished(env):
        log("PRODUCTION PAUSED: training stopped at this session's time budget; the checkpoint "
            "is on the Hugging Face Hub. Run this notebook again (Save Version -> Save & Run "
            "All): it resumes training, then predicts, exports and publishes.")
        return

    # (step name, command, hours it needs at most)
    m = lambda module, *args: [PY, "-m", module, *args]
    steps = [(f"predict_ft on {name}",
              m("ledgar_ft.eval.hf_predict", "--adapter", ADAPTER, "--set", name),
              2.5 if name == "official_test" else 0.6) for name in PRODUCTION_SETS]
    steps += [("evaluate", m("ledgar_ft.eval.evaluate"), 0.1),
              ("export: merge", m("ledgar_ft.export.merge"), 1.6),
              ("export: gguf", m("ledgar_ft.export.gguf"), None),
              ("export: modelfile", m("ledgar_ft.export.modelfile"), None),
              ("verify", m("ledgar_ft.export.verify"), 0.5),
              ("evaluate (with the GGUF run)", m("ledgar_ft.eval.evaluate"), 0.1),
              ("publish", m("ledgar_ft.export.publish"), 0.4)]
    gguf_done = False
    for name, cmd, need in steps:
        if name.startswith("export") and gguf_done:
            continue
        if name == "export: merge" and exported_gguf().exists() \
                and (exported_gguf().parent / "Modelfile").exists():
            log(f"production: {exported_gguf().name} already exported in this session, skipping")
            gguf_done = True
            continue
        if need is not None and hours_left() < need:
            log(f"PRODUCTION PAUSED before {name}: {hours_left():.1f} h left in this session, "
                f"it needs up to {need:.1f} h. Run this notebook again to finish (training is "
                "done and on the Hub, it will not run again).")
            return
        if name == "verify":
            start_ollama()
        log(f"production: {name}")
        run(cmd, cwd=WORKDIR, env=env)
    log(f"PRODUCTION DONE in {(time.time() - t0) / 3600:.1f} h: results in reports/results.md, "
        "model card in reports/model_card.md, GGUF + Modelfile in outputs/gguf and on the Hub")


def exported_gguf() -> Path:
    import yaml
    cfg = yaml.safe_load((WORKDIR / "configs" / "export.yaml").read_text())
    return WORKDIR / cfg["gguf_dir"] / f"{cfg['gguf_name']}-{cfg['quant']}.gguf"


def main() -> None:
    start = time.time()
    token = kaggle_secret("GITHUB_TOKEN")
    for name in ("HF_TOKEN", "WANDB_API_KEY", "OPENAI_API_KEY"):
        value = kaggle_secret(name)
        if value:
            os.environ[name] = value

    sync_repo(token)
    install()
    n_gpu = show_gpus()

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    stages = [s.strip() for s in STAGES if s.strip()]
    for stage in stages:                 # check them all before spending any GPU time
        if stage not in ALL_STAGES:
            raise ValueError(f"unknown stage {stage!r}; choose from {ALL_STAGES}")
        if stage in GPU_STAGES and n_gpu == 0:
            raise RuntimeError(f"stage {stage!r} needs a GPU: Settings -> Accelerator -> GPU T4 x2")
    failed = []
    for stage in stages:
        t = time.time()
        try:
            if stage == "data":
                run_data_stage(env)
            elif stage == "production":
                production(env)
            else:
                log(f"stage {stage}" + (f" on {EVAL_SET}" if stage in (
                    "ollama", "vllm", "openai", "encoder", "predict_base", "predict_ft") else ""))
                if stage in TORCH_GPU_STAGES:
                    free_gpus()
                if stage in SETUP:
                    SETUP[stage]()
                for cmd in stage_commands(stage):
                    run(cmd, cwd=WORKDIR, env=env)
        except Exception as e:
            if stage not in INDEPENDENT_STAGES:
                raise
            # one baseline failing must not throw away the GPU time of the ones after it
            failed.append(stage)
            log(f"STAGE {stage} FAILED after {time.time() - t:.0f}s, going on with the next "
                f"stages:\n{e}")
            continue
        finally:
            zip_outputs()              # keep what finished, even when a later step fails
        print(f"stage {stage} done in {time.time() - t:.0f}s", flush=True)

    if failed:
        raise RuntimeError(f"these stages failed (their errors are above): {', '.join(failed)}; "
                           f"the others finished in {time.time() - start:.0f}s and their results "
                           "are in ledgar_outputs.zip")
    log(f"all done in {time.time() - start:.0f}s | repo at {WORKDIR}")


main()
