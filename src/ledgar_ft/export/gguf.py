"""Merged fp16 weights -> GGUF -> quantized GGUF, with llama.cpp.

    python -m ledgar_ft.export.gguf [--merged /tmp/ledgar-export/merged] [--quant Q4_K_M]

1. llama.cpp at the release tag in configs/export.yaml: clone, then build only
   `llama-quantize` (CPU, no CUDA, no curl; ~3-5 min once per session).
2. convert_hf_to_gguf.py: merged folder -> f16 GGUF in work_dir. It uses the gguf-py
   package from the same checkout, so nothing is pip-installed into the Kaggle Python.
3. llama-quantize: f16 -> Q4_K_M in gguf_dir (outputs/gguf, ~5 GB).

Disk: the merged folder and the f16 GGUF are ~16.4 GB each. When the disk can't hold both,
the conversion writes Q8_0 (~8.7 GB) instead and quantizes from that (--allow-requantize).
The merged folder is deleted after a successful conversion (--keep-merged to keep it), the
intermediate GGUF after quantization.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ledgar_ft.config import load_config, resolve

GB = 1024 ** 3


def sh(cmd: list[str], cwd: Path | None = None) -> None:
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def folder_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def free_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


def llama_cpp(cfg: dict) -> tuple[Path, Path]:
    """(convert_hf_to_gguf.py, llama-quantize), cloning and building when missing."""
    d = Path(cfg["dir"])
    convert, quantize = d / "convert_hf_to_gguf.py", d / "build" / "bin" / "llama-quantize"
    if not convert.exists():
        if d.exists():
            shutil.rmtree(d)
        sh(["git", "clone", "--depth", "1", "--branch", cfg["ref"], cfg["repo"], d])
    if not quantize.exists():
        cmake = shutil.which("cmake")
        if not cmake:
            sh([sys.executable, "-m", "pip", "install", "-q", "cmake"])
            cmake = shutil.which("cmake") or str(Path(sys.executable).parent / "cmake")
        t = time.time()
        sh([cmake, "-S", d, "-B", d / "build", "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=OFF", "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF"])
        sh([cmake, "--build", d / "build", "--config", "Release", "--target", "llama-quantize",
            "-j", str(os.cpu_count() or 2)])
        print(f"llama-quantize built in {time.time() - t:.0f}s", flush=True)
    return convert, quantize


def export(merged: Path, out: Path, quant: str, cfg: dict, keep_merged: bool = False) -> Path:
    if not (merged / "config.json").exists():
        sys.exit(f"GGUF EXPORT STOPPED: no merged model in {merged}: run "
                 "`python -m ledgar_ft.export.merge` first")
    convert, quantize = llama_cpp(cfg["llama_cpp"])
    work = resolve(cfg["work_dir"])
    size = folder_size(merged)
    # f16 GGUF is about the size of the fp16 safetensors; keep a 2 GB margin
    outtype = "f16" if free_bytes(work) > size + 2 * GB else "q8_0"
    if outtype != "f16":
        print(f"WARNING: {free_bytes(work) / GB:.1f} GB free in {work}, the f16 GGUF needs "
              f"~{size / GB:.1f} GB: converting to Q8_0 and quantizing from that")
    mid = work / f"{cfg['gguf_name']}-{outtype}.gguf"
    t = time.time()
    sh([sys.executable, convert, merged, "--outtype", outtype, "--outfile", mid])
    print(f"converted to {mid.name} ({mid.stat().st_size / GB:.1f} GB) in {time.time() - t:.0f}s")
    if not keep_merged:
        shutil.rmtree(merged)
        print(f"deleted {merged}")

    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    sh([quantize, *(["--allow-requantize"] if outtype != "f16" else []), mid, out, quant,
        str(os.cpu_count() or 2)])
    mid.unlink()
    print(f"quantized to {out} ({out.stat().st_size / GB:.2f} GB) in {time.time() - t:.0f}s")
    return out


def gguf_path(cfg: dict, quant: str | None = None) -> Path:
    return resolve(cfg["gguf_dir"]) / f"{cfg['gguf_name']}-{quant or cfg['quant']}.gguf"


def main(argv: list[str] | None = None) -> int:
    cfg = load_config("export")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--merged", type=Path, default=resolve(cfg["work_dir"]) / "merged")
    ap.add_argument("--quant", default=cfg["quant"])
    ap.add_argument("--out", type=Path, help="default: <gguf_dir>/<gguf_name>-<quant>.gguf")
    ap.add_argument("--keep-merged", action="store_true")
    args = ap.parse_args(argv)
    out = args.out or gguf_path(cfg, args.quant)
    export(args.merged, out, args.quant, cfg, args.keep_merged)
    print(f"\nGGUF DONE: {out}\nnext: python -m ledgar_ft.export.modelfile")
    return 0


if __name__ == "__main__":
    sys.exit(main())
