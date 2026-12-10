"""Baseline in vLLM: the qwen3:8b model (HF fp16 weights, Qwen/Qwen3-8B), batched.

    python -m ledgar_ft.eval.vllm_predict --set val          (Kaggle T4 x2)

Two passes over the whole set, both greedy with thinking off: free (the prompt only;
counts invalid answers) and guided (vLLM structured outputs, `choice` = the 100 labels,
so the answer is exactly one label). predicted is the free answer where that is a label
(greedy guided decoding returns the same) and the guided answer elsewhere. Confidence is
from the raw logprobs of the label tokens.

vLLM is installed in its own virtualenv by the Kaggle bootstrap (stage `vllm`), because
it pins its own torch. This file imports only the standard library, vllm and this
package's light modules.

Ollama runs the Q4_K_M GGUF and vLLM the fp16 weights: same model, different precision.
vLLM batches requests, so latency per request is not comparable with Ollama's; run.json
records throughput (clauses per second) instead.
"""
import argparse
import sys
import time

from ledgar_ft.config import load_config
from ledgar_ft.eval.predict import Completion, Run, load_set, prediction, print_summary, slug


def guided_params(labels: list[str]) -> dict:
    """SamplingParams kwargs that restrict the answer to one label, across vLLM versions."""
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return {"structured_outputs": StructuredOutputsParams(choice=labels)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return {"guided_decoding": GuidedDecodingParams(choice=labels)}


def completions(outputs) -> list[Completion]:
    out = []
    for o in outputs:
        c = o.outputs[0]
        tokens = None
        if c.logprobs:
            tokens = [(lp[t].decoded_token or "", lp[t].logprob) for t, lp in zip(c.token_ids, c.logprobs)]
        out.append(Completion(text=c.text, tokens=tokens, input_tokens=len(o.prompt_token_ids),
                              output_tokens=len(c.token_ids)))
    return out


def main(argv: list[str] | None = None) -> int:
    from vllm import LLM, SamplingParams

    cfg = load_config("eval")
    vcfg = cfg["vllm"]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default="val", choices=list(cfg["sets"]))
    ap.add_argument("--model", default=vcfg["model"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--name")
    args = ap.parse_args(argv)

    records, labels = load_set(args.set, args.limit)
    name = args.name or f"vllm-{slug(args.model)}-{args.set}" + (
        f"-first{args.limit}" if args.limit else "")
    run = Run(name, {"backend": "vllm", "model": args.model, "set": args.set,
                     "mode": "free + guided choice", "dtype": vcfg["dtype"]})
    todo = run.todo(records)
    if not todo:
        print_summary(run.finish())
        return 0

    llm = LLM(model=args.model, dtype=vcfg["dtype"], tensor_parallel_size=vcfg["tensor_parallel_size"],
              max_model_len=vcfg["max_model_len"], gpu_memory_utilization=vcfg["gpu_memory_utilization"],
              enable_prefix_caching=True, seed=0)
    conversations = [r["messages"][:2] for r in todo]
    base = dict(temperature=0.0, max_tokens=cfg["max_new_tokens"], logprobs=1, seed=0)
    timings = {}
    passes = {}
    for label, params in (("free", SamplingParams(**base)),
                          ("guided", SamplingParams(**base, **guided_params(labels)))):
        t = time.time()
        outputs = llm.chat(conversations, params, use_tqdm=True,
                           chat_template_kwargs={"enable_thinking": False})
        timings[label] = time.time() - t
        passes[label] = completions(outputs)
        print(f"{label}: {len(todo)} clauses in {timings[label]:.0f}s "
              f"({len(todo) / timings[label]:.1f}/s)")
    run.write([prediction(r, labels, f, g) | {"latency_s": None}
               for r, f, g in zip(todo, passes["free"], passes["guided"])])
    print_summary(run.finish({"throughput_per_s": round(len(todo) / timings["guided"], 2),
                              "pass_seconds": {k: round(v, 1) for k, v in timings.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
