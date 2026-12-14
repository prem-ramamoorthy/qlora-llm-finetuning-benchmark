"""Ollama /api/chat client: greedy, thinking off, logprobs on.

Constrained requests pass `format` = {"type": "string", "enum": labels}: the answer must
be one label as a bare JSON string ("Notices"). Ollama returns the raw (unconstrained)
logprob of each generated token, so the forced quote shows up as a very unlikely token;
label_confidence() only counts the tokens that overlap the label itself.
"""
import json
import time
import urllib.error
import urllib.request

from ledgar_ft.eval.predict import Completion


class OllamaClient:
    def __init__(self, host: str, model: str, num_ctx: int, max_new_tokens: int,
                 timeout_s: float):
        self.url = host.rstrip("/") + "/api/chat"
        self.model, self.num_ctx, self.max_new_tokens = model, num_ctx, max_new_tokens
        self.timeout_s = timeout_s

    def complete(self, messages: list[dict], labels: list[str], constrained: bool) -> Completion:
        body = {
            "model": self.model, "messages": messages, "stream": False, "think": False,
            "logprobs": True, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 0, "num_ctx": self.num_ctx,
                        "num_predict": self.max_new_tokens},
        }
        if constrained:
            body["format"] = {"type": "string", "enum": labels}
        t = time.time()
        for attempt in range(3):
            req = urllib.request.Request(self.url, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    out = json.load(resp)
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")
                # a model without a thinking template (our fine-tuned GGUF) may refuse the
                # `think` field even when it is false: send the request without it
                if e.code == 400 and "think" in detail and "think" in body:
                    del body["think"]
                    continue
                raise RuntimeError(f"Ollama at {self.url} refused the request "
                                   f"({e.code}): {detail}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == 2:
                    raise RuntimeError(f"Ollama at {self.url} failed: {e}. Is `ollama serve` "
                                       f"running and `{self.model}` pulled?") from e
                time.sleep(5 * (attempt + 1))
        latency = time.time() - t
        logprobs = out.get("logprobs") or []
        return Completion(
            text=out["message"]["content"],
            tokens=[(x["token"], x["logprob"]) for x in logprobs] or None,
            input_tokens=out.get("prompt_eval_count"), output_tokens=out.get("eval_count"),
            latency_s=round(latency, 3),
            extra={"load_s": out.get("load_duration", 0) / 1e9},
        )
