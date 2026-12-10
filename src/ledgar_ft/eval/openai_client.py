"""OpenAI Chat Completions client (GPT-4o), standard library only.

The API key comes from the OPENAI_API_KEY environment variable and is never written to
disk. Each request logs input, cached input and output tokens (the cost model) and its
latency. Constrained requests use structured outputs: a strict JSON schema whose only
field, `label`, is an enum of the 100 clause types. Retries on 429 and 5xx with backoff.
"""
import json
import os
import time
import urllib.error
import urllib.request

from ledgar_ft.eval.predict import Completion


def label_schema(labels: list[str]) -> dict:
    return {"type": "json_schema", "json_schema": {
        "name": "clause_type", "strict": True,
        "schema": {"type": "object", "properties": {"label": {"type": "string", "enum": labels}},
                   "required": ["label"], "additionalProperties": False}}}


class OpenAIClient:
    def __init__(self, base_url: str, model: str, max_new_tokens: int, timeout_s: float):
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise SystemExit("OPENAI_API_KEY is not set")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_new_tokens, self.timeout_s = model, max_new_tokens, timeout_s

    def request_body(self, messages: list[dict], labels: list[str], constrained: bool) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": 0, "seed": 0,
                "max_completion_tokens": self.max_new_tokens, "logprobs": True}
        if constrained:
            body["response_format"] = label_schema(labels)
        return body

    def complete(self, messages: list[dict], labels: list[str], constrained: bool) -> Completion:
        data = json.dumps(self.request_body(messages, labels, constrained)).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}
        for attempt in range(6):
            t = time.time()
            try:
                req = urllib.request.Request(self.url, data, headers)
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    out = json.load(resp)
                latency = time.time() - t
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                    raise RuntimeError(f"OpenAI API {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == 5:
                    raise RuntimeError(f"OpenAI API unreachable: {e}") from e
            time.sleep(min(60, 2 ** attempt))
        choice, usage = out["choices"][0], out.get("usage", {})
        content = (choice.get("logprobs") or {}).get("content") or []
        return Completion(
            text=choice["message"].get("content") or "",
            tokens=[(x["token"], x["logprob"]) for x in content] or None,
            input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
            cached_input_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            latency_s=round(latency, 3),
            extra={"model_version": out.get("model"), "finish_reason": choice.get("finish_reason")},
        )
