"""
One direct Chat Completions API client. No agents, tools or fine-tuning.
"""

import time
import httpx

class DownstreamError(RuntimeError):
    """Infrastructure error. The experiment pauses instead of treating it as wrong SQL."""

class RouterClient:
    def __init__(self, base_url, api_key, *, timeout=120, connect_timeout=5):
        base = base_url.rstrip("/")
        self.url = (base if base.endswith("/api/v1") or base.endswith("/v1")
                    else base + "/api/v1") + "/chat/completions"
        self.client = httpx.Client(
            headers={"Authorization": "Bearer " + api_key},
            timeout=httpx.Timeout(timeout, connect=connect_timeout),
            trust_env=False,  # send requests directly to the explicit Router endpoint
        )

    def close(self):
        self.client.close()

    def request(self, model, prompt, temperature, max_tokens):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "max_tokens": max_tokens}
        # None deliberately means omit this parameter, for routers that manage it.
        if max_tokens is None:
            del body["max_tokens"]
        start = time.perf_counter()
        try:
            r = self.client.post(self.url, json=body)
            r.raise_for_status()
            payload = r.json()
            choice = payload["choices"][0]
            message = choice["message"]
            answer = message.get("content") or ""
            if isinstance(answer, list):
                answer = "".join(str(p.get("text", "")) for p in answer if isinstance(p, dict))
            if not isinstance(answer, str):
                raise ValueError("Non-text response")
        except httpx.HTTPStatusError as exc:
            raise DownstreamError(f"Router HTTP {exc.response.status_code}") from None
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise DownstreamError(f"Router response failed: {type(exc).__name__}") from None
        usage = payload.get("usage") or {}
        return {"answer": answer, "response": payload, "usage": usage,
                "duration_seconds": time.perf_counter()-start,
                "finish_reason": choice.get("finish_reason"), "returned_model": payload.get("model")}
