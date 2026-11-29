from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Any

import httpx

from aras_text2sql.config import load


class DownstreamError(Exception):
    """Classify model-service failures without copying sensitive response details."""

    def __init__(self, message, *, status_code=None, service="", unavailable=False, timeout=False):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.service = service
        self.unavailable = unavailable
        self.timeout = timeout

def _default_chat_model() -> str:
    return load()["chat_model"]


_model_override: contextvars.ContextVar[str] = contextvars.ContextVar(
    "data_chat_model", default=""
)


@contextmanager
def use_chat_model(name: str | None):
    token = _model_override.set(str(name or "").strip())
    try:
        yield
    finally:
        _model_override.reset(token)


class RouterClient:
    """Client for aras-ai-router (:8101). Does not modify Router."""

    def __init__(self, *, base_url: str, token: str, connect_timeout=5, read_timeout=120, max_retries=0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = httpx.Timeout(float(read_timeout), connect=float(connect_timeout))
        self.max_retries = max_retries

    def chat(
        self,
        *,
        prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model or _model_override.get() or _default_chat_model(),
            "messages": [{"role": "user", "content": prompt}],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        # Rayen thinking models reject or stall on a small max_tokens budget.
        if max_tokens is not None and int(max_tokens) >= 1024:
            kwargs["max_tokens"] = int(max_tokens)

        from openai import APIConnectionError, APIStatusError, APITimeoutError

        client = self._openai()
        try:
            completion = client.chat.completions.create(**kwargs)
        except (APITimeoutError, APIConnectionError, APIStatusError) as exc:
            self._raise_router(exc)
        payload = completion.model_dump()
        if not isinstance(payload, dict):
            raise DownstreamError(
                "Router returned a malformed response.",
                service="Router",
            )
        return payload

    def _openai(self):
        from openai import OpenAI
        if not self.token:
            raise DownstreamError(
                "Router API key is not configured.",
                service="Router",
                unavailable=True,
            )
        return OpenAI(
            api_key=self.token,
            base_url=f"{self.base_url}/api/v1",
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def _raise_router(self, exc: Exception) -> None:
        from openai import APIConnectionError, APIStatusError, APITimeoutError
        if isinstance(exc, APITimeoutError):
            raise DownstreamError(
                "Router request timed out.",
                service="Router",
                timeout=True,
                unavailable=True,
            ) from exc
        if isinstance(exc, APIConnectionError):
            raise DownstreamError(
                "Router is unavailable.",
                service="Router",
                unavailable=True,
            ) from exc
        status_code = getattr(exc, "status_code", None)
        detail = f" HTTP {status_code}" if status_code else ""
        raise DownstreamError(
            f"Router request failed.{detail}".strip(),
            status_code=status_code,
            service="Router",
            unavailable=bool(status_code and status_code >= 500),
        ) from exc

    @staticmethod
    def _message_text(message: dict | None) -> str:
        if not isinstance(message, dict):
            return ""
        for key in ("content", "reasoning", "reasoning_content"):
            val = message.get(key)
            if isinstance(val, str) and val.strip():
                return val
            if not isinstance(val, list):
                continue
            parts: list[str] = []
            for part in val:
                if isinstance(part, dict):
                    parts.append(str(part.get("text") or part.get("content") or ""))
                else:
                    parts.append(str(part))
            joined = "".join(parts).strip()
            if joined:
                return joined
        return ""

    @classmethod
    def extract_answer(cls, payload: dict) -> str:
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                text = cls._message_text(message if isinstance(message, dict) else None)
                if text:
                    return text
                raw = first.get("text")
                if isinstance(raw, str) and raw.strip():
                    return raw
        for key in ("output_text", "answer"):
            raw = payload.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw
        raise DownstreamError(
            "Router returned a malformed response.",
            service="Router",
        )

    def complete(self, prompt: str, **kwargs) -> str:
        return self.extract_answer(self.chat(prompt=prompt, **kwargs))
