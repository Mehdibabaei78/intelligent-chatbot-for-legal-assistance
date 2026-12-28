"""OpenAI-compatible chat-completions client (OpenAI, Groq, Together, Ollama, vLLM...)."""
from __future__ import annotations

import os
import time

import httpx

from src.llm.base import LLMClient, LLMNotConfiguredError, LLMProviderError, LLMResponse, LLMTimeoutError


class OpenAICompatibleLLM(LLMClient):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 700,
        timeout_seconds: float = 20.0,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key if api_key is not None else os.getenv(api_key_env, "").strip()
        self.name = f"openai_compatible:{model}"

    def _require_key(self) -> str:
        if not self._api_key:
            raise LLMNotConfiguredError(f"Environment variable {self.api_key_env} is not set.")
        return self._api_key

    def generate(self, prompt: str) -> LLMResponse:
        key = self._require_key()
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("LLM request timed out.") from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"LLM request failed: {type(exc).__name__}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            # Never include headers or keys in the error message.
            raise LLMProviderError(f"LLM provider returned HTTP {resp.status_code}.")
        try:
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("LLM provider returned an unexpected response shape.") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMProviderError("LLM provider returned an empty response.")
        return LLMResponse(text=text, model=self.model, latency_ms=latency_ms)
