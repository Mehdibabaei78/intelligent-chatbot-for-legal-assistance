"""Create the configured LLM client."""
from __future__ import annotations

from src.config import llm_api_key
from src.llm.base import LLMClient, LLMNotConfiguredError
from src.llm.mock import MockLLM
from src.llm.openai_compatible import OpenAICompatibleLLM


def create_llm(cfg: dict) -> LLMClient:
    """Return a client for cfg['llm']['provider'] ('mock' or 'openai_compatible')."""
    llm_cfg = cfg["llm"]
    provider = str(llm_cfg.get("provider", "mock")).lower()
    if provider == "mock":
        return MockLLM()
    if provider in {"openai_compatible", "openai", "ollama", "groq", "together"}:
        key_env = llm_cfg.get("api_key_env", "OPENAI_API_KEY")
        if not llm_api_key(cfg):
            raise LLMNotConfiguredError(
                f"llm.provider is '{provider}' but env var {key_env} is empty. "
                "Set it in .env or switch llm.provider to 'mock'."
            )
        return OpenAICompatibleLLM(
            base_url=llm_cfg["base_url"],
            model=llm_cfg["model"],
            api_key_env=key_env,
            temperature=float(llm_cfg.get("temperature", 0.0)),
            max_tokens=int(llm_cfg.get("max_tokens", 700)),
            timeout_seconds=float(llm_cfg.get("timeout_seconds", 20.0)),
        )
    raise ValueError(f"Unknown llm.provider: {provider!r}")
