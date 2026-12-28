"""LLM client interface and error types."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class LLMError(Exception):
    """Base class for LLM provider errors."""


class LLMTimeoutError(LLMError):
    """The LLM call timed out."""


class LLMProviderError(LLMError):
    """The LLM provider returned an error or an unusable response."""


class LLMNotConfiguredError(LLMError):
    """A real provider was requested but no API key is configured."""


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_ms: float = 0.0


class LLMClient(ABC):
    """Minimal interface every LLM provider implements."""

    name: str = "base"

    @abstractmethod
    def generate(self, prompt: str) -> LLMResponse:
        """Return the model's text answer for one prompt."""
        raise NotImplementedError
