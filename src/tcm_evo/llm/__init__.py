from __future__ import annotations

from .client import LLMClient, LLMTransportError
from .mock import MockLLM


def make_llm(cfg, cache_path):
    return MockLLM(cfg.llm) if cfg.llm.provider == "mock" else LLMClient(cfg.llm, cache_path)


__all__ = ["LLMClient", "LLMTransportError", "MockLLM", "make_llm"]
