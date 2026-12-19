"""Faithful implementations of 8 general self-evolution / memory methods."""
from __future__ import annotations

from typing import Any

from ..data import HerbNormalizer
from .ace import ACEAgent
from .base import (
    Embedder,
    EvolvingAgent,
    HTTPEmbedder,
    LocalSentenceTransformerEmbedder,
    TfidfSVDEmbedder,
    estimate_tokens,
)
from .dynamic_cheatsheet import DynamicCheatsheetAgent
from .expel import ExpeLAgent
from .htt import HtTAgent
from .hypogenic import HypoGeniCAgent
from .reasoning_bank import ReasoningBankAgent
from .star_rationale import STaRRationaleAgent
from .training_free_grpo import TrainingFreeGRPOAgent

GENERAL_METHODS: tuple[str, ...] = (
    "star_rationale",
    "expel",
    "dynamic_cheatsheet",
    "ace",
    "hypogenic",
    "htt",
    "training_free_grpo",
    "reasoning_bank",
)

METHOD_REGISTRY: dict[str, type[EvolvingAgent]] = {
    "star_rationale": STaRRationaleAgent,
    "expel": ExpeLAgent,
    "dynamic_cheatsheet": DynamicCheatsheetAgent,
    "ace": ACEAgent,
    "hypogenic": HypoGeniCAgent,
    "htt": HtTAgent,
    "training_free_grpo": TrainingFreeGRPOAgent,
    "reasoning_bank": ReasoningBankAgent,
}


def build_evolving_method(
    name: str,
    llm_client,
    *,
    normalizer: HerbNormalizer | None = None,
    embedder: Embedder | None = None,
    **kwargs: Any,
) -> EvolvingAgent:
    if name not in METHOD_REGISTRY:
        raise KeyError(f"Unknown evolving method: {name!r}. Valid: {list(METHOD_REGISTRY)}")
    cls = METHOD_REGISTRY[name]
    if name == "reasoning_bank":
        return cls(llm_client, normalizer=normalizer, embedder=embedder, **kwargs)
    return cls(llm_client, normalizer=normalizer, **kwargs)


__all__ = [
    "GENERAL_METHODS",
    "METHOD_REGISTRY",
    "Embedder",
    "EvolvingAgent",
    "HTTPEmbedder",
    "LocalSentenceTransformerEmbedder",
    "TfidfSVDEmbedder",
    "estimate_tokens",
    "STaRRationaleAgent",
    "ExpeLAgent",
    "DynamicCheatsheetAgent",
    "ACEAgent",
    "HypoGeniCAgent",
    "HtTAgent",
    "TrainingFreeGRPOAgent",
    "ReasoningBankAgent",
    "build_evolving_method",
]
