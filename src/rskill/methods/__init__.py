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
from .diffskill import (
    DEFAULT_SYNONYM_TABLE_PATH,
    DIFFSKILL_METHODS,
    DIFFSKILL_VARIANT_CONFIGS,
    WILSON_Z_95,
    DiffSkill,
    DiffSkillAgent,
    DiffSkillLibrary,
    OpStats,
    RevealedDraftRecord,
    SkillOp,
    SkillRationale,
    SkillStats,
    SkillTrigger,
    TriggerSynonymTable,
    VerifierConfig,
    apply_ops_programmatically,
    build_diffskill_agent,
    compute_residual_diff,
    expand_synonym_table_with_llm,
    load_d0_cache_jsonl,
    load_herb_efficacy_categories,
    match_trigger,
    verify_skill_candidate,
    verify_trigger_grounding,
    wilson_lower_bound,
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
    if name in DIFFSKILL_VARIANT_CONFIGS:
        return build_diffskill_agent(name, llm_client, normalizer=normalizer, embedder=embedder, **kwargs)
    if name not in METHOD_REGISTRY:
        raise KeyError(
            f"Unknown evolving method: {name!r}. Valid: {list(METHOD_REGISTRY) + list(DIFFSKILL_VARIANT_CONFIGS)}"
        )
    cls = METHOD_REGISTRY[name]
    if name == "reasoning_bank":
        return cls(llm_client, normalizer=normalizer, embedder=embedder, **kwargs)
    return cls(llm_client, normalizer=normalizer, **kwargs)


__all__ = [
    "GENERAL_METHODS",
    "DIFFSKILL_METHODS",
    "DIFFSKILL_VARIANT_CONFIGS",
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
    "DiffSkillAgent",
    "DiffSkillLibrary",
    "DiffSkill",
    "SkillTrigger",
    "SkillRationale",
    "SkillOp",
    "OpStats",
    "SkillStats",
    "RevealedDraftRecord",
    "VerifierConfig",
    "WILSON_Z_95",
    "DEFAULT_SYNONYM_TABLE_PATH",
    "TriggerSynonymTable",
    "wilson_lower_bound",
    "expand_synonym_table_with_llm",
    "verify_trigger_grounding",
    "match_trigger",
    "compute_residual_diff",
    "apply_ops_programmatically",
    "verify_skill_candidate",
    "load_herb_efficacy_categories",
    "load_d0_cache_jsonl",
    "build_diffskill_agent",
    "build_evolving_method",
]
