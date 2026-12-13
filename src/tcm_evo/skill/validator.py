from __future__ import annotations

import math
import re

from ..types import SkillCard

SKILL_KINDS = {"syndrome", "doctrine", "herb_rule"}

COPY_PATTERN = re.compile(
    r"相似.{0,6}(?:医案|病例)|(?:检索|照抄|复制|沿用).{0,8}(?:医案|病例|原方)|"
    r"(?:医案|病例).{0,6}(?:检索|照抄|复制)|case[ -]?(?:rag|retriev)|copy.{0,10}(?:case|prescription)",
    re.IGNORECASE,
)


def contains_case_copy(value: object) -> bool:
    if isinstance(value, dict):
        return any(contains_case_copy(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_case_copy(item) for item in value)
    return isinstance(value, str) and COPY_PATTERN.search(value) is not None


def text_length(value: object) -> int:
    if isinstance(value, dict):
        return sum(text_length(item) for item in value.values())
    if isinstance(value, list):
        return sum(map(text_length, value))
    return len(value) if isinstance(value, str) else 0


def validate_card(card: SkillCard, lexicon, max_chars: int = 800,
                  allowed_evidence: set[str] | None = None,
                  max_trigger_chars: int = 60) -> None:
    if contains_case_copy(card.body()):
        raise ValueError("skill contains a forbidden case-copy strategy")
    if card.kind not in SKILL_KINDS:
        raise ValueError(f"invalid skill kind: {card.kind}")
    max_triggers = 6 if card.kind == "syndrome" else 3 if card.kind == "herb_rule" else 2
    if not isinstance(card.trigger, list) or not 1 <= len(card.trigger) <= max_triggers:
        raise ValueError(f"trigger must contain one to {max_triggers} core symptoms")
    if any(not isinstance(t, str) or not t.strip() or len(t) > max_trigger_chars for t in card.trigger):
        raise ValueError("invalid trigger")
    for field in ("reasoning", "syndrome", "principle"):
        if not isinstance(getattr(card, field), str) or not getattr(card, field).strip():
            raise ValueError(f"missing {field}")
    if not isinstance(getattr(card, "formula", ""), str) or len(getattr(card, "formula", "")) > 80:
        raise ValueError("invalid formula")
    max_core = 12 if card.kind == "doctrine" else 8 if card.kind == "herb_rule" else 6
    if (not isinstance(card.core_herbs, list) or not 2 <= len(card.core_herbs) <= max_core
            or any(not isinstance(h, str) for h in card.core_herbs)):
        raise ValueError(f"core_herbs must contain two to {max_core} herbs")
    canonical, unknown = lexicon.normalize_list(card.core_herbs)
    if unknown or canonical != card.core_herbs:
        raise ValueError("core herbs must be unique canonical herb names")
    if not isinstance(card.core_roles, dict) or set(card.core_roles) != set(card.core_herbs):
        raise ValueError("each core herb requires a role")
    if any(not isinstance(role, str) or not role.strip() for role in card.core_roles.values()):
        raise ValueError("empty herb role")
    if not isinstance(card.avoid_herbs, list) or any(not isinstance(h, str) for h in card.avoid_herbs):
        raise ValueError("avoid_herbs must be a list of herb names")
    if card.avoid_herbs:
        avoid_norm, avoid_unknown = lexicon.normalize_list(card.avoid_herbs)
        if avoid_unknown or avoid_norm != card.avoid_herbs:
            raise ValueError("avoid_herbs must be unique canonical herb names")
    if not isinstance(card.herb_weights, dict) or any(
            not isinstance(k, str) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for k, v in card.herb_weights.items()):
        raise ValueError("herb_weights must map herb names to finite numbers")
    if not isinstance(card.pitfalls, list) or any(not isinstance(p, str) or not p.strip() for p in card.pitfalls):
        raise ValueError("pitfalls must be a list of nonempty strings")
    if not isinstance(card.evidence, list) or not card.evidence or any(not isinstance(c, str) for c in card.evidence):
        raise ValueError("card requires source case IDs")
    if allowed_evidence is not None and not set(card.evidence) <= allowed_evidence:
        raise ValueError("card cites unrevealed or non-training evidence")
    if not isinstance(card.modifications, list):
        raise ValueError("modifications must be a list")
    for modification in card.modifications:
        if not isinstance(modification, dict) or not isinstance(modification.get("condition"), str) or not modification["condition"]:
            raise ValueError("modification requires a symptom condition")
        for key in ("add", "remove"):
            names = modification.get(key, [])
            if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
                raise ValueError("modification herb list is invalid")
            normalized, unknown = lexicon.normalize_list(names)
            if unknown or normalized != names:
                raise ValueError("modification contains unknown or noncanonical herbs")
        sources = modification.get("evidence", [])
        if not isinstance(sources, list) or not sources or not set(sources) <= set(card.evidence):
            raise ValueError("modification requires traceable training evidence")
    prose = card.body()
    prose.pop("evidence")
    prose.pop("kind", None)
    prose.pop("avoid_herbs", None)
    prose.pop("herb_weights", None)
    for modification in prose["modifications"]:
        modification.pop("evidence", None)
    char_limit = max(max_chars, 1400) if card.kind == "doctrine" else max_chars
    if text_length(prose) > char_limit:
        raise ValueError("skill exceeds max_card_chars")


def core_overlap(old: SkillCard, new: SkillCard) -> float:
    return len(set(old.core_herbs) & set(new.core_herbs)) / max(1, len(set(old.core_herbs)))
