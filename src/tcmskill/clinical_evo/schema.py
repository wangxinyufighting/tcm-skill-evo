from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any


CONTENT_OPS: frozenset[str] = frozenset({
    "add_jiajian",
    "remove_jiajian",
    "add_contraindication",
    "add_differential",
    "formulary_override",
    "update_core_herbs",
})

STRUCTURAL_OPS: frozenset[str] = frozenset({
    "add_main_symptom",
    "remove_main_symptom",
    "split_card",
    "merge_card",
    "prune_card",
})


@dataclass(frozen=True)
class RoutingKey:
    """Immutable routing signature for content edits (guarantees byte-identical prompt locality)."""

    card_id: str
    department: str
    canonical_symptoms: tuple[str, ...]
    routing_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "department": self.department,
            "canonical_symptoms": list(self.canonical_symptoms),
            "routing_version": int(self.routing_version),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RoutingKey:
        return cls(
            card_id=str(d["card_id"]),
            department=str(d["department"]),
            canonical_symptoms=tuple(str(x) for x in (d.get("canonical_symptoms") or ())),
            routing_version=int(d.get("routing_version", 1)),
        )


@dataclass
class ClinicalBody:
    """Human-auditable, editable clinical content separated from routing."""

    syndrome_name: str
    treatment_principle: str
    main_symptoms: list[dict[str, str]] = field(default_factory=list)
    jun_herbs: list[str] = field(default_factory=list)
    chen_herbs: list[str] = field(default_factory=list)
    zuoshi_herbs: list[str] = field(default_factory=list)
    jiajian_rules: list[dict[str, Any]] = field(default_factory=list)
    contraindications: list[str] = field(default_factory=list)
    differentials: list[str] = field(default_factory=list)
    formulary_overrides: list[dict[str, str]] = field(default_factory=list)
    tongue_pulse: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def core_herbs(self) -> list[str]:
        out: list[str] = []
        for h in self.jun_herbs + self.chen_herbs + self.zuoshi_herbs:
            if h and h not in out:
                out.append(h)
        return out

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "syndrome_name": self.syndrome_name,
            "treatment_principle": self.treatment_principle,
            "main_symptoms": list(self.main_symptoms),
            "jun_herbs": list(self.jun_herbs),
            "chen_herbs": list(self.chen_herbs),
            "zuoshi_herbs": list(self.zuoshi_herbs),
            "core_herbs": self.core_herbs,
            "jiajian_rules": list(self.jiajian_rules),
            "contraindications": list(self.contraindications),
            "differentials": list(self.differentials),
            "formulary_overrides": list(self.formulary_overrides),
            "evidence": dict(self.evidence),
        }
        if self.tongue_pulse:
            d["tongue_pulse"] = list(self.tongue_pulse)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClinicalBody:
        return cls(
            syndrome_name=str(d.get("syndrome_name", "")),
            treatment_principle=str(d.get("treatment_principle", "")),
            main_symptoms=list(d.get("main_symptoms") or []),
            jun_herbs=list(d.get("jun_herbs") or []),
            chen_herbs=list(d.get("chen_herbs") or []),
            zuoshi_herbs=list(d.get("zuoshi_herbs") or []),
            jiajian_rules=list(d.get("jiajian_rules") or []),
            contraindications=list(d.get("contraindications") or []),
            differentials=list(d.get("differentials") or []),
            formulary_overrides=list(d.get("formulary_overrides") or []),
            tongue_pulse=list(d.get("tongue_pulse") or []),
            evidence=dict(d.get("evidence") or {}),
        )


@dataclass
class ClinicalSkillCard:
    """Two-part clinical skill card: frozen RoutingKey + editable ClinicalBody."""

    routing_key: RoutingKey
    body: ClinicalBody

    @property
    def card_id(self) -> str:
        return self.routing_key.card_id

    def to_prompt_dict(self) -> dict[str, Any]:
        """Minimal prompt payload with ZERO global mutable state (no version/timestamps/library counts)."""
        payload: dict[str, Any] = {
            "id": self.routing_key.card_id,
            "department": self.routing_key.department,
            "syndrome_name": self.body.syndrome_name,
            "treatment_principle": self.body.treatment_principle,
            "main_symptoms": [
                f"{m['term']}({m['support']})" if isinstance(m, dict) and m.get("support") else (m["term"] if isinstance(m, dict) else str(m))
                for m in self.body.main_symptoms
            ],
            "jun_herbs": list(self.body.jun_herbs),
            "chen_herbs": list(self.body.chen_herbs),
            "zuoshi_herbs": list(self.body.zuoshi_herbs),
        }
        if self.body.tongue_pulse:
            payload["tongue_pulse"] = list(self.body.tongue_pulse)
        if self.body.jiajian_rules:
            payload["jiajian_rules"] = [
                {
                    "condition": r.get("condition", ""),
                    "add": list(r.get("add") or []),
                    "sub": list(r.get("sub") or []),
                    "support": r.get("support", ""),
                }
                for r in self.body.jiajian_rules
            ]
        if self.body.contraindications:
            payload["contraindications"] = list(self.body.contraindications)
        if self.body.differentials:
            payload["differentials"] = list(self.body.differentials)
        if self.body.formulary_overrides:
            payload["formulary_overrides"] = list(self.body.formulary_overrides)
        return payload

    def to_audit_dict(self) -> dict[str, Any]:
        """Flat representation compatible with scripts/audit_card_clinical_readability.py."""
        d = self.body.to_dict()
        d["id"] = self.routing_key.card_id
        d["department"] = self.routing_key.department
        d["routing_key"] = self.routing_key.to_dict()
        return d

    def to_dict(self) -> dict[str, Any]:
        return {
            "routing_key": self.routing_key.to_dict(),
            "body": self.body.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClinicalSkillCard:
        return cls(
            routing_key=RoutingKey.from_dict(d["routing_key"]),
            body=ClinicalBody.from_dict(d["body"]),
        )


@dataclass
class EditOp:
    """Typed edit operator with explicit provenance & trigger isolation metadata."""

    op_id: str
    op_type: str
    target_card_id: str
    payload: dict[str, Any]
    trigger_cids: list[str] = field(default_factory=list)
    trigger_text_keys: list[str] = field(default_factory=list)
    source: str = "evolution"

    @property
    def is_content_edit(self) -> bool:
        return self.op_type in CONTENT_OPS

    @property
    def is_structural_edit(self) -> bool:
        return self.op_type in STRUCTURAL_OPS

    def validate_kind(self) -> None:
        if self.op_type not in CONTENT_OPS and self.op_type not in STRUCTURAL_OPS:
            raise ValueError(f"Unknown EditOp type: {self.op_type!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "op_type": self.op_type,
            "target_card_id": self.target_card_id,
            "payload": copy.deepcopy(self.payload),
            "trigger_cids": list(self.trigger_cids),
            "trigger_text_keys": list(self.trigger_text_keys),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EditOp:
        return cls(
            op_id=str(d["op_id"]),
            op_type=str(d["op_type"]),
            target_card_id=str(d["target_card_id"]),
            payload=copy.deepcopy(d.get("payload") or {}),
            trigger_cids=list(d.get("trigger_cids") or []),
            trigger_text_keys=list(d.get("trigger_text_keys") or []),
            source=str(d.get("source", "evolution")),
        )


def apply_edit_op(cards: list[ClinicalSkillCard], op: EditOp) -> list[ClinicalSkillCard]:
    """Return a new card list with `op` applied immutably (never mutates input cards)."""
    op.validate_kind()
    out = copy.deepcopy(cards)
    by_id = {c.card_id: idx for idx, c in enumerate(out)}
    if op.target_card_id not in by_id:
        raise KeyError(f"Card {op.target_card_id!r} not found")
    idx = by_id[op.target_card_id]
    card = out[idx]

    if op.op_type == "add_jiajian":
        cond = str(op.payload.get("condition", "")).strip()
        add_h = [str(h).strip() for h in (op.payload.get("add") or []) if str(h).strip()]
        sub_h = [str(h).strip() for h in (op.payload.get("sub") or []) if str(h).strip()]
        if cond and (add_h or sub_h):
            # Replace existing rule for same condition or append
            card.body.jiajian_rules = [r for r in card.body.jiajian_rules if r.get("condition") != cond]
            card.body.jiajian_rules.append({
                "condition": cond,
                "add": add_h,
                "sub": sub_h,
                "support": str(op.payload.get("support", "")),
                "strength": str(op.payload.get("strength", "high")),
            })
    elif op.op_type == "remove_jiajian":
        cond = str(op.payload.get("condition", "")).strip()
        card.body.jiajian_rules = [r for r in card.body.jiajian_rules if r.get("condition") != cond]
    elif op.op_type == "add_contraindication":
        note = str(op.payload.get("text", "")).strip()
        if note and note not in card.body.contraindications:
            card.body.contraindications.append(note)
    elif op.op_type == "add_differential":
        note = str(op.payload.get("text", "")).strip()
        if note and note not in card.body.differentials:
            card.body.differentials.append(note)
    elif op.op_type == "formulary_override":
        entry = {
            "op": str(op.payload.get("op", "ban_and_replace")),
            "old": str(op.payload.get("old", "")).strip(),
            "new": str(op.payload.get("new", "")).strip(),
            "note": str(op.payload.get("note", "")).strip(),
        }
        card.body.formulary_overrides = [
            x for x in card.body.formulary_overrides if not (x.get("old") == entry["old"] and x.get("op") == entry["op"])
        ]
        card.body.formulary_overrides.append(entry)
    elif op.op_type == "update_core_herbs":
        if "jun_herbs" in op.payload:
            card.body.jun_herbs = [str(h).strip() for h in op.payload["jun_herbs"] if str(h).strip()]
        if "chen_herbs" in op.payload:
            card.body.chen_herbs = [str(h).strip() for h in op.payload["chen_herbs"] if str(h).strip()]
        if "zuoshi_herbs" in op.payload:
            card.body.zuoshi_herbs = [str(h).strip() for h in op.payload["zuoshi_herbs"] if str(h).strip()]
    elif op.op_type == "add_main_symptom":
        term = str(op.payload.get("term", "")).strip()
        support = str(op.payload.get("support", "")).strip()
        if term:
            new_syms = tuple(sorted(set(card.routing_key.canonical_symptoms) | {term}))
            card.routing_key = RoutingKey(
                card_id=card.routing_key.card_id,
                department=card.routing_key.department,
                canonical_symptoms=new_syms,
                routing_version=card.routing_key.routing_version + 1,
            )
            if not any(m.get("term") == term for m in card.body.main_symptoms):
                card.body.main_symptoms.append({"term": term, "support": support})
    elif op.op_type == "remove_main_symptom":
        term = str(op.payload.get("term", "")).strip()
        new_syms = tuple(s for s in card.routing_key.canonical_symptoms if s != term)
        if new_syms:
            card.routing_key = RoutingKey(
                card_id=card.routing_key.card_id,
                department=card.routing_key.department,
                canonical_symptoms=new_syms,
                routing_version=card.routing_key.routing_version + 1,
            )
            card.body.main_symptoms = [m for m in card.body.main_symptoms if m.get("term") != term]
    elif op.op_type == "prune_card":
        out.pop(idx)
    elif op.op_type == "split_card":
        new_card_dict = op.payload.get("new_card")
        if isinstance(new_card_dict, dict):
            out.append(ClinicalSkillCard.from_dict(new_card_dict))
    elif op.op_type == "merge_card":
        other_id = str(op.payload.get("merge_with_card_id", ""))
        if other_id in by_id and other_id != op.target_card_id:
            other = out[by_id[other_id]]
            merged_syms = tuple(sorted(set(card.routing_key.canonical_symptoms) | set(other.routing_key.canonical_symptoms)))
            card.routing_key = RoutingKey(
                card_id=card.routing_key.card_id,
                department=card.routing_key.department,
                canonical_symptoms=merged_syms,
                routing_version=card.routing_key.routing_version + 1,
            )
            out = [c for c in out if c.card_id != other_id]
    return out
