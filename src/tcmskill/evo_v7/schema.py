from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

# Domain-agnostic 5-operator typed patch vocabulary (shared identically across MedCalc, TCM-SD, PTM)
PATCH_OPERATORS: tuple[str, ...] = (
    "add_extraction_rule",
    "add_condition_or_exception",
    "update_default_or_threshold",
    "add_differential_criterion",
    "deprecate_rule",
)

PATCH_SCOPES: tuple[str, ...] = ("universal", "task_specific")
CONVENTION_TAGS: tuple[str, ...] = ("spec_faithful", "benchmark_convention")


@dataclass(frozen=True)
class FrozenRoutingKey:
    """Immutable routing key. Content/patch edits NEVER alter this object, guaranteeing
    100.00% prompt byte-identity on all non-routed cases by construction."""

    key_id: str
    domain: str
    canonical_name: str
    aliases: tuple[str, ...] = ()

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "key_id": self.key_id,
                "domain": self.domain,
                "canonical_name": self.canonical_name,
                "aliases": list(self.aliases),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "domain": self.domain,
            "canonical_name": self.canonical_name,
            "aliases": list(self.aliases),
            "fingerprint": self.fingerprint(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FrozenRoutingKey:
        return cls(
            key_id=str(d["key_id"]),
            domain=str(d["domain"]),
            canonical_name=str(d["canonical_name"]),
            aliases=tuple(str(x) for x in (d.get("aliases") or ())),
        )


@dataclass
class TypedPatch:
    """A single auditable, domain-agnostic operational grounding patch."""

    patch_id: str
    operator: str
    scope: str  # "universal" (cross-task transferable) | "task_specific"
    target_skill_id: str | None  # None when scope == "universal"
    trigger_condition: str  # Human-readable clinical condition when patch applies
    instruction: str  # Concise operational rule (e.g. unit conversion, negation exclusion, clamp, differential)
    convention_tag: str = "spec_faithful"  # "spec_faithful" | "benchmark_convention"
    target_patch_id: str | None = None  # Used by `deprecate_rule`
    code_override: str | None = None  # Optional audited code patch for procedural hot-edits (e.g. CKD-EPI 2009->2021)
    source: str = "llm_error_reflection"  # "llm_error_reflection" | "clinician_hot_edit"
    trigger_case_ids: tuple[str, ...] = ()
    gate_stats: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.operator not in PATCH_OPERATORS:
            raise ValueError(f"Unknown patch operator: {self.operator!r}. Must be one of {PATCH_OPERATORS}.")
        if self.scope not in PATCH_SCOPES:
            raise ValueError(f"Unknown patch scope: {self.scope!r}. Must be one of {PATCH_SCOPES}.")
        if self.convention_tag not in CONVENTION_TAGS:
            raise ValueError(f"Unknown convention_tag: {self.convention_tag!r}.")
        if self.scope == "universal":
            self.target_skill_id = None
        elif not self.target_skill_id:
            raise ValueError("task_specific patch must specify target_skill_id.")

    def render_prompt_line(self) -> str:
        """Deterministic prompt line containing ZERO mutable metadata (no timestamps/counters)."""
        return f"[{self.operator}] When {self.trigger_condition}: {self.instruction}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "operator": self.operator,
            "scope": self.scope,
            "target_skill_id": self.target_skill_id,
            "trigger_condition": self.trigger_condition,
            "instruction": self.instruction,
            "convention_tag": self.convention_tag,
            "target_patch_id": self.target_patch_id,
            "code_override": self.code_override,
            "source": self.source,
            "trigger_case_ids": list(self.trigger_case_ids),
            "gate_stats": dict(self.gate_stats),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TypedPatch:
        return cls(
            patch_id=str(d["patch_id"]),
            operator=str(d["operator"]),
            scope=str(d["scope"]),
            target_skill_id=d.get("target_skill_id"),
            trigger_condition=str(d["trigger_condition"]),
            instruction=str(d["instruction"]),
            convention_tag=str(d.get("convention_tag", "spec_faithful")),
            target_patch_id=d.get("target_patch_id"),
            code_override=d.get("code_override"),
            source=str(d.get("source", "llm_error_reflection")),
            trigger_case_ids=tuple(str(x) for x in (d.get("trigger_case_ids") or ())),
            gate_stats=dict(d.get("gate_stats") or {}),
        )


@dataclass
class ClinicalSkill:
    """Unified skill unit across all clinical domains (MedCalc, TCM-SD, PTM).

    Separates immutable `routing_key` from editable clinical body (`patches`, `executable_code`,
    `safety_guards`) so task-specific edits preserve 100.00% prompt byte-identity on all other skills.
    """

    skill_id: str
    domain: str
    routing_key: FrozenRoutingKey
    official_spec: str
    variable_schema: list[dict[str, Any]] = field(default_factory=list)
    executable_code: str | None = None
    patches: list[TypedPatch] = field(default_factory=list)
    deprecated_patch_ids: list[str] = field(default_factory=list)
    safety_guards: list[dict[str, Any]] = field(default_factory=list)

    def active_patches(self) -> list[TypedPatch]:
        dep = set(self.deprecated_patch_ids)
        out = [p for p in self.patches if p.operator != "deprecate_rule" and p.patch_id not in dep]
        out.sort(key=lambda p: p.patch_id)
        return out

    def active_code(self) -> str | None:
        """Return latest non-deprecated code override if present, else base compiled code."""
        code = self.executable_code
        for p in self.active_patches():
            if p.code_override:
                code = p.code_override
        return code

    def apply_patch(self, patch: TypedPatch) -> None:
        if patch.scope != "task_specific" or patch.target_skill_id != self.skill_id:
            raise ValueError(f"Patch {patch.patch_id} does not target skill {self.skill_id}.")
        if patch.operator == "deprecate_rule" and patch.target_patch_id:
            if patch.target_patch_id not in self.deprecated_patch_ids:
                self.deprecated_patch_ids.append(patch.target_patch_id)
        if not any(p.patch_id == patch.patch_id for p in self.patches):
            self.patches.append(patch)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "domain": self.domain,
            "routing_key": self.routing_key.to_dict(),
            "official_spec": self.official_spec,
            "variable_schema": list(self.variable_schema),
            "executable_code": self.executable_code,
            "patches": [p.to_dict() for p in self.patches],
            "deprecated_patch_ids": list(self.deprecated_patch_ids),
            "safety_guards": list(self.safety_guards),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClinicalSkill:
        return cls(
            skill_id=str(d["skill_id"]),
            domain=str(d["domain"]),
            routing_key=FrozenRoutingKey.from_dict(d["routing_key"]),
            official_spec=str(d.get("official_spec", "")),
            variable_schema=list(d.get("variable_schema") or []),
            executable_code=d.get("executable_code"),
            patches=[TypedPatch.from_dict(x) for x in (d.get("patches") or [])],
            deprecated_patch_ids=[str(x) for x in (d.get("deprecated_patch_ids") or [])],
            safety_guards=list(d.get("safety_guards") or []),
        )


@dataclass
class SkillLibrary:
    """Version-free prompt-deterministic library supporting universal cross-task grounding patches
    and task-specific clinical skills."""

    domain: str
    skills: dict[str, ClinicalSkill] = field(default_factory=dict)
    universal_patches: list[TypedPatch] = field(default_factory=list)
    deprecated_universal_ids: list[str] = field(default_factory=list)
    gate_audit_log: list[dict[str, Any]] = field(default_factory=list)

    def add_skill(self, skill: ClinicalSkill) -> None:
        self.skills[skill.skill_id] = skill

    def active_universal_patches(self, *, include_benchmark_conventions: bool = True) -> list[TypedPatch]:
        dep = set(self.deprecated_universal_ids)
        out = [
            p
            for p in self.universal_patches
            if p.operator != "deprecate_rule"
            and p.patch_id not in dep
            and (include_benchmark_conventions or p.convention_tag == "spec_faithful")
        ]
        out.sort(key=lambda p: p.patch_id)
        return out

    def apply_patch(self, patch: TypedPatch) -> None:
        if patch.scope == "universal":
            if patch.operator == "deprecate_rule" and patch.target_patch_id:
                if patch.target_patch_id not in self.deprecated_universal_ids:
                    self.deprecated_universal_ids.append(patch.target_patch_id)
            if not any(p.patch_id == patch.patch_id for p in self.universal_patches):
                self.universal_patches.append(patch)
        else:
            if patch.target_skill_id not in self.skills:
                raise KeyError(f"Target skill {patch.target_skill_id!r} not in library.")
            self.skills[patch.target_skill_id].apply_patch(patch)

    def render_skill_context(
        self,
        skill_id: str,
        *,
        include_universal: bool = True,
        include_task_specific: bool = True,
        include_benchmark_conventions: bool = True,
    ) -> dict[str, Any]:
        """Render strictly local prompt payload for `skill_id`.

        CRITICAL INVARIANT (Frozen-Router Locality):
        Contains ZERO global library state (no total skill count, no version number, no timestamps).
        Therefore, editing any `task_specific` patch on skill B leaves `render_skill_context(skill A)`
        100.00% byte-for-byte identical!
        """
        sk = self.skills[skill_id]
        ctx: dict[str, Any] = {
            "skill_name": sk.routing_key.canonical_name,
            "official_specification": sk.official_spec,
        }
        if sk.variable_schema:
            ctx["required_variables"] = sk.variable_schema
        lines: list[str] = []
        if include_universal:
            for p in self.active_universal_patches(include_benchmark_conventions=include_benchmark_conventions):
                lines.append(p.render_prompt_line())
        if include_task_specific:
            for p in sk.active_patches():
                if include_benchmark_conventions or p.convention_tag == "spec_faithful":
                    lines.append(p.render_prompt_line())
        if lines:
            ctx["operational_grounding_patches"] = lines
        return ctx

    def prompt_sha256(self, skill_id: str, **kwargs: Any) -> str:
        raw = json.dumps(self.render_skill_context(skill_id, **kwargs), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def operator_distribution(self) -> dict[str, dict[str, int]]:
        """Report exact count of active accepted patches by operator and scope (required by AC review)."""
        counts: dict[str, dict[str, int]] = {op: {"universal": 0, "task_specific": 0, "total": 0} for op in PATCH_OPERATORS}
        for p in self.active_universal_patches():
            counts[p.operator]["universal"] += 1
            counts[p.operator]["total"] += 1
        for sk in self.skills.values():
            for p in sk.active_patches():
                counts[p.operator]["task_specific"] += 1
                counts[p.operator]["total"] += 1
        return counts

    def clone(self) -> SkillLibrary:
        return SkillLibrary.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "skills": {k: self.skills[k].to_dict() for k in sorted(self.skills.keys())},
            "universal_patches": [p.to_dict() for p in self.universal_patches],
            "deprecated_universal_ids": list(self.deprecated_universal_ids),
            "gate_audit_log": list(self.gate_audit_log),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SkillLibrary:
        return cls(
            domain=str(d["domain"]),
            skills={k: ClinicalSkill.from_dict(v) for k, v in (d.get("skills") or {}).items()},
            universal_patches=[TypedPatch.from_dict(x) for x in (d.get("universal_patches") or [])],
            deprecated_universal_ids=[str(x) for x in (d.get("deprecated_universal_ids") or [])],
            gate_audit_log=list(d.get("gate_audit_log") or []),
        )
