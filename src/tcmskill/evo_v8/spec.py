from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

RULE_TYPES: tuple[str, ...] = (
    "positive_cue",
    "exclusion_boundary",
    "confusable_differential",
    "unit_or_scope_rule",
    "expert_override",
)


@dataclass(frozen=True)
class FrozenSkillConfig:
    """Pre-registered cross-dataset frozen hyperparameters (docs/preregistered_protocol_v8.md §2.4, v8.5).

    All main benchmarks MUST share these exact values without per-dataset tuning.
    """

    alpha: float = 0.10
    delta0: float = 0.00
    bet_clip: float = 0.80
    sigma_prior: float = 0.05
    discordant_only: bool = True
    proposal_batch_k: int = 5
    max_concurrent_per_skill: int = 2
    max_concurrent_global: int = 5
    w_max: int = 500
    j_min: int = 6
    e_min: float = 0.15
    futility_min_j: int = 6
    flat_futility_j: int = 20
    flat_futility_e: float = 0.80
    alpha_prune: float = 0.05
    max_rules_per_skill: int | None = None
    stream_seeds: tuple[int, ...] = (42, 1024, 2025)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "delta0": self.delta0,
            "bet_clip": self.bet_clip,
            "sigma_prior": self.sigma_prior,
            "discordant_only": self.discordant_only,
            "proposal_batch_k": self.proposal_batch_k,
            "max_concurrent_per_skill": self.max_concurrent_per_skill,
            "max_concurrent_global": self.max_concurrent_global,
            "w_max": self.w_max,
            "j_min": self.j_min,
            "e_min": self.e_min,
            "futility_min_j": self.futility_min_j,
            "flat_futility_j": self.flat_futility_j,
            "flat_futility_e": self.flat_futility_e,
            "alpha_prune": self.alpha_prune,
            "max_rules_per_skill": self.max_rules_per_skill,
            "stream_seeds": list(self.stream_seeds),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FrozenSkillConfig:
        raw_cap = d.get("max_rules_per_skill")
        return cls(
            alpha=float(d["alpha"]),
            delta0=float(d["delta0"]),
            bet_clip=float(d["bet_clip"]),
            sigma_prior=float(d.get("sigma_prior", 0.05)),
            discordant_only=bool(d.get("discordant_only", True)),
            proposal_batch_k=int(d["proposal_batch_k"]),
            max_concurrent_per_skill=int(d["max_concurrent_per_skill"]),
            max_concurrent_global=int(d.get("max_concurrent_global", 5)),
            w_max=int(d["w_max"]),
            j_min=int(d["j_min"]),
            e_min=float(d["e_min"]),
            futility_min_j=int(d.get("futility_min_j", 6)),
            flat_futility_j=int(d.get("flat_futility_j", 20)),
            flat_futility_e=float(d.get("flat_futility_e", 0.80)),
            alpha_prune=float(d["alpha_prune"]),
            max_rules_per_skill=(int(raw_cap) if raw_cap is not None else None),
            stream_seeds=tuple(int(x) for x in d["stream_seeds"]),
        )


@dataclass(frozen=True)
class FrozenRoutingKey:
    """Immutable skill routing identity.

    Content edits to a SkillSOP MUST NOT alter any field of FrozenRoutingKey,
    which guarantees 100% byte-identical prompts on all non-routed skills/cases.
    """

    skill_id: str
    domain: str
    canonical_name: str
    group: str = ""

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "skill_id": self.skill_id,
                "domain": self.domain,
                "canonical_name": self.canonical_name,
                "group": self.group,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, str]:
        return {
            "skill_id": self.skill_id,
            "domain": self.domain,
            "canonical_name": self.canonical_name,
            "group": self.group,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FrozenRoutingKey:
        return cls(
            skill_id=str(d["skill_id"]),
            domain=str(d["domain"]),
            canonical_name=str(d["canonical_name"]),
            group=str(d.get("group", "")),
        )


@dataclass
class SkillRule:
    """One atomic, human-expert-readable operational grounding rule inside a SkillSOP."""

    rule_id: str
    skill_id: str
    rule_type: str
    statement: str
    trigger_cue: str = ""
    inverted_statement: str = ""
    proposed_at_step: int = 0
    proposal_case_ids: tuple[str, ...] = ()
    proposal_cluster_ids: tuple[str, ...] = ()
    source: str = "evolved"  # "evolved" | "expert_override"
    status: str = "candidate"  # "candidate" | "active" | "pruned" | "abandoned"
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rule_type not in RULE_TYPES:
            raise ValueError(f"Unsupported rule_type={self.rule_type!r}; expected one of {RULE_TYPES}")
        if self.source not in ("evolved", "expert_override"):
            raise ValueError(f"Unsupported source={self.source!r}")

    def to_prompt_dict(self) -> dict[str, str]:
        """Minimal, deterministic, zero-global-state representation injected into LLM prompt."""
        out: dict[str, str] = {
            "id": self.rule_id,
            "type": self.rule_type,
            "rule": self.statement,
        }
        if self.trigger_cue:
            out["when"] = self.trigger_cue
        if self.source == "expert_override":
            out["priority"] = "MANDATORY_EXPERT_OVERRIDE"
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "skill_id": self.skill_id,
            "rule_type": self.rule_type,
            "statement": self.statement,
            "trigger_cue": self.trigger_cue,
            "inverted_statement": self.inverted_statement,
            "proposed_at_step": self.proposed_at_step,
            "proposal_case_ids": list(self.proposal_case_ids),
            "proposal_cluster_ids": list(self.proposal_cluster_ids),
            "source": self.source,
            "status": self.status,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SkillRule:
        return cls(
            rule_id=str(d["rule_id"]),
            skill_id=str(d["skill_id"]),
            rule_type=str(d["rule_type"]),
            statement=str(d["statement"]),
            trigger_cue=str(d.get("trigger_cue", "")),
            inverted_statement=str(d.get("inverted_statement", "")),
            proposed_at_step=int(d.get("proposed_at_step", 0)),
            proposal_case_ids=tuple(str(x) for x in d.get("proposal_case_ids", ())),
            proposal_cluster_ids=tuple(str(x) for x in d.get("proposal_cluster_ids", ())),
            source=str(d.get("source", "evolved")),
            status=str(d.get("status", "candidate")),
            provenance=dict(d.get("provenance") or {}),
        )


@dataclass
class ExecutableGuard:
    """Deterministic external guard executed outside the LLM (0% violation on encoded scope)."""

    guard_id: str
    skill_id: str
    guard_type: str  # "regex_exclude" | "regex_require" | "numeric_bounds" | "ban_terms"
    description: str
    params: dict[str, Any] = field(default_factory=dict)

    def check(self, text: str, proposed_value: Any) -> tuple[bool, Any, str]:
        """Return (violated_or_adjusted, safe_value, reason)."""
        if self.guard_type == "regex_exclude":
            pat = str(self.params.get("pattern", ""))
            if pat and proposed_value and re.search(pat, text, flags=re.IGNORECASE):
                return True, 0, f"guard:{self.guard_id}:excluded_by_pattern"
            return False, proposed_value, ""
        if self.guard_type == "regex_require":
            pat = str(self.params.get("pattern", ""))
            if pat and proposed_value and not re.search(pat, text, flags=re.IGNORECASE):
                return True, 0, f"guard:{self.guard_id}:missing_required_pattern"
            return False, proposed_value, ""
        if self.guard_type == "numeric_bounds":
            if isinstance(proposed_value, (int, float)):
                lo = self.params.get("min")
                hi = self.params.get("max")
                if lo is not None and proposed_value < float(lo):
                    return True, float(lo), f"guard:{self.guard_id}:below_min"
                if hi is not None and proposed_value > float(hi):
                    return True, float(hi), f"guard:{self.guard_id}:above_max"
            return False, proposed_value, ""
        if self.guard_type == "ban_terms":
            banned = set(self.params.get("terms", []))
            if isinstance(proposed_value, list):
                cleaned = [x for x in proposed_value if x not in banned]
                if len(cleaned) != len(proposed_value):
                    return True, cleaned, f"guard:{self.guard_id}:removed_banned_terms"
            return False, proposed_value, ""
        return False, proposed_value, ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "guard_id": self.guard_id,
            "skill_id": self.skill_id,
            "guard_type": self.guard_type,
            "description": self.description,
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExecutableGuard:
        return cls(
            guard_id=str(d["guard_id"]),
            skill_id=str(d["skill_id"]),
            guard_type=str(d["guard_type"]),
            description=str(d["description"]),
            params=dict(d.get("params") or {}),
        )


@dataclass
class SkillSOP:
    """First-class human-expert-readable Skill SOP bound to one atomic domain competency."""

    routing_key: FrozenRoutingKey
    seed_definition: str
    seed_source: str = ""
    rules: list[SkillRule] = field(default_factory=list)
    guards: list[ExecutableGuard] = field(default_factory=list)

    @property
    def skill_id(self) -> str:
        return self.routing_key.skill_id

    def active_rules(self, *, include_evolved: bool = True, include_overrides: bool = True) -> list[SkillRule]:
        out: list[SkillRule] = []
        for r in self.rules:
            if r.status != "active":
                continue
            if r.source == "expert_override" and not include_overrides:
                continue
            if r.source == "evolved" and not include_evolved:
                continue
            out.append(r)
        # Deterministic ordering independent of wall-clock timestamps
        out.sort(key=lambda r: (0 if r.source == "expert_override" else 1, r.rule_id))
        return out

    def render_prompt_dict(
        self,
        *,
        include_evolved: bool = True,
        include_overrides: bool = True,
        extra_candidate: SkillRule | None = None,
    ) -> dict[str, Any]:
        """Render strictly skill-local prompt payload (ZERO global mutable state!)."""
        rules_list = [
            r.to_prompt_dict()
            for r in self.active_rules(include_evolved=include_evolved, include_overrides=include_overrides)
        ]
        if extra_candidate is not None:
            if extra_candidate.skill_id != self.skill_id:
                raise ValueError(
                    f"Candidate rule {extra_candidate.rule_id} targets {extra_candidate.skill_id}, not {self.skill_id}"
                )
            rules_list.append(extra_candidate.to_prompt_dict())

        payload: dict[str, Any] = {
            "skill_id": self.routing_key.skill_id,
            "competency": self.routing_key.canonical_name,
            "authoritative_definition": self.seed_definition,
        }
        if self.routing_key.group:
            payload["group"] = self.routing_key.group
        if rules_list:
            payload["operational_grounding_rules"] = rules_list
        if self.guards:
            payload["deterministic_guards"] = [g.description for g in sorted(self.guards, key=lambda x: x.guard_id)]
        return payload

    def prompt_sha256(
        self,
        *,
        include_evolved: bool = True,
        include_overrides: bool = True,
        extra_candidate: SkillRule | None = None,
    ) -> str:
        blob = json.dumps(
            self.render_prompt_dict(
                include_evolved=include_evolved,
                include_overrides=include_overrides,
                extra_candidate=extra_candidate,
            ),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def apply_guards(self, text: str, proposed_value: Any) -> tuple[Any, list[str]]:
        val = proposed_value
        notes: list[str] = []
        for g in sorted(self.guards, key=lambda x: x.guard_id):
            hit, val, reason = g.check(text, val)
            if hit:
                notes.append(reason)
        return val, notes

    def add_or_consolidate_rule(
        self,
        rule: SkillRule,
        *,
        max_rules_per_skill: int | None = None,
    ) -> bool:
        """Append an accepted rule after normalized-statement deduplication.

        By default (`max_rules_per_skill=None`), no arbitrary fixed cap is imposed;
        lifecycle bloat is governed naturally by deduplication + reverse e-process pruning.
        Returns True if the rule was added as a new active rule, False if deduplicated.
        """
        norm_new = re.sub(r"[\s\W_]+", "", rule.statement.lower())
        for existing in self.active_rules():
            if existing.source == rule.source and re.sub(r"[\s\W_]+", "", existing.statement.lower()) == norm_new:
                existing.provenance["consolidated_duplicates"] = int(
                    existing.provenance.get("consolidated_duplicates", 0)
                ) + 1
                return False
        if max_rules_per_skill is not None and rule.source == "evolved":
            evolved_active = [r for r in self.active_rules() if r.source == "evolved"]
            if len(evolved_active) >= max_rules_per_skill:
                victim = min(evolved_active, key=lambda r: (r.provenance.get("delta_mean", 0.0), r.rule_id))
                victim.status = "pruned"
        self.rules.append(rule)
        return True

    def to_markdown(self) -> str:
        """Render a structured, human-expert-auditable Skill SOP card grouped by rule_type."""
        lines = [
            f"## Skill SOP: {self.routing_key.canonical_name} (`{self.routing_key.skill_id}`)",
            f"- **Domain**: `{self.routing_key.domain}`"
            + (f" | **Group**: `{self.routing_key.group}`" if self.routing_key.group else "")
            + f" | **Frozen Routing Key**: `{self.routing_key.fingerprint()}`",
            f"- **Authoritative Seed** ({self.seed_source or 'external_spec'}): {self.seed_definition}",
        ]
        overrides = [r for r in self.active_rules() if r.source == "expert_override"]
        evolved = [r for r in self.active_rules() if r.source == "evolved"]
        if overrides:
            lines.append("- **Expert Hot-Edit Overrides (Mandatory)**:")
            for r in overrides:
                lines.append(f"  - `{r.rule_id}`: {r.statement}")
        if evolved:
            lines.append(f"- **Evolved Operational Grounding Rules ({len(evolved)} active, grouped by type)**:")
            section_labels = [
                ("positive_cue", "Positive Grounding Cues"),
                ("exclusion_boundary", "Exclusion Boundaries"),
                ("confusable_differential", "Confusable Differentials"),
                ("unit_or_scope_rule", "Unit / Scope Rules"),
            ]
            for rtype, sec_title in section_labels:
                group_rules = [r for r in evolved if r.rule_type == rtype]
                if not group_rules:
                    continue
                lines.append(f"  - **{sec_title}**:")
                for r in group_rules:
                    prov = r.provenance
                    prov_str = ""
                    if prov:
                        parts = []
                        if "prospective_j" in prov:
                            parts.append(f"j={prov['prospective_j']}")
                        if "delta_mean" in prov:
                            parts.append(f"Δ={prov['delta_mean']:+.3f}")
                        if "e_value" in prov:
                            parts.append(f"e={prov['e_value']:.2f}")
                        if parts:
                            prov_str = f" _[{', '.join(parts)}]_"
                    when_str = f" *(when: {r.trigger_cue})*" if r.trigger_cue else ""
                    lines.append(f"    - `{r.rule_id}`: {r.statement}{when_str}{prov_str}")
        else:
            lines.append("- **Evolved Operational Grounding Rules**: *(none — seed-only)*")
        if self.guards:
            lines.append("- **Deterministic External Guards**:")
            for g in sorted(self.guards, key=lambda x: x.guard_id):
                lines.append(f"  - `{g.guard_id}` ({g.guard_type}): {g.description}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "routing_key": self.routing_key.to_dict(),
            "seed_definition": self.seed_definition,
            "seed_source": self.seed_source,
            "rules": [r.to_dict() for r in self.rules],
            "guards": [g.to_dict() for g in self.guards],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SkillSOP:
        return cls(
            routing_key=FrozenRoutingKey.from_dict(d["routing_key"]),
            seed_definition=str(d["seed_definition"]),
            seed_source=str(d.get("seed_source", "")),
            rules=[SkillRule.from_dict(r) for r in d.get("rules", [])],
            guards=[ExecutableGuard.from_dict(g) for g in d.get("guards", [])],
        )


@dataclass
class SkillLibrary:
    """Modular library of SkillSOPs with zero global mutable state in prompts."""

    domain: str
    skills: dict[str, SkillSOP] = field(default_factory=dict)

    def add_skill(self, sop: SkillSOP) -> None:
        if sop.routing_key.domain != self.domain:
            raise ValueError(f"Skill domain {sop.routing_key.domain!r} != library domain {self.domain!r}")
        self.skills[sop.skill_id] = sop

    def clone(self) -> SkillLibrary:
        return copy.deepcopy(self)

    def active_rule_count(self) -> int:
        return sum(len(s.active_rules()) for s in self.skills.values())

    def render_routed_context(
        self,
        routed_skill_ids: list[str],
        *,
        include_evolved: bool = True,
        include_overrides: bool = True,
        extra_candidate: SkillRule | None = None,
    ) -> list[dict[str, Any]]:
        """Render ONLY routed skills sorted strictly by immutable FrozenRoutingKey.skill_id."""
        out: list[dict[str, Any]] = []
        for sid in sorted(set(routed_skill_ids)):
            sop = self.skills[sid]
            cand = extra_candidate if (extra_candidate is not None and extra_candidate.skill_id == sid) else None
            out.append(
                sop.render_prompt_dict(
                    include_evolved=include_evolved,
                    include_overrides=include_overrides,
                    extra_candidate=cand,
                )
            )
        return out

    def routed_prompt_sha256(
        self,
        routed_skill_ids: list[str],
        *,
        include_evolved: bool = True,
        include_overrides: bool = True,
        extra_candidate: SkillRule | None = None,
    ) -> str:
        ctx = self.render_routed_context(
            routed_skill_ids,
            include_evolved=include_evolved,
            include_overrides=include_overrides,
            extra_candidate=extra_candidate,
        )
        blob = json.dumps(ctx, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def apply_expert_hot_edit(
        self,
        skill_id: str,
        statement: str,
        *,
        rule_id: str = "expert_01",
        trigger_cue: str = "",
        inverted_statement: str = "",
    ) -> SkillLibrary:
        """Return a new SkillLibrary with a 1-line expert override added strictly to `skill_id`."""
        edited = self.clone()
        sop = edited.skills[skill_id]
        sop.rules.append(
            SkillRule(
                rule_id=rule_id,
                skill_id=skill_id,
                rule_type="expert_override",
                statement=statement,
                trigger_cue=trigger_cue,
                inverted_statement=inverted_statement,
                source="expert_override",
                status="active",
                provenance={"bypass_statistical_gate": True},
            )
        )
        return edited

    def ablate_rule(self, skill_id: str, rule_id: str) -> SkillLibrary:
        """Counterfactual faithfulness operator: remove one active rule."""
        mod = self.clone()
        sop = mod.skills[skill_id]
        sop.rules = [r for r in sop.rules if r.rule_id != rule_id]
        return mod

    def invert_rule(self, skill_id: str, rule_id: str) -> SkillLibrary:
        """Counterfactual faithfulness operator: replace one rule with its logical negation."""
        mod = self.clone()
        sop = mod.skills[skill_id]
        for r in sop.rules:
            if r.rule_id == rule_id:
                r.statement = r.inverted_statement or f"DO NOT apply the following rule; instead negate it: {r.statement}"
                break
        return mod

    def verify_non_routed_locality(self, edited: SkillLibrary, changed_skill_ids: set[str]) -> dict[str, Any]:
        """Verify 100% byte-identity on every skill outside `changed_skill_ids`."""
        if set(self.skills.keys()) != set(edited.skills.keys()):
            raise AssertionError("Skill ID set changed during content edit!")
        n_other = 0
        n_identical = 0
        mismatches: list[str] = []
        for sid in sorted(self.skills.keys()):
            if self.skills[sid].routing_key.fingerprint() != edited.skills[sid].routing_key.fingerprint():
                raise AssertionError(f"FrozenRoutingKey mutated on {sid}!")
            if sid in changed_skill_ids:
                continue
            n_other += 1
            if self.skills[sid].prompt_sha256() == edited.skills[sid].prompt_sha256():
                n_identical += 1
            else:
                mismatches.append(sid)
        return {
            "n_non_routed_skills": n_other,
            "n_byte_identical": n_identical,
            "locality_rate": (n_identical / n_other) if n_other else 1.0,
            "mismatches": mismatches,
        }

    def export_markdown_manual(self) -> str:
        header = f"# Modular Skill SOP Library — Domain: `{self.domain}`\n"
        body = "\n\n---\n\n".join(self.skills[sid].to_markdown() for sid in sorted(self.skills.keys()))
        return header + "\n" + body + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "skills": {sid: self.skills[sid].to_dict() for sid in sorted(self.skills.keys())},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SkillLibrary:
        lib = cls(domain=str(d["domain"]))
        for sid, sd in d.get("skills", {}).items():
            lib.skills[sid] = SkillSOP.from_dict(sd)
        return lib


@dataclass(frozen=True)
class SkillFault:
    """Exact or partial atomic fault localized by inverting external DomainSpec."""

    case_id: str
    skill_id: str
    fault_type: str  # "FN" | "FP" | "VALUE_ERROR" | "PARTIAL_AMBIGUOUS"
    pred_value: Any
    gold_value: Any


@dataclass
class DomainSpec:
    """External public domain specification S_D (disclosing invertibility & custom adapter)."""

    domain: str
    spec_source: str
    composition_type: str  # "set" | "functional" | "boolean" | "identity"
    invertibility: str  # "exact" | "partial" | "identity_trivial"
    custom_adapter_note: str
    seed_library: SkillLibrary

    @staticmethod
    def localize_binary_faults(
        case_id: str,
        pred_atoms: dict[str, int],
        gold_atoms: dict[str, int | None],
    ) -> list[SkillFault]:
        """Specification-inverted exact/partial fault localization (ZERO LLM guessing!).

        If gold_atoms[sid] is None (ambiguous under partial inversion), skip blaming that skill.
        """
        faults: list[SkillFault] = []
        for sid in sorted(gold_atoms.keys()):
            g = gold_atoms[sid]
            if g is None:
                continue
            p = int(pred_atoms.get(sid, 0))
            if g == 1 and p == 0:
                faults.append(SkillFault(case_id=case_id, skill_id=sid, fault_type="FN", pred_value=0, gold_value=1))
            elif g == 0 and p == 1:
                faults.append(SkillFault(case_id=case_id, skill_id=sid, fault_type="FP", pred_value=1, gold_value=0))
        return faults
