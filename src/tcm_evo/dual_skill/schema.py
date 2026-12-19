from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class DeliberativeOutput:
    """System-2 structured Li-Fa-Fang-Yao perception & rich candidate plan."""

    register: str = "历代古方"
    population: str = "通用"
    pathogenesis_tags: list[str] = field(default_factory=list)
    syndrome: str = ""
    principle: str = ""
    formula: str = ""
    primary_herbs: list[dict] = field(default_factory=list)  # [{"herb": str, "role": str}]
    alt_syndrome: str = ""
    alt_herbs: list[str] = field(default_factory=list)
    reasoning: str = ""
    ok: bool = True
    error: str = ""
    oov: list[str] = field(default_factory=list)

    @property
    def herbs(self) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for item in self.primary_herbs:
            h = item.get("herb", "") if isinstance(item, dict) else str(item)
            if h and h not in seen:
                seen.add(h)
                out.append(h)
        return out

    @property
    def all_candidates(self) -> list[str]:
        out = list(self.herbs)
        seen = set(out)
        for h in self.alt_herbs:
            if h and h not in seen:
                seen.add(h)
                out.append(h)
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> DeliberativeOutput:
        allowed = {
            "register", "population", "pathogenesis_tags", "syndrome", "principle",
            "formula", "primary_herbs", "alt_syndrome", "alt_herbs", "reasoning",
            "ok", "error", "oov",
        }
        clean = {k: v for k, v in data.items() if k in allowed}
        return cls(**clean)


@dataclass
class PlaybookBullet:
    """ACE-style itemized clinical principle autonomously evolved by the agent."""

    bid: str
    category: str  # register | differentiation | substitution | pitfall
    text: str
    evidence_cids: list[str] = field(default_factory=list)
    status: str = "active"  # provisional | active | pruned
    uses: int = 0
    alpha: float = 1.0
    beta: float = 1.0
    delta_p5_sum: float = 0.0
    created_step: int = 0

    def prompt_view(self) -> dict:
        return {"bid": self.bid, "category": self.category, "rule": self.text}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PlaybookBullet:
        return cls(**data)


@dataclass
class SyndromeSkill:
    """System-2 structured differential syndrome & formula archetype skill."""

    sid: str
    triggers: list[str]
    pathogenesis: list[str]
    syndrome: str
    principle: str
    formula: str
    core_herbs: list[str]
    modifications: list[dict] = field(default_factory=list)
    differential_note: str = ""
    avoid_herbs: list[str] = field(default_factory=list)
    evidence_cids: list[str] = field(default_factory=list)
    status: str = "provisional"  # provisional | active | pruned
    uses: int = 0
    alpha: float = 1.0
    beta: float = 1.0
    delta_p5_sum: float = 0.0
    created_step: int = 0

    def prompt_view(self) -> dict:
        out: dict = {
            "sid": self.sid,
            "triggers": self.triggers[:5],
            "syndrome": self.syndrome,
            "principle": self.principle,
            "formula": self.formula,
            "core_herbs": self.core_herbs[:6],
        }
        if self.differential_note:
            out["differential"] = self.differential_note[:160]
        if self.modifications:
            out["modifications"] = self.modifications[:3]
        if self.avoid_herbs:
            out["avoid_herbs"] = self.avoid_herbs[:4]
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SyndromeSkill:
        return cls(**data)


@dataclass
class SkillAuditTrace:
    """Full per-case explainable clinical trace linking recommendations to learned skills."""

    concepts: list[str] = field(default_factory=list)
    playbook_ids: list[str] = field(default_factory=list)
    syndrome_skill_ids: list[str] = field(default_factory=list)
    top_herb_explanations: list[dict] = field(default_factory=list)
    safety_blocked: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SkillAuditTrace:
        return cls(**data)


@dataclass
class FormulaSyndromeCard:
    """Explicit Hierarchical Li-Fa-Fang-Yao Formula-Syndrome Skill Card graduated via Group-KFold OOF."""

    fid: str
    name: str
    kind: str  # "named" | "macro" | "micro"
    n_cases: int
    li: str
    fa: str
    triggers: list[str] = field(default_factory=list)
    jun_herbs: list[str] = field(default_factory=list)
    chen_herbs: list[str] = field(default_factory=list)
    zuoshi_herbs: list[str] = field(default_factory=list)
    oof_p5: float = 0.0
    baseline_p5: float = 0.0
    status: str = "active"
    verification_status: str = ""
    verification_overlap: float = 0.0

    @property
    def core_herbs(self) -> list[str]:
        return (self.jun_herbs + self.chen_herbs + self.zuoshi_herbs)[:6]

    def consultation_view(self) -> dict:
        return {
            "fid": self.fid,
            "card": self.name,
            "li_fa": f"{self.li} → {self.fa}",
            "triggers": self.triggers[:4],
            "jun_chen": (self.jun_herbs + self.chen_herbs)[:5],
            "zuo_shi": self.zuoshi_herbs[:3],
        }

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> FormulaSyndromeCard:
        allowed = {
            "fid", "name", "kind", "n_cases", "li", "fa", "triggers",
            "jun_herbs", "chen_herbs", "zuoshi_herbs", "oof_p5", "baseline_p5", "status",
            "verification_status", "verification_overlap",
        }
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class LFFYAuditTrace:
    """Doctor-readable 4-stage Hierarchical Li-Fa-Fang-Yao reasoning & skill attribution trace."""

    clinical_signs: list[str] = field(default_factory=list)
    inferred_li: list[dict] = field(default_factory=list)
    inferred_fa: list[dict] = field(default_factory=list)
    activated_formula_cards: list[dict] = field(default_factory=list)
    consultation_audit: dict = field(default_factory=dict)
    playbook_ids: list[str] = field(default_factory=list)
    top_precedents: list[dict] = field(default_factory=list)
    top_herb_explanations: list[dict] = field(default_factory=list)
    safety_blocked: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> LFFYAuditTrace:
        allowed = {
            "clinical_signs", "inferred_li", "inferred_fa", "activated_formula_cards",
            "consultation_audit", "playbook_ids", "top_precedents",
            "top_herb_explanations", "safety_blocked",
        }
        return cls(**{k: v for k, v in data.items() if k in allowed})
