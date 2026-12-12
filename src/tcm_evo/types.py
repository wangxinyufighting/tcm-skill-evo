from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field


@dataclass
class Case:
    cid: str
    text: str
    herbs: list[str]
    split: str = "train"
    text_key: str = ""
    strata: list[str] = field(default_factory=list)

    def public(self) -> dict:
        return {"cid": self.cid, "text": self.text, "text_key": self.text_key}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> Case:
        return cls(**copy.deepcopy(value))


@dataclass
class Prescription:
    slot_id: str
    herbs: list[str] = field(default_factory=list)
    principle: str = ""
    reasoning: str = ""
    syndrome: str = ""
    formula: str = ""
    skill_id: str | None = None
    skill_version: int | None = None
    oov: list[str] = field(default_factory=list)
    ok: bool = True
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> Prescription:
        return cls(**copy.deepcopy(value))


@dataclass
class EvalResult:
    slot_id: str
    f1: float = 0.0
    ndcg5: float = 0.0
    soft_f1: float = 0.0
    cat_f1: float = 0.0
    p5: float = 0.0
    r5: float = 0.0
    f1_5: float = 0.0
    p10: float = 0.0
    r10: float = 0.0
    s_gold: float = 0.0
    k_sym: float = 0.0
    k_mono: float = 0.0
    k_kg: float = 0.0
    k_raw: float = 0.0
    kb_norm: float = 0.0
    kb_weight: float = 0.0
    penalty: float = 0.0
    utility: float = 0.0
    risk: int = 0
    new_risk: int = 0
    ok: bool = True
    failure_type: str = ""
    alternative_utility: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> EvalResult:
        return cls(**copy.deepcopy(value))


@dataclass
class BucketResult:
    good: list[str] = field(default_factory=list)
    bad: list[str] = field(default_factory=list)
    noise: list[str] = field(default_factory=list)
    alternative: list[str] = field(default_factory=list)
    scores: dict[str, EvalResult] = field(default_factory=dict)

    @property
    def contrastive(self) -> bool:
        return bool(self.good and self.bad)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> BucketResult:
        data = copy.deepcopy(value)
        data["scores"] = {key: EvalResult.from_dict(item) for key, item in data["scores"].items()}
        return cls(**data)


@dataclass
class GraphEdge:
    source: str
    target: str
    kind: str
    evidence: list[str] = field(default_factory=list)
    boundary: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> GraphEdge:
        return cls(**copy.deepcopy(value))


@dataclass
class SkillCard:
    sid: str
    trigger: list[str]
    reasoning: str
    syndrome: str
    principle: str
    core_herbs: list[str]
    core_roles: dict[str, str] = field(default_factory=dict)
    modifications: list[dict] = field(default_factory=list)
    pitfalls: list[str] = field(default_factory=list)
    links: list[GraphEdge] = field(default_factory=list)
    version: int = 1
    history: list[dict] = field(default_factory=list)
    stats: dict[str, dict] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    status: str = "active"
    kind: str = "syndrome"
    formula: str = ""
    avoid_herbs: list[str] = field(default_factory=list)
    herb_weights: dict[str, float] = field(default_factory=dict)

    def body(self) -> dict:
        fields = ("trigger", "reasoning", "syndrome", "principle", "formula", "core_herbs", "core_roles",
                  "modifications", "pitfalls", "evidence", "kind", "avoid_herbs", "herb_weights")
        return copy.deepcopy({key: getattr(self, key) for key in fields})

    def prompt_view(self) -> dict:
        body = self.body()
        body["evidence"] = body["evidence"][-8:]
        for modification in body["modifications"]:
            modification["evidence"] = modification["evidence"][-4:]
        return {"sid": self.sid, "version": self.version, **body,
                "links": [link.to_dict() for link in self.links]}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> SkillCard:
        data = copy.deepcopy(value)
        data["links"] = [GraphEdge.from_dict(item) for item in data.get("links", [])]
        return cls(**data)
