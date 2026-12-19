"""Strict gold-separated schemas, gold store, memory store, and agent interface."""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CaseInput:
    """Strictly label-blind clinical case input.

    Physical invariant: MUST NEVER contain ground-truth herbs (`y`) or hidden
    physician rationale annotations (`disease`, `syndrome`, `treatment`, `formula`).
    """

    case_id: str
    text: str
    text_key: str
    split: str = "train"
    doctor_id: str = ""
    patient_group_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        forbidden = {"herbs", "raw_herbs", "gold", "y", "syndrome", "treatment", "formula", "disease"}
        bad = forbidden.intersection(self.metadata.keys())
        if bad:
            raise ValueError(f"CaseInput.metadata contains forbidden label keys: {sorted(bad)}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "text": self.text,
            "text_key": self.text_key,
            "split": self.split,
            "doctor_id": self.doctor_id,
            "patient_group_id": self.patient_group_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CaseInput:
        return cls(
            case_id=str(d["case_id"]),
            text=str(d["text"]),
            text_key=str(d["text_key"]),
            split=str(d.get("split", "train")),
            doctor_id=str(d.get("doctor_id", "")),
            patient_group_id=str(d.get("patient_group_id", "")),
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass(frozen=True)
class CaseGold:
    """Ground-truth prescription and optional hidden clinical rationale annotations."""

    case_id: str
    herbs: tuple[str, ...]
    raw_herbs: tuple[str, ...] = ()
    disease: tuple[str, ...] = ()
    syndrome: tuple[str, ...] = ()
    treatment: tuple[str, ...] = ()
    formula: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "herbs": list(self.herbs),
            "raw_herbs": list(self.raw_herbs),
            "disease": list(self.disease),
            "syndrome": list(self.syndrome),
            "treatment": list(self.treatment),
            "formula": list(self.formula),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CaseGold:
        return cls(
            case_id=str(d["case_id"]),
            herbs=tuple(str(x) for x in d.get("herbs") or ()),
            raw_herbs=tuple(str(x) for x in d.get("raw_herbs") or ()),
            disease=tuple(str(x) for x in d.get("disease") or ()),
            syndrome=tuple(str(x) for x in d.get("syndrome") or ()),
            treatment=tuple(str(x) for x in d.get("treatment") or ()),
            formula=tuple(str(x) for x in d.get("formula") or ()),
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass
class Prediction:
    """Structured prediction persisted to disk before gold reveal."""

    case_id: str
    herbs: list[str] = field(default_factory=list)
    syndrome: list[str] = field(default_factory=list)
    treatment: list[str] = field(default_factory=list)
    formula: list[str] = field(default_factory=list)
    reasoning: str = ""
    ok: bool = True
    error: str = ""
    raw_response: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Prediction:
        return cls(
            case_id=str(d["case_id"]),
            herbs=[str(x) for x in d.get("herbs") or []],
            syndrome=[str(x) for x in d.get("syndrome") or []],
            treatment=[str(x) for x in d.get("treatment") or []],
            formula=[str(x) for x in d.get("formula") or []],
            reasoning=str(d.get("reasoning", "")),
            ok=bool(d.get("ok", True)),
            error=str(d.get("error", "")),
            raw_response=str(d.get("raw_response", "")),
            meta=dict(d.get("meta") or {}),
        )


class GoldStore:
    """Physically isolated ground-truth store enforcing post-persistence reveal."""

    def __init__(self, golds: dict[str, CaseGold]):
        self._golds: dict[str, CaseGold] = dict(golds)
        self.revealed_order: list[str] = []

    def __len__(self) -> int:
        return len(self._golds)

    def has(self, case_id: str) -> bool:
        return case_id in self._golds

    def reveal(self, case_id: str, *, require_persisted_file: Path | None = None) -> CaseGold:
        if require_persisted_file is not None and not Path(require_persisted_file).exists():
            raise RuntimeError(
                f"Refusing to reveal gold for {case_id}: prediction file {require_persisted_file} does not exist"
            )
        if case_id not in self._golds:
            raise KeyError(f"Unknown case_id in GoldStore: {case_id}")
        self.revealed_order.append(case_id)
        return self._golds[case_id]


@dataclass
class MemoryRecord:
    """One revealed training observation stored inside MemoryState."""

    case_id: str
    text: str
    text_key: str
    doctor_id: str
    herbs: tuple[str, ...]
    # Hidden rationales are NOT exposed to standard Case-RAG retrieval by default,
    # and are only kept if explicitly opted in.
    syndrome: tuple[str, ...] = ()
    treatment: tuple[str, ...] = ()
    formula: tuple[str, ...] = ()


class MemoryState:
    """Online memory containing strictly revealed `train` cases only."""

    def __init__(self) -> None:
        self._records: dict[str, MemoryRecord] = {}
        self._order: list[str] = []
        self._version: int = 0
        self.extra: dict[str, Any] = {}

    @property
    def version(self) -> int:
        return self._version

    def __len__(self) -> int:
        return len(self._records)

    def add(
        self,
        case_input: CaseInput,
        gold: CaseGold,
        *,
        include_rationale: bool = False,
    ) -> None:
        if case_input.split != "train":
            raise ValueError(
                f"MemoryState accepts ONLY train cases; refused {case_input.case_id} (split={case_input.split!r})"
            )
        if case_input.case_id != gold.case_id:
            raise ValueError(f"Mismatched case_id: {case_input.case_id} vs {gold.case_id}")
        if case_input.case_id in self._records:
            raise ValueError(f"Duplicate train case in MemoryState: {case_input.case_id}")
        rec = MemoryRecord(
            case_id=case_input.case_id,
            text=case_input.text,
            text_key=case_input.text_key,
            doctor_id=case_input.doctor_id,
            herbs=tuple(gold.herbs),
            syndrome=tuple(gold.syndrome) if include_rationale else (),
            treatment=tuple(gold.treatment) if include_rationale else (),
            formula=tuple(gold.formula) if include_rationale else (),
        )
        self._records[case_input.case_id] = rec
        self._order.append(case_input.case_id)
        self._version += 1

    def records(
        self,
        *,
        exclude_case_id: str | None = None,
        exclude_text_key: str | None = None,
    ) -> list[MemoryRecord]:
        out: list[MemoryRecord] = []
        for cid in self._order:
            rec = self._records[cid]
            if exclude_case_id is not None and rec.case_id == exclude_case_id:
                continue
            if exclude_text_key is not None and rec.text_key == exclude_text_key:
                continue
            out.append(rec)
        return out

    def assert_disjoint_from(self, cases: list[CaseInput]) -> None:
        train_ids = set(self._records.keys())
        train_keys = {r.text_key for r in self._records.values()}
        for c in cases:
            if c.case_id in train_ids:
                raise ValueError(f"Eval case_id {c.case_id} overlaps training memory")
            if c.text_key in train_keys:
                raise ValueError(f"Eval text_key {c.text_key} ({c.case_id}) overlaps training memory")

    def get(self, case_id: str) -> MemoryRecord | None:
        return self._records.get(case_id)

    def snapshot_ids(self) -> list[str]:
        return list(self._order)

    def clone(self) -> MemoryState:
        return copy.deepcopy(self)


class BaseAgent(ABC):
    """Unified interface for all prescribing baselines and evolving agents."""

    name: str = "base"

    @abstractmethod
    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        """Produce a prescription (and optional rationale) from label-blind CaseInput + MemoryState."""

    def update(
        self,
        memory: MemoryState,
        case_input: CaseInput,
        pred: Prediction,
        gold: CaseGold,
    ) -> None:
        """Default online update: reveal train case into shared MemoryState."""
        memory.add(case_input, gold)
