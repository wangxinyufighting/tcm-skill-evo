"""DiffSkill: Grounded, Programmatically-Verified Differential Prescribing Skill Library (P3).

Strictly adheres to the `rskill` zero-leakage online learning protocol:
  - Inherits `EvolvingAgent` (`BaseAgent`), works seamlessly inside `OnlineEngine`
    (`predict -> flush+fsync -> reveal -> update`).
  - Strictly observes ONLY `gold.herbs` during training (NEVER reads hidden
    physician `syndrome / treatment / formula / disease`).
  - Computes core herbs (`>=40%`), op lift/precision stats, and `net_noncore_f1_gain`
    strictly over already-revealed training cases (zero future leakage).
  - Enforces hard verbatim source-text grounding on every trigger clause before
    any candidate enters programmatic verification.
  - Supports 2 main variants (`diffskill`, `diffskill_proto`) and all 5 ablations
    (`diffskill_add_only`, `diffskill_no_verify`, `diffskill_no_trigger`,
    `diffskill_programmatic`, plus `diffskill` vs `diffskill_proto`).
"""
from __future__ import annotations

import collections
import copy
import json
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from ..baselines import _extract_list, clip_text, estimate_tokens
from ..data import HerbNormalizer
from ..metrics import compute_core_herbs, noncore_metrics_at_k
from ..schema import CaseGold, CaseInput, MemoryState, Prediction
from .base import (
    UNIFIED_PRESCRIBE_SYSTEM_PROMPT,
    Embedder,
    EvolvingAgent,
    TfidfSVDEmbedder,
    format_herb_list,
    gold_herbs_only,
    parse_prescription_response,
)

# ---------------------------------------------------------------------------
# Strict Grounding Normalization & Trigger Matching
# ---------------------------------------------------------------------------

_FULL_TO_HALF_PUNCT = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "；": ";",
        "：": ":",
        "、": ",",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "！": "!",
        "？": "?",
        "－": "-",
        "—": "-",
        "　": " ",
    }
)

_EDGE_PUNCT = ",.;:()[]\"'!?-_/· "


def normalize_for_grounding(text: str) -> str:
    """Normalize text for strict verbatim grounding: ONLY whitespace and full/half-width punctuation."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = s.translate(_FULL_TO_HALF_PUNCT)
    s = re.sub(r"\s+", "", s)
    return s


def _normalize_clause(clause: str) -> str:
    return normalize_for_grounding(clause).strip(_EDGE_PUNCT)


# ---------------------------------------------------------------------------
# Skill Library Data Structures
# ---------------------------------------------------------------------------

TriggerLogic = Literal["all_of", "any_of"]
OpType = Literal["ADD", "SUPPRESS", "REPLACE"]
ApplyMode = Literal["llm", "programmatic"]

VALID_OPS: tuple[OpType, ...] = ("ADD", "SUPPRESS", "REPLACE")


@dataclass
class SkillTrigger:
    """Structured symptom/sign/tongue/pulse trigger grounded verbatim in source EMR text."""

    logic: TriggerLogic = "all_of"
    clauses: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.logic not in ("all_of", "any_of"):
            raise ValueError(f"Invalid trigger logic: {self.logic!r}; expected 'all_of' or 'any_of'")
        self.clauses = [str(c).strip() for c in self.clauses if str(c).strip()]

    def to_dict(self) -> dict[str, Any]:
        return {"logic": self.logic, "clauses": list(self.clauses)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SkillTrigger:
        raw_logic = str(d.get("logic", "all_of")).strip().lower()
        logic: TriggerLogic = "any_of" if raw_logic == "any_of" else "all_of"
        raw_clauses = d.get("clauses") or []
        if isinstance(raw_clauses, str):
            raw_clauses = [raw_clauses]
        return cls(logic=logic, clauses=[str(c).strip() for c in raw_clauses if str(c).strip()])


def find_ungrounded_clauses(trigger: SkillTrigger, source_text: str) -> list[str]:
    """Return trigger clauses that cannot be found verbatim in `source_text` after whitespace/punct norm."""
    norm_src = normalize_for_grounding(source_text)
    if not trigger.clauses:
        return ["<empty_clauses>"]
    ungrounded: list[str] = []
    for cl in trigger.clauses:
        nc = _normalize_clause(cl)
        if not nc or nc not in norm_src:
            ungrounded.append(cl)
    return ungrounded


def verify_trigger_grounding(trigger: SkillTrigger, source_text: str) -> bool:
    """Hard verbatim grounding check: True iff EVERY trigger clause appears in `source_text`.

    Only whitespace collapsing and full/half-width punctuation normalization are allowed.
    Empty clause lists or any single ungrounded clause immediately returns False.
    """
    if not trigger.clauses:
        return False
    return len(find_ungrounded_clauses(trigger, source_text)) == 0


TriggerMatcherFn = Callable[[SkillTrigger, str], bool]


def match_trigger(
    trigger: SkillTrigger,
    text: str,
    *,
    custom_matcher: TriggerMatcherFn | None = None,
) -> bool:
    """Match a `SkillTrigger` against case EMR text (lexical default + optional cached matcher hook)."""
    if not trigger.clauses:
        return False
    if custom_matcher is not None:
        return bool(custom_matcher(trigger, text))
    norm_text = normalize_for_grounding(text)
    norm_clauses = [_normalize_clause(c) for c in trigger.clauses]
    norm_clauses = [c for c in norm_clauses if c]
    if not norm_clauses:
        return False
    if trigger.logic == "all_of":
        return all(c in norm_text for c in norm_clauses)
    return any(c in norm_text for c in norm_clauses)


@dataclass
class SkillRationale:
    """Human-readable clinical rationale (used for interpretability & rationale alignment audit)."""

    syndrome: list[str] = field(default_factory=list)
    treatment: list[str] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "syndrome": list(self.syndrome),
            "treatment": list(self.treatment),
            "explanation": str(self.explanation),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SkillRationale:
        return cls(
            syndrome=_extract_list(d.get("syndrome")),
            treatment=_extract_list(d.get("treatment")),
            explanation=str(d.get("explanation", "") or "").strip(),
        )


@dataclass
class SkillOp:
    """One atomic differential prescription edit operation (`ADD`, `SUPPRESS`, or `REPLACE`)."""

    op: OpType
    from_herb: str = ""
    to_herb: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        op_u = str(self.op).strip().upper()
        if op_u not in VALID_OPS:
            raise ValueError(f"Invalid SkillOp type: {self.op!r}; expected one of {VALID_OPS}")
        self.op = op_u  # type: ignore[assignment]
        self.from_herb = str(self.from_herb or "").strip()
        self.to_herb = str(self.to_herb or "").strip()
        self.reason = str(self.reason or "").strip()

    def normalize(self, normalizer: HerbNormalizer) -> SkillOp | None:
        """Return a canonicalized `SkillOp`, or `None` if malformed after normalization."""
        fh = normalizer.normalize(self.from_herb) if self.from_herb else ""
        th = normalizer.normalize(self.to_herb) if self.to_herb else ""
        if self.op == "ADD":
            if not th:
                return None
            return SkillOp(op="ADD", from_herb="", to_herb=th, reason=self.reason)
        if self.op == "SUPPRESS":
            if not fh:
                return None
            return SkillOp(op="SUPPRESS", from_herb=fh, to_herb="", reason=self.reason)
        # REPLACE
        if not fh or not th or fh == th:
            return None
        return SkillOp(op="REPLACE", from_herb=fh, to_herb=th, reason=self.reason)

    def canonical_key(self) -> tuple[str, str, str]:
        return (self.op, self.from_herb, self.to_herb)

    def format_short(self) -> str:
        if self.op == "ADD":
            base = f"ADD({self.to_herb})"
        elif self.op == "SUPPRESS":
            base = f"SUPPRESS({self.from_herb})"
        else:
            base = f"REPLACE({self.from_herb} -> {self.to_herb})"
        return f"{base}：{self.reason}" if self.reason else base

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "from_herb": self.from_herb,
            "to_herb": self.to_herb,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SkillOp:
        return cls(
            op=str(d.get("op", "")).strip().upper(),  # type: ignore[arg-type]
            from_herb=str(d.get("from_herb", "") or "").strip(),
            to_herb=str(d.get("to_herb", "") or "").strip(),
            reason=str(d.get("reason", "") or "").strip(),
        )


@dataclass
class OpStats:
    """Programmatically computed empirical statistics for a single `SkillOp`."""

    op: str
    from_herb: str = ""
    to_herb: str = ""
    applied_count: int = 0
    hit_count: int = 0
    cond_prob: float = 0.0
    base_rate: float = 0.0
    lift: float = 0.0
    passed: bool = False
    # Extra breakdown for REPLACE (suppress side + add side)
    suppress_prob: float = 0.0
    suppress_base_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "from_herb": self.from_herb,
            "to_herb": self.to_herb,
            "applied_count": int(self.applied_count),
            "hit_count": int(self.hit_count),
            "cond_prob": float(self.cond_prob),
            "base_rate": float(self.base_rate),
            "lift": float(self.lift),
            "passed": bool(self.passed),
            "suppress_prob": float(self.suppress_prob),
            "suppress_base_rate": float(self.suppress_base_rate),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> OpStats:
        return cls(
            op=str(d.get("op", "")),
            from_herb=str(d.get("from_herb", "")),
            to_herb=str(d.get("to_herb", "")),
            applied_count=int(d.get("applied_count", 0)),
            hit_count=int(d.get("hit_count", 0)),
            cond_prob=float(d.get("cond_prob", 0.0)),
            base_rate=float(d.get("base_rate", 0.0)),
            lift=float(d.get("lift", 0.0)),
            passed=bool(d.get("passed", False)),
            suppress_prob=float(d.get("suppress_prob", 0.0)),
            suppress_base_rate=float(d.get("suppress_base_rate", 0.0)),
        )


@dataclass
class SkillStats:
    """100% programmatically computed verification statistics on revealed training cases."""

    support: int = 0
    trigger_precision: float = 0.0
    positive_gain_count: int = 0
    negative_or_zero_count: int = 0
    op_stats: list[OpStats] = field(default_factory=list)
    net_noncore_f1_gain: float = 0.0
    utility_score: float = 0.0
    verified_at_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "support": int(self.support),
            "trigger_precision": float(self.trigger_precision),
            "positive_gain_count": int(self.positive_gain_count),
            "negative_or_zero_count": int(self.negative_or_zero_count),
            "op_stats": [os.to_dict() for os in self.op_stats],
            "net_noncore_f1_gain": float(self.net_noncore_f1_gain),
            "utility_score": float(self.utility_score),
            "verified_at_step": int(self.verified_at_step),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SkillStats:
        return cls(
            support=int(d.get("support", 0)),
            trigger_precision=float(d.get("trigger_precision", 0.0)),
            positive_gain_count=int(d.get("positive_gain_count", 0)),
            negative_or_zero_count=int(d.get("negative_or_zero_count", 0)),
            op_stats=[OpStats.from_dict(x) for x in (d.get("op_stats") or [])],
            net_noncore_f1_gain=float(d.get("net_noncore_f1_gain", 0.0)),
            utility_score=float(d.get("utility_score", 0.0)),
            verified_at_step=int(d.get("verified_at_step", 0)),
        )


@dataclass
class DiffSkill:
    """One verified differential prescribing skill belonging to a single doctor's library."""

    skill_id: str
    trigger: SkillTrigger
    rationale: SkillRationale
    ops: list[SkillOp]
    base_formula: list[str] = field(default_factory=list)
    prototypes: list[str] = field(default_factory=list)
    stats: SkillStats = field(default_factory=SkillStats)
    created_step: int = 0
    updated_step: int = 0
    active: bool = True
    retire_reason: str = ""

    def ops_signature(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(sorted(op.canonical_key() for op in self.ops))

    def embedding_text(self) -> str:
        trig_str = f"{self.trigger.logic}: {' | '.join(self.trigger.clauses)}"
        rat_str = " ".join(self.rationale.syndrome + self.rationale.treatment) + " " + self.rationale.explanation
        ops_str = " ; ".join(op.format_short() for op in self.ops)
        return f"{trig_str}\n{rat_str}\n{ops_str}".strip()

    def render_text(self, *, include_stats: bool = True) -> str:
        logic_zh = "全部满足" if self.trigger.logic == "all_of" else "满足任一"
        trig_s = f"[{logic_zh}] " + " / ".join(self.trigger.clauses)
        ops_s = "；".join(op.format_short() for op in self.ops)
        rat_parts: list[str] = []
        if self.rationale.syndrome:
            rat_parts.append("证候:" + "、".join(self.rationale.syndrome))
        if self.rationale.treatment:
            rat_parts.append("治法:" + "、".join(self.rationale.treatment))
        if self.base_formula:
            rat_parts.append("参考基础方:" + "、".join(self.base_formula))
        if self.rationale.explanation:
            rat_parts.append(self.rationale.explanation)
        rat_s = " | ".join(rat_parts)
        header = f"[{self.skill_id}]"
        if include_stats:
            header += (
                f" (supp={self.stats.support}, prec={self.stats.trigger_precision*100:.0f}%, "
                f"ΔNC_F1={self.stats.net_noncore_f1_gain*100:+.1f}pp, util={self.stats.utility_score:.3f})"
            )
        return f"{header}\n触发条件：{trig_s}\n差分操作：{ops_s}\n临床理法：{rat_s}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "trigger": self.trigger.to_dict(),
            "rationale": self.rationale.to_dict(),
            "base_formula": list(self.base_formula),
            "ops": [op.to_dict() for op in self.ops],
            "prototypes": list(self.prototypes[:3]),
            "stats": self.stats.to_dict(),
            "created_step": int(self.created_step),
            "updated_step": int(self.updated_step),
            "active": bool(self.active),
            "retire_reason": str(self.retire_reason),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DiffSkill:
        return cls(
            skill_id=str(d["skill_id"]),
            trigger=SkillTrigger.from_dict(d.get("trigger") or {}),
            rationale=SkillRationale.from_dict(d.get("rationale") or {}),
            base_formula=[str(x).strip() for x in (d.get("base_formula") or []) if str(x).strip()],
            ops=[SkillOp.from_dict(x) for x in (d.get("ops") or [])],
            prototypes=[str(x).strip() for x in (d.get("prototypes") or []) if str(x).strip()][:3],
            stats=SkillStats.from_dict(d.get("stats") or {}),
            created_step=int(d.get("created_step", 0)),
            updated_step=int(d.get("updated_step", 0)),
            active=bool(d.get("active", True)),
            retire_reason=str(d.get("retire_reason", "")),
        )


class DiffSkillLibrary:
    """Per-doctor independent library of verified differential prescribing skills."""

    def __init__(self) -> None:
        self.skills: list[DiffSkill] = []
        self.retired_skills: list[DiffSkill] = []
        self.next_id: int = 1
        self.audit_counters: dict[str, int] = {
            "proposed": 0,
            "accepted": 0,
            "rejected_ungrounded": 0,
            "rejected_verifier": 0,
            "rejected_malformed": 0,
            "merged": 0,
            "split_refined": 0,
            "retired": 0,
        }

    def allocate_id(self) -> str:
        sid = f"DS{self.next_id:03d}"
        self.next_id += 1
        return sid

    def active_skills(self) -> list[DiffSkill]:
        return sorted(
            [s for s in self.skills if s.active],
            key=lambda s: (-float(s.stats.utility_score), -int(s.stats.support), s.skill_id),
        )

    def get(self, skill_id: str) -> DiffSkill | None:
        for s in self.skills:
            if s.skill_id == skill_id:
                return s
        return None

    def add(self, skill: DiffSkill) -> None:
        self.skills.append(skill)

    def retire(self, skill: DiffSkill, reason: str) -> None:
        skill.active = False
        skill.retire_reason = reason
        self.skills = [s for s in self.skills if s.skill_id != skill.skill_id]
        self.retired_skills.append(skill)
        self.audit_counters["retired"] = int(self.audit_counters.get("retired", 0)) + 1

    def slice_by_token_budget(self, max_tokens: int) -> list[DiffSkill]:
        """Return highest-utility active skills whose combined rendered tokens fit within `max_tokens`."""
        if max_tokens <= 0:
            return []
        chosen: list[DiffSkill] = []
        used = 0
        for sk in self.active_skills():
            tok = estimate_tokens(sk.render_text(include_stats=True))
            if used + tok <= max_tokens:
                chosen.append(sk)
                used += tok
        return chosen

    def sub_library_by_token_budget(self, max_tokens: int) -> DiffSkillLibrary:
        """Return a shallow-copied `DiffSkillLibrary` truncated to `max_tokens` by descending utility."""
        sub = DiffSkillLibrary()
        sub.skills = [copy.deepcopy(s) for s in self.slice_by_token_budget(max_tokens)]
        sub.retired_skills = [copy.deepcopy(s) for s in self.retired_skills]
        sub.next_id = self.next_id
        sub.audit_counters = dict(self.audit_counters)
        return sub

    def render_text(self) -> str:
        act = self.active_skills()
        header = (
            f"# DiffSkill Library (active={len(act)}, retired={len(self.retired_skills)}, "
            f"rejected_ungrounded={self.audit_counters.get('rejected_ungrounded', 0)}, "
            f"rejected_verifier={self.audit_counters.get('rejected_verifier', 0)}, "
            f"merged={self.audit_counters.get('merged', 0)}, "
            f"split_refined={self.audit_counters.get('split_refined', 0)})"
        )
        if not act:
            return header + "\n（当前尚无通过验证的差分技能）"
        return header + "\n\n" + "\n\n".join(s.render_text(include_stats=True) for s in act)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skills": [s.to_dict() for s in self.skills],
            "retired_skills": [s.to_dict() for s in self.retired_skills],
            "next_id": int(self.next_id),
            "audit_counters": dict(self.audit_counters),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DiffSkillLibrary:
        lib = cls()
        lib.skills = [DiffSkill.from_dict(x) for x in (d.get("skills") or [])]
        lib.retired_skills = [DiffSkill.from_dict(x) for x in (d.get("retired_skills") or [])]
        lib.next_id = int(d.get("next_id", len(lib.skills) + len(lib.retired_skills) + 1))
        for k, v in (d.get("audit_counters") or {}).items():
            lib.audit_counters[str(k)] = int(v)
        return lib


@dataclass
class RevealedDraftRecord:
    """Label-safe revealed training record holding ONLY `(x, d0, y)` (NEVER hidden rationale)."""

    case_id: str
    text: str
    text_key: str
    d0_herbs: tuple[str, ...]
    gold_herbs: tuple[str, ...]

    @property
    def d0_top15(self) -> tuple[str, ...]:
        return self.d0_herbs[:15]

    @property
    def d0_top15_set(self) -> set[str]:
        return set(self.d0_herbs[:15])

    @property
    def gold_set(self) -> set[str]:
        return set(self.gold_herbs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "text": self.text,
            "text_key": self.text_key,
            "d0_herbs": list(self.d0_herbs),
            "gold_herbs": list(self.gold_herbs),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RevealedDraftRecord:
        return cls(
            case_id=str(d["case_id"]),
            text=str(d["text"]),
            text_key=str(d["text_key"]),
            d0_herbs=tuple(str(h) for h in (d.get("d0_herbs") or ())),
            gold_herbs=tuple(str(h) for h in (d.get("gold_herbs") or ())),
        )


# ---------------------------------------------------------------------------
# Herb Efficacy Category Table & Residual Diff Computation
# ---------------------------------------------------------------------------


def load_herb_efficacy_categories(
    herb_info_path: str | Path = "data/processed/herb_info.json",
    *,
    normalizer: HerbNormalizer | None = None,
) -> dict[str, set[str]]:
    """Load the 30-category herb efficacy map normalized through `HerbNormalizer`."""
    p = Path(herb_info_path)
    if not p.exists():
        return {}
    norm = normalizer or HerbNormalizer()
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for raw_h, info in raw.items():
        if not isinstance(info, dict):
            continue
        cats = [str(c).strip() for c in (info.get("categories") or []) if str(c).strip()]
        if not cats:
            continue
        nh = norm.normalize(raw_h)
        if nh:
            out.setdefault(nh, set()).update(cats)
    return out


def compute_residual_diff(
    d0_herbs: Sequence[str],
    gold_herbs: Sequence[str],
    *,
    herb_categories: Mapping[str, set[str]] | None = None,
    core_herbs: set[str] | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Compute residual discrepancies between draft `d0` Top-15 and revealed `gold.herbs`.

    Automatically pairs same-efficacy-category `(B, A, shared_categories)` replacement
    candidates using the 30-category `herb_info.json` mapping.
    """
    d0_top = list(dict.fromkeys(str(h).strip() for h in d0_herbs if str(h).strip()))[:top_k]
    g_list = list(dict.fromkeys(str(h).strip() for h in gold_herbs if str(h).strip()))
    d0_set = set(d0_top)
    g_set = set(g_list)
    core = set(core_herbs or ())

    missed_herbs = [h for h in g_list if h not in d0_set]
    false_positive_herbs = [h for h in d0_top if h not in g_set]
    noncore_missed = [h for h in missed_herbs if h not in core]
    noncore_fps = [h for h in false_positive_herbs if h not in core]

    replace_candidates: list[dict[str, Any]] = []
    if herb_categories:
        for b in false_positive_herbs:
            b_cats = herb_categories.get(b)
            if not b_cats:
                continue
            for a in missed_herbs:
                a_cats = herb_categories.get(a)
                if not a_cats:
                    continue
                shared = sorted(b_cats & a_cats)
                if shared:
                    replace_candidates.append(
                        {
                            "from_herb": b,
                            "to_herb": a,
                            "shared_categories": shared,
                            "both_noncore": (b not in core) and (a not in core),
                        }
                    )

    nc_score = noncore_metrics_at_k(d0_top, g_list, core, k=top_k)
    return {
        "d0_top15": d0_top,
        "missed_herbs": missed_herbs,
        "false_positive_herbs": false_positive_herbs,
        "noncore_missed_herbs": noncore_missed,
        "noncore_fp_herbs": noncore_fps,
        "same_category_replace_candidates": replace_candidates,
        "d0_noncore_f1": float(nc_score["f1"]),
        "residual_size": len(noncore_missed) + len(noncore_fps),
    }


# ---------------------------------------------------------------------------
# Programmatic Operation Application (Deterministic, 0 LLM calls)
# ---------------------------------------------------------------------------


def apply_ops_programmatically(
    d0_herbs: Sequence[str],
    ops_or_skills: Sequence[SkillOp] | Sequence[DiffSkill],
    *,
    top_k: int = 15,
    max_herbs: int = 30,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Deterministically apply `REPLACE / SUPPRESS / ADD` ops onto draft `d0_herbs`.

    Operates cleanly on the Top-`top_k` working prescription so:
      1. `REPLACE(B -> A)` swaps `B` in Top-`top_k` in-place with `A` (or removes `B` if `A`
         is already in Top-`top_k`), protecting `A`.
      2. `SUPPRESS(B)` deletes `B` from Top-`top_k` without dragging tail noise into Top-`top_k`.
      3. `ADD(A)` inserts `A` into Top-`top_k` (using open slots first, or evicting the lowest-
         ranked unprotected herb at the tail of Top-`top_k` so `A` actually enters Top-`top_k`).

    Returns `(edited_herbs, applied_ops_log)`.
    """
    dedup = list(dict.fromkeys(str(h).strip() for h in d0_herbs if str(h).strip()))
    top = list(dedup[:top_k])

    # Flatten ops while preserving skill ordering and tagging skill_id
    flat_ops: list[tuple[str, SkillOp]] = []
    for item in ops_or_skills:
        if isinstance(item, DiffSkill):
            for op in item.ops:
                flat_ops.append((item.skill_id, op))
        else:
            flat_ops.append(("", item))

    # Deterministic phase ordering: REPLACE -> SUPPRESS -> ADD
    replace_ops = [(sid, op) for sid, op in flat_ops if op.op == "REPLACE"]
    suppress_ops = [(sid, op) for sid, op in flat_ops if op.op == "SUPPRESS"]
    add_ops = [(sid, op) for sid, op in flat_ops if op.op == "ADD"]

    protected: set[str] = set()
    suppressed: set[str] = set()
    applied_log: list[dict[str, Any]] = []

    for sid, op in replace_ops:
        b, a = op.from_herb, op.to_herb
        if b in top and b not in protected:
            idx = top.index(b)
            if a in top:
                top.pop(idx)
                effect = "removed_b_a_already_present"
            else:
                top[idx] = a
                effect = "replaced_in_place"
            protected.add(a)
            suppressed.add(b)
            applied_log.append(
                {
                    "skill_id": sid,
                    "op": "REPLACE",
                    "from_herb": b,
                    "to_herb": a,
                    "effect": effect,
                }
            )

    for sid, op in suppress_ops:
        b = op.from_herb
        if b in top and b not in protected:
            top.remove(b)
            suppressed.add(b)
            applied_log.append(
                {
                    "skill_id": sid,
                    "op": "SUPPRESS",
                    "from_herb": b,
                    "to_herb": "",
                    "effect": "suppressed",
                }
            )

    for sid, op in add_ops:
        a = op.to_herb
        if not a or a in suppressed:
            continue
        if a in top:
            protected.add(a)
            continue
        if len(top) < top_k:
            top.append(a)
            protected.add(a)
            applied_log.append(
                {
                    "skill_id": sid,
                    "op": "ADD",
                    "from_herb": "",
                    "to_herb": a,
                    "effect": "added_open_slot",
                }
            )
        else:
            evict_idx = None
            for i in range(len(top) - 1, -1, -1):
                if top[i] not in protected:
                    evict_idx = i
                    break
            if evict_idx is not None:
                evicted = top.pop(evict_idx)
                top.append(a)
                protected.add(a)
                applied_log.append(
                    {
                        "skill_id": sid,
                        "op": "ADD",
                        "from_herb": evicted,
                        "to_herb": a,
                        "effect": "added_evicted_tail",
                    }
                )

    return top[:max_herbs], applied_log


# ---------------------------------------------------------------------------
# Programmatic Verifier (0 LLM calls, strictly over revealed train cases)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifierConfig:
    min_support: int = 3
    min_add_lift: float = 1.20
    min_add_prob: float = 0.30
    min_suppress_prob: float = 0.70
    min_suppress_applied: int = 2
    min_replace_applied: int = 2
    core_threshold: float = 0.40
    top_k: int = 15


def verify_skill_candidate(
    skill: DiffSkill,
    revealed_records: Sequence[RevealedDraftRecord],
    *,
    config: VerifierConfig = VerifierConfig(),
    ignore_trigger: bool = False,
    trigger_matcher: TriggerMatcherFn | None = None,
    step: int = 0,
) -> tuple[bool, SkillStats, list[tuple[RevealedDraftRecord, float]]]:
    """Programmatically verify a candidate `DiffSkill` strictly on revealed training cases (0 LLM calls).

    Core herbs (`>= config.core_threshold`) are computed strictly from `revealed_records`
    (zero future leakage). A candidate is accepted iff ALL 3 criteria hold:
      1. `support >= config.min_support`
      2. Every op in `skill.ops` passes its lift & conditional-precision criterion
      3. Mean `net_noncore_f1_gain` over covered cases is strictly `> 0`

    Returns `(accepted, stats, covered_case_deltas)`.
    """
    n_total = len(revealed_records)
    if n_total == 0 or not skill.ops:
        empty = SkillStats(verified_at_step=step)
        return False, empty, []

    core_herbs, _ = compute_core_herbs(
        [r.gold_herbs for r in revealed_records],
        threshold=config.core_threshold,
    )

    if ignore_trigger:
        covered = list(revealed_records)
    else:
        covered = [r for r in revealed_records if match_trigger(skill.trigger, r.text, custom_matcher=trigger_matcher)]

    support = len(covered)
    if support == 0:
        empty = SkillStats(support=0, verified_at_step=step)
        return False, empty, []

    # Per-op exact statistics
    op_stats_list: list[OpStats] = []
    for op in skill.ops:
        if op.op == "ADD":
            a = op.to_herb
            hit = sum(1 for r in covered if a in r.gold_set)
            cond_p = hit / float(support)
            base_cnt = sum(1 for r in revealed_records if a in r.gold_set)
            base_p = base_cnt / float(n_total)
            lift = (cond_p / base_p) if base_p > 0.0 else 0.0
            passed = (
                cond_p >= config.min_add_prob - 1e-12
                and cond_p > base_p + 1e-12
                and lift >= config.min_add_lift - 1e-12
            )
            op_stats_list.append(
                OpStats(
                    op="ADD",
                    from_herb="",
                    to_herb=a,
                    applied_count=support,
                    hit_count=hit,
                    cond_prob=cond_p,
                    base_rate=base_p,
                    lift=lift,
                    passed=passed,
                )
            )
        elif op.op == "SUPPRESS":
            b = op.from_herb
            cov_b = [r for r in covered if b in r.d0_top15_set]
            all_b = [r for r in revealed_records if b in r.d0_top15_set]
            applied = len(cov_b)
            hit = sum(1 for r in cov_b if b not in r.gold_set)
            cond_p = (hit / float(applied)) if applied > 0 else 0.0
            base_p = (sum(1 for r in all_b if b not in r.gold_set) / float(len(all_b))) if all_b else 0.0
            lift = (cond_p / base_p) if base_p > 0.0 else 0.0
            passed = (
                applied >= config.min_suppress_applied
                and cond_p >= config.min_suppress_prob - 1e-12
                and cond_p >= base_p - 1e-12
            )
            op_stats_list.append(
                OpStats(
                    op="SUPPRESS",
                    from_herb=b,
                    to_herb="",
                    applied_count=applied,
                    hit_count=hit,
                    cond_prob=cond_p,
                    base_rate=base_p,
                    lift=lift,
                    passed=passed,
                    suppress_prob=cond_p,
                    suppress_base_rate=base_p,
                )
            )
        else:  # REPLACE
            b, a = op.from_herb, op.to_herb
            cov_b = [r for r in covered if b in r.d0_top15_set]
            all_b = [r for r in revealed_records if b in r.d0_top15_set]
            sup_applied = len(cov_b)
            sup_hit = sum(1 for r in cov_b if b not in r.gold_set)
            sup_p = (sup_hit / float(sup_applied)) if sup_applied > 0 else 0.0
            sup_base = (sum(1 for r in all_b if b not in r.gold_set) / float(len(all_b))) if all_b else 0.0

            add_pool = cov_b if sup_applied > 0 else covered
            add_hit = sum(1 for r in add_pool if a in r.gold_set)
            add_p = (add_hit / float(len(add_pool))) if add_pool else 0.0
            add_base = sum(1 for r in revealed_records if a in r.gold_set) / float(n_total)
            add_lift = (add_p / add_base) if add_base > 0.0 else 0.0
            joint_hit = sum(1 for r in cov_b if (b not in r.gold_set) and (a in r.gold_set))

            passed = (
                sup_applied >= config.min_replace_applied
                and sup_p >= config.min_suppress_prob - 1e-12
                and sup_p >= sup_base - 1e-12
                and add_p >= config.min_add_prob - 1e-12
                and add_p > add_base + 1e-12
                and add_lift >= config.min_add_lift - 1e-12
            )
            op_stats_list.append(
                OpStats(
                    op="REPLACE",
                    from_herb=b,
                    to_herb=a,
                    applied_count=sup_applied,
                    hit_count=joint_hit,
                    cond_prob=add_p,
                    base_rate=add_base,
                    lift=add_lift,
                    passed=passed,
                    suppress_prob=sup_p,
                    suppress_base_rate=sup_base,
                )
            )

    # Simulate applying ops programmatically to cached d0 on all covered cases
    case_deltas: list[tuple[RevealedDraftRecord, float]] = []
    pos_cnt = 0
    neg_zero_cnt = 0
    for r in covered:
        before = noncore_metrics_at_k(r.d0_top15, r.gold_herbs, core_herbs, k=config.top_k)["f1"]
        edited, _ = apply_ops_programmatically(r.d0_top15, skill.ops, top_k=config.top_k)
        after = noncore_metrics_at_k(edited, r.gold_herbs, core_herbs, k=config.top_k)["f1"]
        delta = float(after - before)
        case_deltas.append((r, delta))
        if delta > 1e-12:
            pos_cnt += 1
        else:
            neg_zero_cnt += 1

    mean_gain = float(sum(d for _, d in case_deltas) / float(support))
    trig_prec = float(pos_cnt / float(support))
    utility = float(support * mean_gain)

    stats = SkillStats(
        support=support,
        trigger_precision=trig_prec,
        positive_gain_count=pos_cnt,
        negative_or_zero_count=neg_zero_cnt,
        op_stats=op_stats_list,
        net_noncore_f1_gain=mean_gain,
        utility_score=utility,
        verified_at_step=step,
    )

    accepted = (
        support >= config.min_support
        and all(os.passed for os in op_stats_list)
        and mean_gain > 1e-12
    )
    return accepted, stats, case_deltas


# ---------------------------------------------------------------------------
# LLM Prompts for DiffSkill (Proposal, Contrastive Refine, LLM Apply)
# ---------------------------------------------------------------------------

_DIFFSKILL_PROPOSE_SYSTEM = (
    "你是中医差分开方技能归纳模块（DiffSkill Proposer）。\n"
    "给定同一位主治医生的一批高残差已揭晓训练病例（每例含病历原文 x、零样本草稿 d0、医生真实处方 y、"
    "漏开药/多开假阳性药及同功效类别候选替换对），请提出 1~3 条结构化差分技能提案（CREATE 新技能或 REFINE 已有技能）。\n"
    "硬性约束：\n"
    "1. trigger.clauses 中的每一条子句都必须严格逐字摘自对应的来源病例原文 x（症状、体征、舌象或脉象短语），"
    "严禁凭空编造原文中不存在的词句，否则提案将被系统直接拒绝；\n"
    "2. 每条 ops 仅允许使用允许的操作类型（ADD / SUPPRESS / REPLACE），药名使用规范纯中药名；\n"
    "3. 严禁假设或虚构未提供的信息，仅从病历与草稿差异中归纳该医生相对教科书先验的稳定偏置。\n"
    "请严格仅输出一个合法的 JSON 对象：\n"
    '{"proposals": [\n'
    '  {"action": "CREATE", "target_skill_id": "", "source_case_id": "对应病例ID",\n'
    '   "trigger": {"logic": "all_of", "clauses": ["原文短语1", "原文短语2"]},\n'
    '   "rationale": {"syndrome": ["证候"], "treatment": ["治法"], "explanation": "简短临床说明"},\n'
    '   "base_formula": ["可选基础方"],\n'
    '   "ops": [{"op": "REPLACE", "from_herb": "B", "to_herb": "A", "reason": "理由"},\n'
    '           {"op": "SUPPRESS", "from_herb": "C", "reason": "理由"},\n'
    '           {"op": "ADD", "to_herb": "D", "reason": "理由"}]}\n'
    "]}"
)

_DIFFSKILL_CONTRASTIVE_REFINE_SYSTEM = (
    "你是中医差分技能对比细化模块（DiffSkill Contrastive Refiner）。\n"
    "现有某条差分技能触发了若干正例（应用该技能提升了非核心处方 F1）和若干反例（应用该技能无增益或降分）。\n"
    "请对比正例与反例的病历原文，提炼更精准的 trigger（逻辑 all_of 或 any_of），使其尽量覆盖正例而排除反例。\n"
    "硬性约束：新 trigger.clauses 中的每一条子句都必须逐字出现在所引用正例的病历原文 x 中！\n"
    "请严格仅输出一个合法的 JSON 对象：\n"
    '{"source_case_id": "正例病例ID", "trigger": {"logic": "all_of", "clauses": ["原文短语1", "原文短语2"]}, "reason": "简短说明"}'
)

_DIFFSKILL_APPLY_SYSTEM = (
    "你是资深中医临床医师。你已有针对当前患者的教科书式零样本初稿处方 d0，同时系统匹配到了该主治医生经过历史病例验证的差分技能（DiffSkill）。\n"
    "请以 d0 为基础，结合当前患者病历具体症状与触发到的差分技能（REPLACE / SUPPRESS / ADD 操作），审慎决定采纳哪些操作并输出最终辨证处方。\n"
    "请严格仅输出一个合法的 JSON 对象，不要输出 Markdown 代码块或任何多余解释：\n"
    '{"syndrome": ["证候1", ...], "treatment": ["治法1", ...], "formula": ["基础方剂1", ...], '
    '"herbs": ["核心君药1", "核心药2", ...], '
    '"applied_ops": [{"skill_id": "DS001", "op": "REPLACE", "from_herb": "B", "to_herb": "A", "adopted": true, "note": "采纳理由"}]}\n'
    "要求：\n"
    "1. herbs 为按临床重要性从高到低排序的完整中药处方列表，输出至少 15 味（建议 15~20 味）纯中药名称，不含剂量；\n"
    "2. 前 5 味是最核心主药，第 6~15 味按佐使排列；\n"
    "3. applied_ops 如实列出实际采纳应用的差分操作。"
)


# ---------------------------------------------------------------------------
# Draft Cache Loader (supports Stage 8 JSONL seamlessly)
# ---------------------------------------------------------------------------


def load_d0_cache_jsonl(path: str | Path) -> dict[str, Prediction]:
    """Load pre-generated zero-shot `d0` drafts from a JSONL file (e.g., Stage 8 output)."""
    out: dict[str, Prediction] = {}
    p = Path(path)
    if not p.exists():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        pred = Prediction.from_dict(json.loads(ln))
        out[pred.case_id] = pred
    return out


# ---------------------------------------------------------------------------
# DiffSkillAgent (BaseAgent / EvolvingAgent)
# ---------------------------------------------------------------------------


class DiffSkillAgent(EvolvingAgent):
    """Online Differential Prescribing Skill Agent with strict grounding & programmatic verification.

    Variants & ablations controlled via clean constructor parameters:
      - `diffskill`              : LLM apply, skills only (`include_prototypes=False`)
      - `diffskill_proto`        : LLM apply, skills + 1..3 prototype `(x, y)` cases (`include_prototypes=True`)
      - `diffskill_add_only`     : `allowed_ops=("ADD",)`
      - `diffskill_no_verify`    : `skip_verification=True` (grounded proposals accepted without verifier)
      - `diffskill_no_trigger`   : `ignore_trigger=True` (active skills apply globally)
      - `diffskill_programmatic` : `apply_mode="programmatic"` (0 secondary LLM calls)
    """

    name = "diffskill"

    def __init__(
        self,
        llm_client,
        *,
        variant_name: str = "diffskill",
        apply_mode: ApplyMode = "llm",
        include_prototypes: bool = False,
        allowed_ops: Sequence[OpType] = ("ADD", "SUPPRESS", "REPLACE"),
        skip_verification: bool = False,
        ignore_trigger: bool = False,
        batch_size: int = 20,
        max_batch_residual_cases: int = 6,
        top_k_skills: int = 8,
        max_library_tokens: int | None = None,
        verifier_config: VerifierConfig | None = None,
        merge_sim_threshold: float = 0.80,
        split_min_pos: int = 2,
        split_min_neg: int = 2,
        split_precision_threshold: float = 0.60,
        max_prototype_chars: int = 260,
        embedder: Embedder | None = None,
        herb_categories: Mapping[str, set[str]] | None = None,
        herb_info_path: str | Path | None = "data/processed/herb_info.json",
        d0_cache: Mapping[str, Prediction] | None = None,
        trigger_matcher: TriggerMatcherFn | None = None,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
    ) -> None:
        if apply_mode not in ("llm", "programmatic"):
            raise ValueError(f"Unsupported apply_mode: {apply_mode!r}; expected 'llm' or 'programmatic'")
        norm_ops = tuple(str(o).strip().upper() for o in allowed_ops)
        if not norm_ops or any(o not in VALID_OPS for o in norm_ops):
            raise ValueError(f"Invalid allowed_ops: {allowed_ops!r}")

        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        self.name = str(variant_name or "diffskill")
        self.apply_mode: ApplyMode = apply_mode
        self.include_prototypes = bool(include_prototypes)
        self.allowed_ops: tuple[str, ...] = norm_ops
        self.skip_verification = bool(skip_verification)
        self.ignore_trigger = bool(ignore_trigger)
        self.batch_size = max(1, int(batch_size))
        self.max_batch_residual_cases = max(1, int(max_batch_residual_cases))
        self.top_k_skills = max(1, int(top_k_skills))
        self.max_library_tokens = int(max_library_tokens) if max_library_tokens is not None else None
        self.verifier_config = verifier_config or VerifierConfig()
        self.merge_sim_threshold = float(merge_sim_threshold)
        self.split_min_pos = max(1, int(split_min_pos))
        self.split_min_neg = max(1, int(split_min_neg))
        self.split_precision_threshold = float(split_precision_threshold)
        self.max_prototype_chars = int(max_prototype_chars)
        self.embedder: Embedder = embedder if embedder is not None else TfidfSVDEmbedder(n_components=64)
        self.trigger_matcher = trigger_matcher

        if herb_categories is not None:
            self.herb_categories: dict[str, set[str]] = {
                self.normalizer.normalize(k): set(v) for k, v in herb_categories.items() if self.normalizer.normalize(k)
            }
        elif herb_info_path is not None:
            self.herb_categories = load_herb_efficacy_categories(herb_info_path, normalizer=self.normalizer)
        else:
            self.herb_categories = {}

        self.d0_cache: dict[str, Prediction] = dict(d0_cache or {})
        self.library = DiffSkillLibrary()
        self.revealed_records: list[RevealedDraftRecord] = []
        self._pending_batch_ids: list[str] = []
        self._d0_runtime_cache: dict[str, Prediction] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Draft d0 Generation / Lookup (Label-Blind)
    # ------------------------------------------------------------------

    def _get_or_generate_d0(self, case_input: CaseInput) -> Prediction:
        cid = case_input.case_id
        with self._lock:
            if cid in self.d0_cache:
                return self.d0_cache[cid]
            if cid in self._d0_runtime_cache:
                return self._d0_runtime_cache[cid]

        user_msg = (
            f"患者病历：\n{case_input.text}\n\n"
            "请给出中医证候、治法、基础方剂及按重要性排序的完整中药处方（至少15味）JSON。"
        )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": UNIFIED_PRESCRIBE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_d0",
            sample_id=f"diffskill_d0:{cid}",
            temperature=self.temperature,
        )
        d0 = parse_prescription_response(
            res,
            cid,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=f"{self.name}_d0",
        )
        with self._lock:
            self._d0_runtime_cache[cid] = d0
        return d0

    # ------------------------------------------------------------------
    # Skill Matching & Prediction (Dual Apply Modes)
    # ------------------------------------------------------------------

    def _select_triggered_skills(self, case_input: CaseInput) -> list[DiffSkill]:
        if self.max_library_tokens is not None:
            pool = self.library.slice_by_token_budget(self.max_library_tokens)
        else:
            pool = self.library.active_skills()
        if not pool:
            return []
        if self.ignore_trigger:
            return pool[: self.top_k_skills]
        matched = [
            sk for sk in pool if match_trigger(sk.trigger, case_input.text, custom_matcher=self.trigger_matcher)
        ]
        return matched[: self.top_k_skills]

    def _collect_prototype_blocks(
        self,
        triggered_skills: Sequence[DiffSkill],
        case_input: CaseInput,
        memory: MemoryState,
    ) -> tuple[str, list[str]]:
        if not self.include_prototypes:
            return "", []
        seen_ids: set[str] = set()
        blocks: list[str] = []
        used_ids: list[str] = []
        for sk in triggered_skills:
            for pid in sk.prototypes[:3]:
                if pid in seen_ids:
                    continue
                rec = memory.get(pid) if hasattr(memory, "get") else None
                if rec is None:
                    continue
                if rec.case_id == case_input.case_id or rec.text_key == case_input.text_key:
                    continue
                seen_ids.add(pid)
                used_ids.append(pid)
                # STRICT ZERO-LEAKAGE: ONLY expose symptom text + expert herbs (NEVER hidden rationale!)
                blocks.append(
                    f"[原型病例 {pid} | 关联技能 {sk.skill_id}]\n"
                    f"病历：{clip_text(rec.text, self.max_prototype_chars)}\n"
                    f"专家处方：{format_herb_list(rec.herbs)}"
                )
        return "\n\n".join(blocks), used_ids

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        d0 = self._get_or_generate_d0(case_input)
        d0_herbs = list(d0.herbs) if d0.ok else []
        triggered = self._select_triggered_skills(case_input)
        triggered_ids = [s.skill_id for s in triggered]

        if self.apply_mode == "programmatic":
            edited_herbs, applied_ops = apply_ops_programmatically(
                d0_herbs,
                triggered,
                top_k=self.verifier_config.top_k,
                max_herbs=self.max_herbs,
            )
            return Prediction(
                case_id=case_input.case_id,
                herbs=edited_herbs,
                syndrome=list(d0.syndrome),
                treatment=list(d0.treatment),
                formula=list(d0.formula),
                reasoning=d0.reasoning,
                ok=bool(edited_herbs),
                error="" if edited_herbs else (d0.error or "empty_prescription"),
                raw_response=d0.raw_response,
                meta={
                    "method": self.name,
                    "apply_mode": "programmatic",
                    "d0_herbs": d0_herbs,
                    "triggered_skill_ids": triggered_ids,
                    "applied_ops": applied_ops,
                    "prototype_case_ids": [],
                    "active_skill_count": len(self.library.active_skills()),
                    "secondary_llm_called": False,
                },
            )

        # apply_mode == "llm"
        if not triggered:
            return Prediction(
                case_id=case_input.case_id,
                herbs=d0_herbs,
                syndrome=list(d0.syndrome),
                treatment=list(d0.treatment),
                formula=list(d0.formula),
                reasoning=d0.reasoning,
                ok=d0.ok,
                error=d0.error,
                raw_response=d0.raw_response,
                meta={
                    "method": self.name,
                    "apply_mode": "llm",
                    "d0_herbs": d0_herbs,
                    "triggered_skill_ids": [],
                    "applied_ops": [],
                    "prototype_case_ids": [],
                    "active_skill_count": len(self.library.active_skills()),
                    "secondary_llm_called": False,
                },
            )

        skills_block = "\n\n".join(sk.render_text(include_stats=True) for sk in triggered)
        proto_text, proto_ids = self._collect_prototype_blocks(triggered, case_input, memory)
        proto_section = f"\n\n【相关已验证技能挂接的原型病例（仅症状与医生处方）】\n{proto_text}" if proto_text else ""

        user_msg = (
            f"【当前患者病历】\n{case_input.text}\n\n"
            f"【教科书零样本初稿 d0】\n"
            f"证候：{d0.syndrome} | 治法：{d0.treatment} | 基础方：{d0.formula}\n"
            f"初稿处方：{format_herb_list(d0_herbs)}\n\n"
            f"【匹配触发的医生差分技能（Top-{len(triggered)}）】\n{skills_block}"
            f"{proto_section}\n\n"
            "请结合当前患者病历与上述差分技能，输出修正后的四字段处方 JSON 及 `applied_ops` 列表。"
        )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": _DIFFSKILL_APPLY_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_apply",
            sample_id=f"{self.name}:apply:{case_input.case_id}:s{self.steps_seen}",
            temperature=self.temperature,
        )
        raw_applied = res.data.get("applied_ops") if (res.ok and isinstance(res.data, dict)) else []
        applied_ops = raw_applied if isinstance(raw_applied, list) else []

        return parse_prescription_response(
            res,
            case_input.case_id,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=self.name,
            extra_meta={
                "apply_mode": "llm",
                "d0_herbs": d0_herbs,
                "triggered_skill_ids": triggered_ids,
                "applied_ops": applied_ops,
                "prototype_case_ids": proto_ids,
                "active_skill_count": len(self.library.active_skills()),
                "secondary_llm_called": True,
            },
        )

    # ------------------------------------------------------------------
    # Online Learning Loop (Batch Evolution every `batch_size` cases)
    # ------------------------------------------------------------------

    def _parse_ops_from_raw(self, raw_ops: Any) -> list[SkillOp]:
        if not isinstance(raw_ops, list):
            return []
        parsed: list[SkillOp] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for ro in raw_ops:
            if not isinstance(ro, Mapping):
                continue
            op_name = str(ro.get("op", "")).strip().upper()
            if op_name not in self.allowed_ops:
                continue
            try:
                cand = SkillOp.from_dict(ro).normalize(self.normalizer)
            except ValueError:
                continue
            if cand is None:
                continue
            ck = cand.canonical_key()
            if ck not in seen_keys:
                seen_keys.add(ck)
                parsed.append(cand)
        return parsed

    def _check_proposal_grounding(
        self,
        trigger: SkillTrigger,
        source_case_id: str,
        batch_by_id: Mapping[str, RevealedDraftRecord],
        batch_records: Sequence[RevealedDraftRecord],
    ) -> tuple[bool, str]:
        """Verify trigger clauses verbatim against the cited source case `x` (or any single batch case)."""
        if not trigger.clauses:
            return False, ""
        if source_case_id and source_case_id in batch_by_id:
            if verify_trigger_grounding(trigger, batch_by_id[source_case_id].text):
                return True, source_case_id
            return False, source_case_id
        # Fallback if LLM omitted or misformatted source_case_id: require all clauses grounded in one batch case
        for r in batch_records:
            if verify_trigger_grounding(trigger, r.text):
                return True, r.case_id
        return False, source_case_id

    def _propose_from_batch(self, batch_records: Sequence[RevealedDraftRecord]) -> None:
        if not batch_records:
            return
        core_herbs, _ = compute_core_herbs(
            [r.gold_herbs for r in self.revealed_records],
            threshold=self.verifier_config.core_threshold,
        )

        # Rank batch cases by highest non-core residual error
        scored_batch: list[tuple[int, float, RevealedDraftRecord, dict[str, Any]]] = []
        for r in batch_records:
            diff = compute_residual_diff(
                r.d0_top15,
                r.gold_herbs,
                herb_categories=self.herb_categories,
                core_herbs=core_herbs,
                top_k=self.verifier_config.top_k,
            )
            scored_batch.append((int(diff["residual_size"]), -float(diff["d0_noncore_f1"]), r, diff))
        scored_batch.sort(key=lambda t: (-t[0], -t[1], t[2].case_id))
        selected = scored_batch[: self.max_batch_residual_cases]

        case_blocks: list[str] = []
        for _, _, r, diff in selected:
            matched_ids = [
                s.skill_id
                for s in self.library.active_skills()
                if match_trigger(s.trigger, r.text, custom_matcher=self.trigger_matcher)
            ]
            rep_s = "、".join(
                f"{c['from_herb']}->{c['to_herb']}({'/'.join(c['shared_categories'])})"
                for c in diff["same_category_replace_candidates"][:6]
            ) or "无"
            case_blocks.append(
                f"[病例 {r.case_id}]\n"
                f"病历原文 x：{r.text}\n"
                f"草稿 d0(Top15)：{format_herb_list(r.d0_top15)}\n"
                f"医生真实处方 y：{format_herb_list(r.gold_herbs)}\n"
                f"漏开非核心药：{format_herb_list(diff['noncore_missed_herbs']) or '无'}\n"
                f"多开假阳性非核心药：{format_herb_list(diff['noncore_fp_herbs']) or '无'}\n"
                f"同功效类别候选替换对(B->A)：{rep_s}\n"
                f"当前已触发技能：{matched_ids or '无'}"
            )

        existing_summary = "\n".join(
            f"- {s.skill_id}: trigger={s.trigger.to_dict()} | ops={[o.format_short() for o in s.ops]}"
            for s in self.library.active_skills()[:15]
        ) or "（暂无已有技能）"

        user_msg = (
            f"允许的操作类型：{list(self.allowed_ops)}\n"
            f"【当前已有活跃技能摘要】\n{existing_summary}\n\n"
            f"【本批高残差已揭晓病例（共 {len(selected)} 例）】\n"
            + "\n\n".join(case_blocks)
            + "\n\n请基于上述残差提出 1~3 条结构化差分技能提案 JSON（trigger.clauses 必须逐字摘自来源病例原文 x）。"
        )

        res = self.llm.chat_json(
            [
                {"role": "system", "content": _DIFFSKILL_PROPOSE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_propose",
            sample_id=f"{self.name}:prop:s{self.steps_seen}",
            temperature=0.0,
            max_tokens=1024,
        )
        if not res.ok or not isinstance(res.data, dict):
            return
        raw_proposals = res.data.get("proposals")
        if not isinstance(raw_proposals, list):
            return

        batch_by_id = {r.case_id: r for r in batch_records}
        for prop in raw_proposals[:4]:
            if not isinstance(prop, Mapping):
                continue
            self.library.audit_counters["proposed"] += 1
            action = str(prop.get("action", "CREATE")).strip().upper()
            target_id = str(prop.get("target_skill_id", "") or "").strip()
            src_cid = str(prop.get("source_case_id", "") or "").strip()

            try:
                trigger = SkillTrigger.from_dict(prop.get("trigger") or {})
            except ValueError:
                self.library.audit_counters["rejected_malformed"] += 1
                continue

            ops = self._parse_ops_from_raw(prop.get("ops"))
            if not ops:
                self.library.audit_counters["rejected_malformed"] += 1
                continue

            # Hard verbatim source-text grounding gate
            grounded, resolved_cid = self._check_proposal_grounding(trigger, src_cid, batch_by_id, batch_records)
            if not grounded:
                self.library.audit_counters["rejected_ungrounded"] += 1
                continue

            rationale = SkillRationale.from_dict(prop.get("rationale") or {})
            base_formula = _extract_list(prop.get("base_formula"))

            existing_skill = self.library.get(target_id) if (action == "REFINE" and target_id) else None
            cand_id = existing_skill.skill_id if existing_skill is not None else self.library.allocate_id()

            # Build prototype case list (1..3 revealed train case_ids matching trigger)
            protos: list[str] = []
            if resolved_cid:
                protos.append(resolved_cid)
            if existing_skill is not None:
                for pid in existing_skill.prototypes:
                    if pid not in protos:
                        protos.append(pid)

            cand = DiffSkill(
                skill_id=cand_id,
                trigger=trigger,
                rationale=rationale,
                base_formula=base_formula,
                ops=ops,
                prototypes=protos[:3],
                created_step=existing_skill.created_step if existing_skill is not None else self.steps_seen,
                updated_step=self.steps_seen,
                active=True,
            )

            accepted, stats, case_deltas = verify_skill_candidate(
                cand,
                self.revealed_records,
                config=self.verifier_config,
                ignore_trigger=self.ignore_trigger,
                trigger_matcher=self.trigger_matcher,
                step=self.steps_seen,
            )
            cand.stats = stats

            # Enrich prototypes up to 3 using highest-gain covered revealed cases
            if len(cand.prototypes) < 3 and case_deltas:
                for rec, _ in sorted(case_deltas, key=lambda x: (-x[1], x[0].case_id)):
                    if rec.case_id not in cand.prototypes:
                        cand.prototypes.append(rec.case_id)
                    if len(cand.prototypes) >= 3:
                        break

            if self.skip_verification:
                accepted = True
            elif not accepted:
                self.library.audit_counters["rejected_verifier"] += 1
                continue

            if existing_skill is not None:
                # Only replace existing skill on REFINE if strictly better utility (or skip_verification)
                if self.skip_verification or cand.stats.utility_score > existing_skill.stats.utility_score + 1e-12:
                    idx = next(i for i, s in enumerate(self.library.skills) if s.skill_id == existing_skill.skill_id)
                    self.library.skills[idx] = cand
                    self.library.audit_counters["accepted"] += 1
                else:
                    self.library.audit_counters["rejected_verifier"] += 1
            else:
                self.library.add(cand)
                self.library.audit_counters["accepted"] += 1

    # ------------------------------------------------------------------
    # Library Maintenance: Re-verify, Merge, Contrastive Split/Refine, Prune
    # ------------------------------------------------------------------

    def _reverify_all(self) -> dict[str, list[tuple[RevealedDraftRecord, float]]]:
        deltas_by_id: dict[str, list[tuple[RevealedDraftRecord, float]]] = {}
        for sk in self.library.skills:
            _, stats, cdeltas = verify_skill_candidate(
                sk,
                self.revealed_records,
                config=self.verifier_config,
                ignore_trigger=self.ignore_trigger,
                trigger_matcher=self.trigger_matcher,
                step=self.steps_seen,
            )
            sk.stats = stats
            deltas_by_id[sk.skill_id] = cdeltas
        return deltas_by_id

    def _maintain_merge(self) -> int:
        """Merge active skills with identical canonical `ops` and embedding cosine >= threshold."""
        active = self.library.active_skills()
        if len(active) < 2:
            return 0
        texts = [s.embedding_text() for s in active]
        if isinstance(self.embedder, TfidfSVDEmbedder):
            self.embedder.fit_corpus(texts)
        embs = self.embedder.embed(texts)

        merged_ids: set[str] = set()
        n_merged = 0
        for i in range(len(active)):
            s1 = active[i]
            if s1.skill_id in merged_ids:
                continue
            sig1 = s1.ops_signature()
            for j in range(i + 1, len(active)):
                s2 = active[j]
                if s2.skill_id in merged_ids:
                    continue
                if s2.ops_signature() != sig1:
                    continue
                sim = float(np.dot(embs[i], embs[j]))
                if sim < self.merge_sim_threshold - 1e-12:
                    continue
                # Merge s2 into s1: combine prototypes (<=3), keep better-performing trigger, recompute stats
                combined_protos = list(dict.fromkeys(s1.prototypes + s2.prototypes))[:3]
                s1.prototypes = combined_protos
                if s1.trigger.clauses != s2.trigger.clauses:
                    # Try union under any_of when both are single-clause or any_of; keep whichever has higher utility
                    cand_clauses = list(dict.fromkeys(s1.trigger.clauses + s2.trigger.clauses))
                    if s1.trigger.logic == "any_of" and s2.trigger.logic == "any_of":
                        merged_trig = SkillTrigger(logic="any_of", clauses=cand_clauses)
                    elif len(s1.trigger.clauses) == 1 and len(s2.trigger.clauses) == 1:
                        merged_trig = SkillTrigger(logic="any_of", clauses=cand_clauses)
                    else:
                        merged_trig = s1.trigger
                    probe = copy.deepcopy(s1)
                    probe.trigger = merged_trig
                    _, m_stats, _ = verify_skill_candidate(
                        probe,
                        self.revealed_records,
                        config=self.verifier_config,
                        ignore_trigger=self.ignore_trigger,
                        trigger_matcher=self.trigger_matcher,
                        step=self.steps_seen,
                    )
                    if m_stats.utility_score >= s1.stats.utility_score - 1e-12:
                        s1.trigger = merged_trig
                        s1.stats = m_stats
                s1.updated_step = self.steps_seen
                merged_ids.add(s2.skill_id)
                n_merged += 1

        if merged_ids:
            self.library.skills = [s for s in self.library.skills if s.skill_id not in merged_ids]
            self.library.audit_counters["merged"] += n_merged
            self._reverify_all()
        return n_merged

    def _maintain_split_refine(self, deltas_by_id: Mapping[str, list[tuple[RevealedDraftRecord, float]]]) -> int:
        """Contrastive trigger refinement when a skill splits into >=2 positive and >=2 negative/zero cases."""
        if self.ignore_trigger:
            return 0
        refined_count = 0
        for sk in list(self.library.active_skills()):
            cdeltas = deltas_by_id.get(sk.skill_id) or []
            pos_cases = [r for r, d in cdeltas if d > 1e-12]
            neg_cases = [r for r, d in cdeltas if d <= 1e-12]
            if (
                len(pos_cases) < self.split_min_pos
                or len(neg_cases) < self.split_min_neg
                or sk.stats.trigger_precision >= self.split_precision_threshold - 1e-12
            ):
                continue

            pos_blocks = "\n".join(
                f"- 正例 {r.case_id}：病历={clip_text(r.text, 220)} | 真处方={format_herb_list(r.gold_herbs)}"
                for r in pos_cases[:4]
            )
            neg_blocks = "\n".join(
                f"- 反例 {r.case_id}：病历={clip_text(r.text, 220)} | 真处方={format_herb_list(r.gold_herbs)}"
                for r in neg_cases[:4]
            )
            user_msg = (
                f"当前技能 {sk.skill_id}：trigger={sk.trigger.to_dict()} | "
                f"ops={[o.format_short() for o in sk.ops]}\n"
                f"当前统计：support={sk.stats.support}, precision={sk.stats.trigger_precision:.2f}, "
                f"net_noncore_f1_gain={sk.stats.net_noncore_f1_gain:+.4f}\n\n"
                f"【正例（应用技能后非核心 F1 提升）】\n{pos_blocks}\n\n"
                f"【反例（应用技能后无提升或下降）】\n{neg_blocks}\n\n"
                "请对比正反例原文，提出细化后的新 trigger JSON（每条 clause 必须逐字来自正例病历原文）。"
            )
            res = self.llm.chat_json(
                [
                    {"role": "system", "content": _DIFFSKILL_CONTRASTIVE_REFINE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                task=f"{self.name}_contrastive_refine",
                sample_id=f"{self.name}:refine:{sk.skill_id}:s{self.steps_seen}",
                temperature=0.0,
                max_tokens=512,
            )
            if not res.ok or not isinstance(res.data, dict):
                continue
            try:
                new_trig = SkillTrigger.from_dict(res.data.get("trigger") or {})
            except ValueError:
                continue
            src_cid = str(res.data.get("source_case_id", "") or "").strip()
            pos_by_id = {r.case_id: r for r in pos_cases}
            grounded, _ = self._check_proposal_grounding(new_trig, src_cid, pos_by_id, pos_cases)
            if not grounded:
                self.library.audit_counters["rejected_ungrounded"] += 1
                continue

            probe = copy.deepcopy(sk)
            probe.trigger = new_trig
            ok, new_stats, new_deltas = verify_skill_candidate(
                probe,
                self.revealed_records,
                config=self.verifier_config,
                ignore_trigger=False,
                trigger_matcher=self.trigger_matcher,
                step=self.steps_seen,
            )
            if (self.skip_verification or ok) and (
                new_stats.net_noncore_f1_gain > sk.stats.net_noncore_f1_gain + 1e-12
            ):
                sk.trigger = new_trig
                sk.stats = new_stats
                sk.updated_step = self.steps_seen
                sk.prototypes = [r.case_id for r, _ in sorted(new_deltas, key=lambda x: (-x[1], x[0].case_id))][:3]
                self.library.audit_counters["split_refined"] += 1
                refined_count += 1
        return refined_count

    def _maintain_prune(self) -> int:
        """Retire active skills whose recomputed `net_noncore_f1_gain <= 0` on revealed cases."""
        if self.skip_verification:
            return 0
        retired_n = 0
        for sk in list(self.library.skills):
            if sk.stats.net_noncore_f1_gain <= 1e-12:
                self.library.retire(
                    sk,
                    reason=f"non_positive_gain({sk.stats.net_noncore_f1_gain:+.4f})_at_step_{self.steps_seen}",
                )
                retired_n += 1
        return retired_n

    def run_maintenance(self) -> dict[str, int]:
        """Run full library maintenance: re-verify -> merge -> contrastive split/refine -> prune."""
        deltas_by_id = self._reverify_all()
        n_merged = self._maintain_merge()
        if n_merged > 0:
            deltas_by_id = self._reverify_all()
        n_refined = self._maintain_split_refine(deltas_by_id)
        if n_refined > 0:
            self._reverify_all()
        n_retired = self._maintain_prune()
        return {"merged": n_merged, "split_refined": n_refined, "retired": n_retired}

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        # Strict anti-leakage: store ONLY (x, y) in memory, NEVER hidden rationale!
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)

        d0_herbs = pred.meta.get("d0_herbs")
        if not isinstance(d0_herbs, list):
            d0 = self._get_or_generate_d0(case_input)
            d0_herbs = list(d0.herbs) if d0.ok else []

        rec = RevealedDraftRecord(
            case_id=case_input.case_id,
            text=case_input.text,
            text_key=case_input.text_key,
            d0_herbs=tuple(self.normalizer.normalize_list(d0_herbs)),
            gold_herbs=tuple(gold_herbs),
        )
        self.revealed_records.append(rec)
        self._pending_batch_ids.append(case_input.case_id)

        if len(self._pending_batch_ids) >= self.batch_size:
            by_id = {r.case_id: r for r in self.revealed_records}
            batch_recs = [by_id[cid] for cid in self._pending_batch_ids if cid in by_id]
            self._pending_batch_ids.clear()
            self._propose_from_batch(batch_recs)
            self.run_maintenance()

    # ------------------------------------------------------------------
    # EvolvingAgent Snapshot / Serialization Interface
    # ------------------------------------------------------------------

    def memory_entry_count(self) -> int:
        return len(self.library.active_skills())

    def render_memory_text(self) -> str:
        return self.library.render_text()

    def export_state(self) -> dict[str, Any]:
        return {
            "variant_name": self.name,
            "apply_mode": self.apply_mode,
            "include_prototypes": self.include_prototypes,
            "allowed_ops": list(self.allowed_ops),
            "skip_verification": self.skip_verification,
            "ignore_trigger": self.ignore_trigger,
            "batch_size": self.batch_size,
            "library": self.library.to_dict(),
            "revealed_records": [r.to_dict() for r in self.revealed_records],
            "pending_batch_ids": list(self._pending_batch_ids),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self.library = DiffSkillLibrary.from_dict(state.get("library") or {})
            self.revealed_records = [RevealedDraftRecord.from_dict(x) for x in (state.get("revealed_records") or [])]
            self._pending_batch_ids = [str(x) for x in (state.get("pending_batch_ids") or [])]


# ---------------------------------------------------------------------------
# Variant & Ablation Registry / Factory (2 Main Variants + 5 Ablations)
# ---------------------------------------------------------------------------

DIFFSKILL_VARIANT_CONFIGS: dict[str, dict[str, Any]] = {
    # Main Variant 1: Skills only + LLM apply
    "diffskill": {
        "apply_mode": "llm",
        "include_prototypes": False,
        "allowed_ops": ("ADD", "SUPPRESS", "REPLACE"),
        "skip_verification": False,
        "ignore_trigger": False,
        "description": "DiffSkill 主方法（三元差分技能 ADD/SUPPRESS/REPLACE + 原文溯源 + 程序化验证 + LLM 应用，不挂原型病例）",
    },
    # Main Variant 2: Skills + Prototypes (1-3 revealed (x, y) cases) + LLM apply
    "diffskill_proto": {
        "apply_mode": "llm",
        "include_prototypes": True,
        "allowed_ops": ("ADD", "SUPPRESS", "REPLACE"),
        "skip_verification": False,
        "ignore_trigger": False,
        "description": "DiffSkill+Proto（在 DiffSkill 基础上挂接 1–3 例原型病例 (x, y)，严格隐藏理法，与 diffskill 构成原型消融）",
    },
    # Ablation 1: ADD-only (removes SUPPRESS and REPLACE)
    "diffskill_add_only": {
        "apply_mode": "llm",
        "include_prototypes": False,
        "allowed_ops": ("ADD",),
        "skip_verification": False,
        "ignore_trigger": False,
        "description": "消融 A1（仅允许 ADD 操作，移除 SUPPRESS 与 REPLACE）",
    },
    # Ablation 2: No programmatic verification (approximates ExpeL-style unverified induction)
    "diffskill_no_verify": {
        "apply_mode": "llm",
        "include_prototypes": False,
        "allowed_ops": ("ADD", "SUPPRESS", "REPLACE"),
        "skip_verification": True,
        "ignore_trigger": False,
        "description": "消融 A2（关闭程序化验证器，所有原文溯源通过的提案直接入库且不淘汰，近似 ExpeL）",
    },
    # Ablation 3: No trigger gating (global active skills)
    "diffskill_no_trigger": {
        "apply_mode": "llm",
        "include_prototypes": False,
        "allowed_ops": ("ADD", "SUPPRESS", "REPLACE"),
        "skip_verification": False,
        "ignore_trigger": True,
        "description": "消融 A3（关闭 trigger 匹配，所有活跃技能全局生效）",
    },
    # Ablation 4: Programmatic apply (0 secondary LLM calls; tests whether LLM prior pulls edits back)
    "diffskill_programmatic": {
        "apply_mode": "programmatic",
        "include_prototypes": False,
        "allowed_ops": ("ADD", "SUPPRESS", "REPLACE"),
        "skip_verification": False,
        "ignore_trigger": False,
        "description": "消融 A4（程序化直接改写草稿 d0，0 次二次 LLM 调用，检验 LLM 应用是否被自身先验拉回）",
    },
}

DIFFSKILL_METHODS: tuple[str, ...] = tuple(DIFFSKILL_VARIANT_CONFIGS.keys())


def build_diffskill_agent(
    variant_name: str,
    llm_client,
    *,
    normalizer: HerbNormalizer | None = None,
    embedder: Embedder | None = None,
    **overrides: Any,
) -> DiffSkillAgent:
    """Instantiate a registered DiffSkill variant or ablation with optional parameter overrides."""
    if variant_name not in DIFFSKILL_VARIANT_CONFIGS:
        raise KeyError(f"Unknown DiffSkill variant: {variant_name!r}. Valid: {list(DIFFSKILL_VARIANT_CONFIGS)}")
    cfg = {k: v for k, v in DIFFSKILL_VARIANT_CONFIGS[variant_name].items() if k != "description"}
    cfg.update(overrides)
    return DiffSkillAgent(
        llm_client,
        variant_name=variant_name,
        normalizer=normalizer,
        embedder=embedder,
        **cfg,
    )
