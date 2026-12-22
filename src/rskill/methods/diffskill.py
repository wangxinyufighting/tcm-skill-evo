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
import math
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
# Wilson Score Lower Bound (Pure Math) & Atomic Trigger Synonym Table
# ---------------------------------------------------------------------------

WILSON_Z_95: float = 1.959963984540054


def wilson_lower_bound(k: int, n: int, z: float = WILSON_Z_95) -> float:
    """Compute the exact Wilson score confidence interval lower bound for `k` hits in `n` trials.

    Returns 0.0 when `n <= 0`. Result is strictly clamped to `[0.0, 1.0]`.
    """
    if n <= 0:
        return 0.0
    k_clamped = max(0, min(int(k), int(n)))
    nf = float(n)
    p = float(k_clamped) / nf
    zf = float(z)
    z2 = zf * zf
    denom = 1.0 + z2 / nf
    center = p + z2 / (2.0 * nf)
    radicand = max(0.0, (p * (1.0 - p)) / nf + z2 / (4.0 * nf * nf))
    margin = zf * math.sqrt(radicand)
    lb = (center - margin) / denom
    return max(0.0, min(1.0, lb))


DEFAULT_SYNONYM_TABLE_PATH: Path = Path("kb/tcm_trigger_synonyms.json")

_BUILTIN_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("苔黄腻", "黄腻苔", "舌苔黄腻"),
    ("苔薄白", "薄白苔", "舌苔薄白"),
    ("苔白腻", "白腻苔", "舌苔白腻"),
    ("苔薄黄", "薄黄苔", "舌苔薄黄"),
    ("苔黄厚", "黄厚苔", "苔厚黄"),
    ("苔白厚", "白厚苔", "苔厚白"),
    ("苔黄厚腻", "黄厚腻苔", "苔厚腻黄"),
    ("苔白厚腻", "白厚腻苔", "苔厚腻白"),
    ("苔少", "少苔", "舌苔少"),
    ("苔剥", "剥苔", "花剥苔", "地图舌"),
    ("舌淡红", "淡红舌", "舌质淡红"),
    ("舌红", "舌质红", "红舌"),
    ("舌淡", "舌质淡", "淡舌"),
    ("舌淡胖", "淡胖舌", "舌胖大"),
    ("舌尖红", "舌边尖红"),
    ("舌暗红", "暗红舌", "舌质暗红"),
    ("舌紫暗", "紫暗舌", "舌质紫暗"),
    ("齿痕舌", "舌有齿痕", "舌边齿痕"),
    ("脉弦滑", "弦滑脉"),
    ("脉浮紧", "浮紧脉"),
    ("脉细弱", "细弱脉"),
    ("脉沉细", "沉细脉"),
    ("脉滑数", "滑数脉"),
    ("脉弦细", "弦细脉"),
    ("脉浮数", "浮数脉"),
    ("脉浮缓", "浮缓脉"),
    ("脉细数", "细数脉"),
    ("脉沉缓", "沉缓脉"),
    ("脉弦数", "弦数脉"),
    ("脉濡滑", "濡滑脉"),
    ("脉沉弱", "沉弱脉"),
    ("脉滑", "滑脉"),
    ("脉弦", "弦脉"),
    ("脉数", "数脉"),
    ("脉细", "细脉"),
    ("咳", "咳嗽"),
    ("痰黄", "黄痰", "咳黄痰", "咯黄痰"),
    ("痰白", "白痰", "咳白痰", "咯白痰"),
    ("痰黏", "痰粘", "痰黏稠", "痰粘稠"),
    ("喘", "喘息", "气喘", "喘促"),
    ("清涕", "流清涕", "鼻流清涕", "清水样涕"),
    ("黄涕", "流黄涕", "黄脓涕", "流黄脓涕", "浊涕", "流浊涕"),
    ("鼻塞", "鼻塞不通", "鼻窍不通"),
    ("喷嚏", "打喷嚏", "阵嚏", "阵发性喷嚏"),
    ("鼻痒", "鼻腔瘙痒", "鼻窍痒"),
    ("咽痛", "咽喉肿痛", "咽干痛", "咽喉疼痛"),
    ("咽痒", "咽喉痒", "咽喉作痒"),
    ("咽红", "咽部充血", "咽部红肿"),
    ("扁桃体肿大", "扁桃体肥大", "乳蛾肿大"),
    ("打鼾", "睡眠打鼾", "鼾声"),
    ("眠差", "失眠", "夜寐不安", "入睡困难", "睡眠欠佳", "寐差", "夜眠不安"),
    ("纳差", "纳呆", "食欲不振", "食少", "胃纳欠佳", "不思饮食"),
    ("便溏", "大便溏薄", "溏便", "大便不成形"),
    ("便秘", "大便干结", "大便秘结", "排便困难", "大便干燥"),
    ("汗多", "多汗", "汗出较多", "易汗", "自汗"),
    ("盗汗", "睡时汗出", "夜间汗出"),
    ("乏力", "疲乏", "神疲乏力", "倦怠乏力", "神疲倦怠"),
    ("头晕", "眩晕", "头昏"),
    ("腹胀", "脘腹胀满", "胃脘胀满", "腹部胀满"),
    ("腹痛", "腹部疼痛", "肚子痛"),
    ("胃痛", "胃脘痛", "胃脘疼痛"),
    ("口干", "口渴", "口干欲饮"),
    ("口苦", "口中发苦"),
    ("发热", "发烧", "身热"),
    ("恶寒", "怕冷", "畏寒"),
    ("恶风", "怕风"),
    ("心悸", "心慌", "心动悸"),
    ("胸闷", "胸脘痞闷", "胸部憋闷"),
    ("烦躁", "心烦", "心烦易怒", "急躁易怒"),
    ("腰酸", "腰痛", "腰膝酸软", "腰背酸痛"),
    ("小便黄", "尿黄", "溲黄", "小便短赤"),
    ("皮肤瘙痒", "皮痒", "身痒"),
    ("眼痒", "目痒", "揉眼"),
)


def _generate_word_order_variants(
    norm_clause: str,
    prefixes: tuple[str, ...] = ("苔", "舌", "脉"),
) -> set[str]:
    """Deterministically generate TCM tongue/coating/pulse word-order equivalents.

    Examples:
      `苔黄腻` <-> `黄腻苔` <-> `舌苔黄腻`
      `舌淡红` <-> `淡红舌` <-> `舌质淡红`
      `脉弦滑` <-> `弦滑脉`
    """
    out: set[str] = {norm_clause} if norm_clause else set()
    if len(norm_clause) < 2:
        return out

    # Handle explicit two-char prefixes 舌苔XY and 舌质XY
    if norm_clause.startswith("舌苔") and len(norm_clause) >= 3:
        body = norm_clause[2:]
        out.add("苔" + body)
        out.add(body + "苔")
    if norm_clause.startswith("舌质") and len(norm_clause) >= 3:
        body = norm_clause[2:]
        out.add("舌" + body)
        out.add(body + "舌")

    for p in prefixes:
        if norm_clause.startswith(p) and len(norm_clause) >= 2:
            body = norm_clause[len(p) :]
            if body and not body.startswith(p):
                out.add(body + p)
                if p == "苔":
                    out.add("舌苔" + body)
                elif p == "舌" and not body.startswith(("苔", "质")):
                    out.add("舌质" + body)
        if norm_clause.endswith(p) and len(norm_clause) >= 2:
            body = norm_clause[: -len(p)]
            if body and not body.endswith(p):
                out.add(p + body)
                if p == "苔":
                    out.add("舌苔" + body)
                elif p == "舌" and not body.endswith(("苔", "质")):
                    out.add("舌质" + body)
    return {v for v in out if v}


class TriggerSynonymTable:
    """Cacheable TCM four-diagnosis synonym & word-order equivalence table.

    STRICT INVARIANT: Used ONLY for cross-case matching (`match_trigger`).
    NEVER used inside `verify_trigger_grounding` (source-case grounding stays 100% verbatim).
    """

    def __init__(
        self,
        groups: Sequence[Sequence[str]] | None = None,
        *,
        llm_expansions: Mapping[str, Sequence[str]] | None = None,
        auto_word_order_prefixes: Sequence[str] = ("苔", "舌", "脉"),
    ) -> None:
        self.auto_word_order_prefixes: tuple[str, ...] = tuple(str(p) for p in auto_word_order_prefixes if str(p))
        raw_groups = _BUILTIN_SYNONYM_GROUPS if groups is None else groups
        self.groups: list[list[str]] = []
        for grp in raw_groups:
            cleaned = list(dict.fromkeys(_normalize_clause(x) for x in grp if _normalize_clause(x)))
            if cleaned:
                self.groups.append(cleaned)
        self.llm_expansions: dict[str, list[str]] = {}
        if llm_expansions:
            for k, vals in llm_expansions.items():
                nk = _normalize_clause(k)
                if not nk:
                    continue
                self.llm_expansions[nk] = list(
                    dict.fromkeys(_normalize_clause(v) for v in vals if _normalize_clause(v))
                )
        self._index: dict[str, set[str]] = {}
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        adj: dict[str, set[str]] = collections.defaultdict(set)
        for grp in self.groups:
            expanded: set[str] = set()
            for item in grp:
                expanded.update(_generate_word_order_variants(item, self.auto_word_order_prefixes))
            for a in expanded:
                adj[a].update(expanded)
        for k, vals in self.llm_expansions.items():
            expanded = set(_generate_word_order_variants(k, self.auto_word_order_prefixes))
            for v in vals:
                expanded.update(_generate_word_order_variants(v, self.auto_word_order_prefixes))
            for a in expanded:
                adj[a].update(expanded)
        self._index = dict(adj)

    def variants(self, clause: str) -> set[str]:
        """Return all normalized cross-case matching variants for `clause`."""
        nc = _normalize_clause(clause)
        if not nc:
            return set()
        seeds = _generate_word_order_variants(nc, self.auto_word_order_prefixes)
        out: set[str] = set(seeds)
        for s in seeds:
            if s in self._index:
                out.update(self._index[s])
        return out

    def match_clause(self, clause: str, norm_text: str) -> bool:
        """Check whether `clause` or any of its synonym/word-order variants appears in `norm_text`."""
        if not norm_text:
            return False
        vs = self.variants(clause)
        return any(v in norm_text for v in vs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "description": (
                "TCM four-diagnosis atomic trigger synonym and word-order equivalence table. "
                "Used ONLY for cross-case trigger matching (never relaxes strict verbatim source-case grounding)."
            ),
            "auto_word_order_prefixes": list(self.auto_word_order_prefixes),
            "groups": [list(g) for g in self.groups],
            "llm_expansions": {k: list(v) for k, v in sorted(self.llm_expansions.items())},
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TriggerSynonymTable:
        return cls(
            groups=d.get("groups"),
            llm_expansions=d.get("llm_expansions"),
            auto_word_order_prefixes=d.get("auto_word_order_prefixes") or ("苔", "舌", "脉"),
        )

    def save(self, path: str | Path = DEFAULT_SYNONYM_TABLE_PATH) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
        return p

    @classmethod
    def load(cls, path: str | Path = DEFAULT_SYNONYM_TABLE_PATH) -> TriggerSynonymTable:
        p = Path(path)
        if not p.exists():
            repo_cand = Path(__file__).resolve().parents[3] / path
            if repo_cand.exists():
                p = repo_cand
            else:
                return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    @classmethod
    def default(cls) -> TriggerSynonymTable:
        return cls.load(DEFAULT_SYNONYM_TABLE_PATH)


_SYNONYM_EXPAND_SYSTEM = (
    "你是中医四诊术语同义归一助手。给定一批原子化的中医症状/舌象/脉象短语（2~8字），"
    "请为每条短语补充 0~4 个临床严格等价的常见同义表达或语序变体（每个 2~8 字，严禁引入不同证候或宽泛概念）。\n"
    '请严格仅输出合法 JSON：{"synonyms": {"原短语1": ["同义词1", "同义词2"], ...}}'
)


def expand_synonym_table_with_llm(
    llm_client: Any,
    clauses: Sequence[str],
    cache_path: str | Path | None = None,
    *,
    table: TriggerSynonymTable | None = None,
    max_clause_len: int = 10,
    min_clause_len: int = 2,
    sample_id: str = "diffskill_trigger_synonyms",
) -> TriggerSynonymTable:
    """One-shot cached LLM expansion of atomic trigger clauses into a persistent JSON synonym table.

    Makes 0 LLM calls when all input clauses are already present in `table.llm_expansions`.
    """
    if table is None:
        table = TriggerSynonymTable.load(cache_path) if cache_path is not None else TriggerSynonymTable.default()

    pending: list[str] = []
    seen: set[str] = set()
    for cl in clauses:
        nc = _normalize_clause(cl)
        if not nc or len(nc) < min_clause_len or len(nc) > max_clause_len:
            continue
        if nc not in table.llm_expansions and nc not in seen:
            seen.add(nc)
            pending.append(nc)

    if not pending:
        return table

    user_msg = (
        "请为以下中医原子化触发词条补充临床严格等价的同义词（JSON格式）：\n"
        + json.dumps(pending, ensure_ascii=False)
    )
    res = llm_client.chat_json(
        [
            {"role": "system", "content": _SYNONYM_EXPAND_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        task="diffskill_synonym_expand",
        sample_id=sample_id,
        temperature=0.0,
        max_tokens=1024,
    )
    raw_map = res.data.get("synonyms") if (res.ok and isinstance(res.data, dict)) else None
    if isinstance(raw_map, Mapping):
        for cl in pending:
            raw_vals = raw_map.get(cl) or []
            if isinstance(raw_vals, str):
                raw_vals = [raw_vals]
            clean_vals: list[str] = []
            if isinstance(raw_vals, list):
                for v in raw_vals:
                    nv = _normalize_clause(str(v))
                    if nv and nv != cl and min_clause_len <= len(nv) <= max_clause_len:
                        if nv not in clean_vals:
                            clean_vals.append(nv)
            table.llm_expansions[cl] = clean_vals
        table._rebuild_index()
        if cache_path is not None:
            table.save(cache_path)
    return table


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


def verify_trigger_grounding(
    trigger: SkillTrigger,
    source_text: str,
    max_clause_len: int = 10,
    min_clause_len: int = 2,
) -> tuple[bool, str]:
    """Hard atomic-length + verbatim source-text grounding check (NEVER uses synonym table).

    Returns `(ok, reason_code)`:
      - `(False, "empty_clauses")`    : empty clause list
      - `(False, "clause_too_short")` : any normalized clause length < `min_clause_len` (default 2)
      - `(False, "clause_too_long")`  : any normalized clause length > `max_clause_len` (default 10)
      - `(False, "ungrounded")`       : any clause not found verbatim in `source_text`
                                        (only whitespace collapsing & full/half-width punct norm allowed)
      - `(True, "ok")`                : all clauses pass length and verbatim source-text checks
    """
    if not trigger.clauses:
        return False, "empty_clauses"
    for cl in trigger.clauses:
        nc = _normalize_clause(cl)
        if len(nc) < int(min_clause_len):
            return False, "clause_too_short"
        if len(nc) > int(max_clause_len):
            return False, "clause_too_long"
    if len(find_ungrounded_clauses(trigger, source_text)) > 0:
        return False, "ungrounded"
    return True, "ok"


TriggerMatcherFn = Callable[[SkillTrigger, str], bool]


def match_trigger(
    trigger: SkillTrigger,
    text: str,
    *,
    custom_matcher: TriggerMatcherFn | None = None,
    synonym_table: TriggerSynonymTable | None = None,
) -> bool:
    """Match a `SkillTrigger` against case EMR text (optional cross-case synonym table or custom hook)."""
    if not trigger.clauses:
        return False
    if custom_matcher is not None:
        return bool(custom_matcher(trigger, text))
    norm_text = normalize_for_grounding(text)
    norm_clauses = [_normalize_clause(c) for c in trigger.clauses]
    norm_clauses = [c for c in norm_clauses if c]
    if not norm_clauses:
        return False
    if synonym_table is not None:
        if trigger.logic == "all_of":
            return all(synonym_table.match_clause(c, norm_text) for c in norm_clauses)
        return any(synonym_table.match_clause(c, norm_text) for c in norm_clauses)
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
    """Programmatically computed empirical statistics for a single `SkillOp` (point + Wilson LB)."""

    op: str
    from_herb: str = ""
    to_herb: str = ""
    applied_count: int = 0
    hit_count: int = 0
    point_prob: float = 0.0
    wilson_lb: float = 0.0
    cond_prob: float = 0.0  # effective p_eff (= wilson_lb when use_wilson_lower_bound=True else point_prob)
    base_rate: float = 0.0
    lift: float = 0.0
    passed: bool = False
    # Extra breakdown for SUPPRESS / REPLACE (suppress side + add side)
    suppress_hit_count: int = 0
    suppress_point_prob: float = 0.0
    suppress_wilson_lb: float = 0.0
    suppress_prob: float = 0.0  # effective suppress p_eff
    suppress_base_rate: float = 0.0
    suppress_lift: float = 0.0
    add_hit_count: int = 0
    used_wilson: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "from_herb": self.from_herb,
            "to_herb": self.to_herb,
            "applied_count": int(self.applied_count),
            "hit_count": int(self.hit_count),
            "point_prob": float(self.point_prob),
            "wilson_lb": float(self.wilson_lb),
            "cond_prob": float(self.cond_prob),
            "base_rate": float(self.base_rate),
            "lift": float(self.lift),
            "passed": bool(self.passed),
            "suppress_hit_count": int(self.suppress_hit_count),
            "suppress_point_prob": float(self.suppress_point_prob),
            "suppress_wilson_lb": float(self.suppress_wilson_lb),
            "suppress_prob": float(self.suppress_prob),
            "suppress_base_rate": float(self.suppress_base_rate),
            "suppress_lift": float(self.suppress_lift),
            "add_hit_count": int(self.add_hit_count),
            "used_wilson": bool(self.used_wilson),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> OpStats:
        cond_p = float(d.get("cond_prob", 0.0))
        sup_p = float(d.get("suppress_prob", 0.0))
        return cls(
            op=str(d.get("op", "")),
            from_herb=str(d.get("from_herb", "")),
            to_herb=str(d.get("to_herb", "")),
            applied_count=int(d.get("applied_count", 0)),
            hit_count=int(d.get("hit_count", 0)),
            point_prob=float(d.get("point_prob", cond_p)),
            wilson_lb=float(d.get("wilson_lb", cond_p)),
            cond_prob=cond_p,
            base_rate=float(d.get("base_rate", 0.0)),
            lift=float(d.get("lift", 0.0)),
            passed=bool(d.get("passed", False)),
            suppress_hit_count=int(d.get("suppress_hit_count", 0)),
            suppress_point_prob=float(d.get("suppress_point_prob", sup_p)),
            suppress_wilson_lb=float(d.get("suppress_wilson_lb", sup_p)),
            suppress_prob=sup_p,
            suppress_base_rate=float(d.get("suppress_base_rate", 0.0)),
            suppress_lift=float(d.get("suppress_lift", 0.0)),
            add_hit_count=int(d.get("add_hit_count", 0)),
            used_wilson=bool(d.get("used_wilson", True)),
        )


@dataclass
class SkillStats:
    """100% programmatically computed verification statistics with strict OOS vs in-sample separation.

    Primary fields (`support`, `trigger_precision`, `op_stats`, `net_noncore_f1_gain`, `utility_score`)
    are ALWAYS strictly **out-of-sample** (excluding the proposal's own `source_batch_case_ids`).
    Control fields (`in_sample_*`) record performance strictly on `source_batch_case_ids` for audit.
    """

    # Primary: Out-of-Sample (OOS) statistics
    support: int = 0
    trigger_precision: float = 0.0
    positive_gain_count: int = 0
    negative_or_zero_count: int = 0
    op_stats: list[OpStats] = field(default_factory=list)
    pruned_ops_count: int = 0
    pruned_op_stats: list[OpStats] = field(default_factory=list)
    net_noncore_f1_gain: float = 0.0
    utility_score: float = 0.0
    verified_at_step: int = 0
    reject_reason: str = ""
    # Control: In-Sample statistics (proposal batch only)
    in_sample_support: int = 0
    in_sample_trigger_precision: float = 0.0
    in_sample_positive_gain_count: int = 0
    in_sample_negative_or_zero_count: int = 0
    in_sample_op_stats: list[OpStats] = field(default_factory=list)
    in_sample_net_noncore_f1_gain: float = 0.0
    in_sample_utility_score: float = 0.0

    def out_of_sample_dict(self) -> dict[str, Any]:
        return {
            "support": int(self.support),
            "trigger_precision": float(self.trigger_precision),
            "positive_gain_count": int(self.positive_gain_count),
            "negative_or_zero_count": int(self.negative_or_zero_count),
            "op_stats": [os.to_dict() for os in self.op_stats],
            "pruned_ops_count": int(self.pruned_ops_count),
            "pruned_op_stats": [os.to_dict() for os in self.pruned_op_stats],
            "net_noncore_f1_gain": float(self.net_noncore_f1_gain),
            "utility_score": float(self.utility_score),
            "verified_at_step": int(self.verified_at_step),
            "reject_reason": str(self.reject_reason),
        }

    def in_sample_dict(self) -> dict[str, Any]:
        return {
            "support": int(self.in_sample_support),
            "trigger_precision": float(self.in_sample_trigger_precision),
            "positive_gain_count": int(self.in_sample_positive_gain_count),
            "negative_or_zero_count": int(self.in_sample_negative_or_zero_count),
            "op_stats": [os.to_dict() for os in self.in_sample_op_stats],
            "net_noncore_f1_gain": float(self.in_sample_net_noncore_f1_gain),
            "utility_score": float(self.in_sample_utility_score),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            # Flat primary (OOS) fields
            "support": int(self.support),
            "trigger_precision": float(self.trigger_precision),
            "positive_gain_count": int(self.positive_gain_count),
            "negative_or_zero_count": int(self.negative_or_zero_count),
            "op_stats": [os.to_dict() for os in self.op_stats],
            "pruned_ops_count": int(self.pruned_ops_count),
            "pruned_op_stats": [os.to_dict() for os in self.pruned_op_stats],
            "net_noncore_f1_gain": float(self.net_noncore_f1_gain),
            "utility_score": float(self.utility_score),
            "verified_at_step": int(self.verified_at_step),
            "reject_reason": str(self.reject_reason),
            # Flat control (in-sample) fields
            "in_sample_support": int(self.in_sample_support),
            "in_sample_trigger_precision": float(self.in_sample_trigger_precision),
            "in_sample_positive_gain_count": int(self.in_sample_positive_gain_count),
            "in_sample_negative_or_zero_count": int(self.in_sample_negative_or_zero_count),
            "in_sample_op_stats": [os.to_dict() for os in self.in_sample_op_stats],
            "in_sample_net_noncore_f1_gain": float(self.in_sample_net_noncore_f1_gain),
            "in_sample_utility_score": float(self.in_sample_utility_score),
            # Explicit nested dual-scope views
            "out_of_sample": self.out_of_sample_dict(),
            "in_sample": self.in_sample_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SkillStats:
        oos = d.get("out_of_sample") if isinstance(d.get("out_of_sample"), Mapping) else {}
        ins = d.get("in_sample") if isinstance(d.get("in_sample"), Mapping) else {}
        return cls(
            support=int(d.get("support", oos.get("support", 0))),
            trigger_precision=float(d.get("trigger_precision", oos.get("trigger_precision", 0.0))),
            positive_gain_count=int(d.get("positive_gain_count", oos.get("positive_gain_count", 0))),
            negative_or_zero_count=int(d.get("negative_or_zero_count", oos.get("negative_or_zero_count", 0))),
            op_stats=[OpStats.from_dict(x) for x in (d.get("op_stats") or oos.get("op_stats") or [])],
            pruned_ops_count=int(d.get("pruned_ops_count", oos.get("pruned_ops_count", 0))),
            pruned_op_stats=[
                OpStats.from_dict(x)
                for x in (d.get("pruned_op_stats") or oos.get("pruned_op_stats") or [])
            ],
            net_noncore_f1_gain=float(d.get("net_noncore_f1_gain", oos.get("net_noncore_f1_gain", 0.0))),
            utility_score=float(d.get("utility_score", oos.get("utility_score", 0.0))),
            verified_at_step=int(d.get("verified_at_step", oos.get("verified_at_step", 0))),
            reject_reason=str(d.get("reject_reason", oos.get("reject_reason", ""))),
            in_sample_support=int(d.get("in_sample_support", ins.get("support", 0))),
            in_sample_trigger_precision=float(
                d.get("in_sample_trigger_precision", ins.get("trigger_precision", 0.0))
            ),
            in_sample_positive_gain_count=int(
                d.get("in_sample_positive_gain_count", ins.get("positive_gain_count", 0))
            ),
            in_sample_negative_or_zero_count=int(
                d.get("in_sample_negative_or_zero_count", ins.get("negative_or_zero_count", 0))
            ),
            in_sample_op_stats=[
                OpStats.from_dict(x) for x in (d.get("in_sample_op_stats") or ins.get("op_stats") or [])
            ],
            in_sample_net_noncore_f1_gain=float(
                d.get("in_sample_net_noncore_f1_gain", ins.get("net_noncore_f1_gain", 0.0))
            ),
            in_sample_utility_score=float(
                d.get("in_sample_utility_score", ins.get("utility_score", 0.0))
            ),
        )


@dataclass
class DiffSkill:
    """One verified (or pending) differential prescribing skill belonging to a single doctor's library."""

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
    # Immutable provenance fields for strict out-of-sample verification (Fix 1)
    source_batch_id: int = 0
    source_batch_case_ids: list[str] = field(default_factory=list)
    source_case_ids: list[str] = field(default_factory=list)
    created_batch_id: int = 0
    pending_target_skill_id: str = ""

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
                f" (oos_supp={self.stats.support}, prec={self.stats.trigger_precision*100:.0f}%, "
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
            "source_batch_id": int(self.source_batch_id),
            "source_batch_case_ids": list(self.source_batch_case_ids),
            "source_case_ids": list(self.source_case_ids),
            "created_batch_id": int(self.created_batch_id),
            "pending_target_skill_id": str(self.pending_target_skill_id),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DiffSkill:
        sbid = int(d.get("source_batch_id", 0))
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
            source_batch_id=sbid,
            source_batch_case_ids=[str(x).strip() for x in (d.get("source_batch_case_ids") or []) if str(x).strip()],
            source_case_ids=[str(x).strip() for x in (d.get("source_case_ids") or []) if str(x).strip()],
            created_batch_id=int(d.get("created_batch_id", sbid)),
            pending_target_skill_id=str(d.get("pending_target_skill_id", "")),
        )


class DiffSkillLibrary:
    """Per-doctor independent library of verified differential prescribing skills + pending pool."""

    def __init__(self) -> None:
        self.skills: list[DiffSkill] = []
        self.pending_validation_pool: list[DiffSkill] = []
        self.retired_skills: list[DiffSkill] = []
        self.next_id: int = 1
        self.audit_counters: dict[str, int] = {
            "proposed": 0,
            "accepted": 0,
            "accepted_new": 0,
            "accepted_from_pending": 0,
            "deferred_to_pending": 0,
            "rejected_clause_too_long": 0,
            "rejected_too_many_clauses": 0,
            "rejected_ungrounded": 0,
            "rejected_low_support": 0,
            "rejected_wilson_threshold": 0,
            "rejected_nonpositive_gain": 0,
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
        sub.pending_validation_pool = [copy.deepcopy(s) for s in self.pending_validation_pool]
        sub.retired_skills = [copy.deepcopy(s) for s in self.retired_skills]
        sub.next_id = self.next_id
        sub.audit_counters = dict(self.audit_counters)
        return sub

    def render_text(self) -> str:
        act = self.active_skills()
        header = (
            f"# DiffSkill Library (active={len(act)}, pending={len(self.pending_validation_pool)}, "
            f"retired={len(self.retired_skills)}, "
            f"rejected_clause_too_long={self.audit_counters.get('rejected_clause_too_long', 0)}, "
            f"rejected_ungrounded={self.audit_counters.get('rejected_ungrounded', 0)}, "
            f"rejected_low_support={self.audit_counters.get('rejected_low_support', 0)}, "
            f"rejected_wilson_threshold={self.audit_counters.get('rejected_wilson_threshold', 0)}, "
            f"rejected_nonpositive_gain={self.audit_counters.get('rejected_nonpositive_gain', 0)}, "
            f"merged={self.audit_counters.get('merged', 0)}, "
            f"split_refined={self.audit_counters.get('split_refined', 0)})"
        )
        if not act:
            return header + "\n（当前尚无通过验证的差分技能）"
        return header + "\n\n" + "\n\n".join(s.render_text(include_stats=True) for s in act)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skills": [s.to_dict() for s in self.skills],
            "pending_validation_pool": [s.to_dict() for s in self.pending_validation_pool],
            "retired_skills": [s.to_dict() for s in self.retired_skills],
            "next_id": int(self.next_id),
            "audit_counters": dict(self.audit_counters),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DiffSkillLibrary:
        lib = cls()
        lib.skills = [DiffSkill.from_dict(x) for x in (d.get("skills") or [])]
        lib.pending_validation_pool = [DiffSkill.from_dict(x) for x in (d.get("pending_validation_pool") or [])]
        lib.retired_skills = [DiffSkill.from_dict(x) for x in (d.get("retired_skills") or [])]
        lib.next_id = int(
            d.get("next_id", len(lib.skills) + len(lib.pending_validation_pool) + len(lib.retired_skills) + 1)
        )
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
    """Programmatic verifier thresholds calibrated for 95% Wilson lower bound in small-sample streaming.

    Small-sample 95% Wilson LB reference (`z = 1.959963984540054`):
      - 3/3 = 100% -> LB = 0.4385  (rejected by default `min_suppress_prob=0.50`)
      - 4/4 = 100% -> LB = 0.5101  (accepted by default `min_suppress_prob=0.50`)
      - 5/5 = 100% -> LB = 0.5655
      - 3/4 =  75% -> LB = 0.3006  (accepted by `min_add_prob=0.25` when `base_rate <= 0.25`)
      - 2/3 =  67% -> LB = 0.2077  (rejected by `min_add_prob=0.25`)
    Set `use_wilson_lower_bound=False` to ablate back to raw point estimates (`k / n`).
    """

    min_support: int = 3
    use_wilson_lower_bound: bool = True
    wilson_z: float = WILSON_Z_95
    min_add_lift: float = 1.20
    min_add_prob: float = 0.25
    min_suppress_prob: float = 0.50
    min_suppress_lift: float = 1.00
    min_op_applied: int = 2
    min_suppress_applied: int | None = None
    min_replace_applied: int | None = None
    core_threshold: float = 0.40
    top_k: int = 15
    max_clause_len: int = 10
    min_clause_len: int = 2
    max_pending_pool_size: int = 60
    pending_max_wait_batches: int = 3

    @property
    def eff_min_suppress_applied(self) -> int:
        return int(self.min_op_applied if self.min_suppress_applied is None else self.min_suppress_applied)

    @property
    def eff_min_replace_applied(self) -> int:
        return int(self.min_op_applied if self.min_replace_applied is None else self.min_replace_applied)

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_support": int(self.min_support),
            "use_wilson_lower_bound": bool(self.use_wilson_lower_bound),
            "wilson_z": float(self.wilson_z),
            "min_add_lift": float(self.min_add_lift),
            "min_add_prob": float(self.min_add_prob),
            "min_suppress_prob": float(self.min_suppress_prob),
            "min_suppress_lift": float(self.min_suppress_lift),
            "min_op_applied": int(self.min_op_applied),
            "min_suppress_applied": self.eff_min_suppress_applied,
            "min_replace_applied": self.eff_min_replace_applied,
            "core_threshold": float(self.core_threshold),
            "top_k": int(self.top_k),
            "max_clause_len": int(self.max_clause_len),
            "min_clause_len": int(self.min_clause_len),
            "max_pending_pool_size": int(self.max_pending_pool_size),
            "pending_max_wait_batches": int(self.pending_max_wait_batches),
        }


def _evaluate_skill_on_records(
    skill: DiffSkill,
    records: Sequence[RevealedDraftRecord],
    *,
    config: VerifierConfig,
    ignore_trigger: bool = False,
    trigger_matcher: TriggerMatcherFn | None = None,
    synonym_table: TriggerSynonymTable | None = None,
) -> tuple[int, float, int, int, list[OpStats], float, float, list[tuple[RevealedDraftRecord, float]]]:
    """Compute exact empirical op stats & NonCore F1@15 net gain strictly on `records`."""
    n_total = len(records)
    if n_total == 0 or not skill.ops:
        return 0, 0.0, 0, 0, [], 0.0, 0.0, []

    core_herbs, _ = compute_core_herbs(
        [r.gold_herbs for r in records],
        threshold=config.core_threshold,
    )

    if ignore_trigger:
        covered = list(records)
    else:
        covered = [
            r
            for r in records
            if match_trigger(
                skill.trigger,
                r.text,
                custom_matcher=trigger_matcher,
                synonym_table=synonym_table,
            )
        ]

    support = len(covered)
    if support == 0:
        return 0, 0.0, 0, 0, [], 0.0, 0.0, []

    use_w = bool(config.use_wilson_lower_bound)
    z = float(config.wilson_z)
    min_sup_app = config.eff_min_suppress_applied
    min_rep_app = config.eff_min_replace_applied

    def _suppress_passes(applied: int, p_eff: float, base_fp: float, lift_val: float, min_app: int) -> bool:
        if applied < min_app:
            return False
        if p_eff < config.min_suppress_prob - 1e-12:
            return False
        # Special boundary handling when base_fp_rate == 1.0 (100% false positive in OOS base):
        # Under Wilson 95% LB, p_eff < 1.0 for every finite sample n, so requiring p_eff > 1.0 or
        # lift = p_eff / 1.0 >= 1.0 would make a 100%-FP herb impossible to suppress.
        # In this boundary case, passing `p_eff >= min_suppress_prob` is sufficient.
        if base_fp >= 1.0 - 1e-12:
            return True
        return (p_eff > base_fp + 1e-12) and (lift_val >= config.min_suppress_lift - 1e-12)

    op_stats_list: list[OpStats] = []
    for op in skill.ops:
        if op.op == "ADD":
            a = op.to_herb
            hit = sum(1 for r in covered if a in r.gold_set)
            point_p = hit / float(support)
            w_lb = wilson_lower_bound(hit, support, z)
            p_eff = w_lb if use_w else point_p
            base_cnt = sum(1 for r in records if a in r.gold_set)
            base_p = base_cnt / float(n_total)
            lift = (p_eff / base_p) if base_p > 0.0 else 0.0
            passed = (
                p_eff >= config.min_add_prob - 1e-12
                and p_eff > base_p + 1e-12
                and lift >= config.min_add_lift - 1e-12
            )
            op_stats_list.append(
                OpStats(
                    op="ADD",
                    from_herb="",
                    to_herb=a,
                    applied_count=support,
                    hit_count=hit,
                    point_prob=point_p,
                    wilson_lb=w_lb,
                    cond_prob=p_eff,
                    base_rate=base_p,
                    lift=lift,
                    passed=passed,
                    add_hit_count=hit,
                    used_wilson=use_w,
                )
            )
        elif op.op == "SUPPRESS":
            b = op.from_herb
            cov_b = [r for r in covered if b in r.d0_top15_set]
            all_b = [r for r in records if b in r.d0_top15_set]
            applied = len(cov_b)
            fp_b = sum(1 for r in cov_b if b not in r.gold_set)
            point_p = (fp_b / float(applied)) if applied > 0 else 0.0
            w_lb = wilson_lower_bound(fp_b, applied, z)
            p_eff = w_lb if use_w else point_p
            base_p = (sum(1 for r in all_b if b not in r.gold_set) / float(len(all_b))) if all_b else 0.0
            lift = (p_eff / max(base_p, 1e-6)) if base_p > 0.0 else 0.0
            passed = _suppress_passes(applied, p_eff, base_p, lift, min_sup_app)
            op_stats_list.append(
                OpStats(
                    op="SUPPRESS",
                    from_herb=b,
                    to_herb="",
                    applied_count=applied,
                    hit_count=fp_b,
                    point_prob=point_p,
                    wilson_lb=w_lb,
                    cond_prob=p_eff,
                    base_rate=base_p,
                    lift=lift,
                    passed=passed,
                    suppress_hit_count=fp_b,
                    suppress_point_prob=point_p,
                    suppress_wilson_lb=w_lb,
                    suppress_prob=p_eff,
                    suppress_base_rate=base_p,
                    suppress_lift=lift,
                    used_wilson=use_w,
                )
            )
        else:  # REPLACE(B -> A)
            b, a = op.from_herb, op.to_herb
            cov_b = [r for r in covered if b in r.d0_top15_set]
            all_b = [r for r in records if b in r.d0_top15_set]
            sup_applied = len(cov_b)
            fp_b = sum(1 for r in cov_b if b not in r.gold_set)
            sup_point = (fp_b / float(sup_applied)) if sup_applied > 0 else 0.0
            sup_lb = wilson_lower_bound(fp_b, sup_applied, z)
            sup_eff = sup_lb if use_w else sup_point
            sup_base = (sum(1 for r in all_b if b not in r.gold_set) / float(len(all_b))) if all_b else 0.0
            sup_lift = (sup_eff / max(sup_base, 1e-6)) if sup_base > 0.0 else 0.0
            sup_passed = _suppress_passes(sup_applied, sup_eff, sup_base, sup_lift, min_rep_app)

            add_hit = sum(1 for r in cov_b if a in r.gold_set)
            add_point = (add_hit / float(sup_applied)) if sup_applied > 0 else 0.0
            add_lb = wilson_lower_bound(add_hit, sup_applied, z)
            add_eff = add_lb if use_w else add_point
            add_base = sum(1 for r in records if a in r.gold_set) / float(n_total)
            add_lift = (add_eff / add_base) if add_base > 0.0 else 0.0
            add_passed = (
                add_eff >= config.min_add_prob - 1e-12
                and add_eff > add_base + 1e-12
                and add_lift >= config.min_add_lift - 1e-12
            )
            joint_hit = sum(1 for r in cov_b if (b not in r.gold_set) and (a in r.gold_set))

            op_stats_list.append(
                OpStats(
                    op="REPLACE",
                    from_herb=b,
                    to_herb=a,
                    applied_count=sup_applied,
                    hit_count=joint_hit,
                    point_prob=add_point,
                    wilson_lb=add_lb,
                    cond_prob=add_eff,
                    base_rate=add_base,
                    lift=add_lift,
                    passed=sup_passed and add_passed,
                    suppress_hit_count=fp_b,
                    suppress_point_prob=sup_point,
                    suppress_wilson_lb=sup_lb,
                    suppress_prob=sup_eff,
                    suppress_base_rate=sup_base,
                    suppress_lift=sup_lift,
                    add_hit_count=add_hit,
                    used_wilson=use_w,
                )
            )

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
    return support, trig_prec, pos_cnt, neg_zero_cnt, op_stats_list, mean_gain, utility, case_deltas


def verify_skill_candidate(
    skill: DiffSkill,
    revealed_records: Sequence[RevealedDraftRecord],
    *,
    config: VerifierConfig = VerifierConfig(),
    ignore_trigger: bool = False,
    trigger_matcher: TriggerMatcherFn | None = None,
    synonym_table: TriggerSynonymTable | None = None,
    exclude_case_ids: set[str] | Sequence[str] | None = None,
    step: int = 0,
    prune_ops: bool = True,
) -> tuple[bool, SkillStats, list[tuple[RevealedDraftRecord, float]]]:
    """Programmatically verify a candidate `DiffSkill` strictly OUT-OF-SAMPLE (0 LLM calls).

    Excludes `exclude_case_ids` (defaulting to `skill.source_batch_case_ids` when not supplied)
    from `revealed_records` so that core herbs, single-herb base rates, Wilson lower bounds, and
    `net_noncore_f1_gain` are computed strictly on out-of-sample revealed training cases.
    Simultaneously computes control `in_sample_*` stats on the excluded proposal batch for audit.

    A candidate is accepted iff ALL 3 OOS criteria hold:
      1. OOS `support >= config.min_support`
      2. At least one op passes its Wilson 95% LB (or point-estimate ablation) probability & lift gate
      3. OOS mean `net_noncore_f1_gain` over covered cases is strictly `> 0`

    Returns `(accepted, stats, oos_covered_case_deltas)`.
    """
    if not skill.ops:
        return False, SkillStats(verified_at_step=step, reject_reason="empty_ops"), []

    excl: set[str] = (
        set(skill.source_batch_case_ids) if exclude_case_ids is None else {str(x) for x in exclude_case_ids}
    )
    oos_records = [r for r in revealed_records if r.case_id not in excl] if excl else list(revealed_records)
    in_sample_records = [r for r in revealed_records if r.case_id in excl] if excl else []

    previous_pruned_count = int(skill.stats.pruned_ops_count)
    previous_pruned_stats = list(skill.stats.pruned_op_stats)
    (
        oos_supp,
        oos_prec,
        oos_pos,
        oos_negz,
        oos_ops,
        oos_gain,
        oos_util,
        oos_deltas,
    ) = _evaluate_skill_on_records(
        skill,
        oos_records,
        config=config,
        ignore_trigger=ignore_trigger,
        trigger_matcher=trigger_matcher,
        synonym_table=synonym_table,
    )

    if in_sample_records:
        (
            ins_supp,
            ins_prec,
            ins_pos,
            ins_negz,
            ins_ops,
            ins_gain,
            ins_util,
            _,
        ) = _evaluate_skill_on_records(
            skill,
            in_sample_records,
            config=config,
            ignore_trigger=ignore_trigger,
            trigger_matcher=trigger_matcher,
            synonym_table=synonym_table,
        )
    else:
        ins_supp, ins_prec, ins_pos, ins_negz, ins_ops, ins_gain, ins_util = (0, 0.0, 0, 0, [], 0.0, 0.0)

    pruned_now: list[OpStats] = []
    if prune_ops and oos_supp >= config.min_support and oos_ops:
        passing_ops = [op for op, op_stat in zip(skill.ops, oos_ops) if op_stat.passed]
        pruned_now = [op_stat for op_stat in oos_ops if not op_stat.passed]
        if passing_ops and len(passing_ops) != len(skill.ops):
            skill.ops = passing_ops
            (
                oos_supp,
                oos_prec,
                oos_pos,
                oos_negz,
                oos_ops,
                oos_gain,
                oos_util,
                oos_deltas,
            ) = _evaluate_skill_on_records(
                skill,
                oos_records,
                config=config,
                ignore_trigger=ignore_trigger,
                trigger_matcher=trigger_matcher,
                synonym_table=synonym_table,
            )
            if in_sample_records:
                (
                    ins_supp,
                    ins_prec,
                    ins_pos,
                    ins_negz,
                    ins_ops,
                    ins_gain,
                    ins_util,
                    _,
                ) = _evaluate_skill_on_records(
                    skill,
                    in_sample_records,
                    config=config,
                    ignore_trigger=ignore_trigger,
                    trigger_matcher=trigger_matcher,
                    synonym_table=synonym_table,
                )

    if oos_supp < config.min_support:
        accepted = False
        reject_reason = "low_support"
    elif not oos_ops or not all(os.passed for os in oos_ops):
        accepted = False
        reject_reason = "wilson_threshold"
    elif oos_gain <= 1e-12:
        accepted = False
        reject_reason = "nonpositive_gain"
    else:
        accepted = True
        reject_reason = ""

    stats = SkillStats(
        support=oos_supp,
        trigger_precision=oos_prec,
        positive_gain_count=oos_pos,
        negative_or_zero_count=oos_negz,
        op_stats=oos_ops,
        pruned_ops_count=previous_pruned_count + len(pruned_now),
        pruned_op_stats=previous_pruned_stats + pruned_now,
        net_noncore_f1_gain=oos_gain,
        utility_score=oos_util,
        verified_at_step=step,
        reject_reason=reject_reason,
        in_sample_support=ins_supp,
        in_sample_trigger_precision=ins_prec,
        in_sample_positive_gain_count=ins_pos,
        in_sample_negative_or_zero_count=ins_negz,
        in_sample_op_stats=ins_ops,
        in_sample_net_noncore_f1_gain=ins_gain,
        in_sample_utility_score=ins_util,
    )
    return accepted, stats, oos_deltas


def _compute_support_distribution(values: Sequence[int]) -> dict[str, Any]:
    """Summarize active skills' OOS support distribution for per-batch diagnostic telemetry."""
    sorted_vals = sorted(int(v) for v in values)
    if not sorted_vals:
        return {
            "values": [],
            "min": 0,
            "p25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p75": 0.0,
            "max": 0,
        }
    arr = np.asarray(sorted_vals, dtype=np.float64)
    return {
        "values": sorted_vals,
        "min": int(sorted_vals[0]),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.percentile(arr, 50)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "max": int(sorted_vals[-1]),
    }


# ---------------------------------------------------------------------------
# LLM Prompts for DiffSkill (Proposal, Contrastive Refine, LLM Apply)
# ---------------------------------------------------------------------------

_DIFFSKILL_PROPOSE_SYSTEM = (
    "你是中医差分开方技能归纳模块（DiffSkill Proposer）。\n"
    "给定同一位主治医生的一批高残差已揭晓训练病例（每例含病历原文 x、零样本草稿 d0、医生真实处方 y、"
    "漏开药/多开假阳性药及同功效类别候选替换对），请提出 1~3 条结构化差分技能提案（CREATE 新技能或 REFINE 已有技能）。\n"
    "硬性约束：\n"
    "1. all_of 通常只写 1~2 条、最多 3 条可跨多例复用的高频原子临床表现；any_of 写 2~4 条同类表现。每条 2~5 个汉字（如“鼻痒”“喷嚏”“哮喘”）；"
    "严禁把单个患者的舌脉细节拼成 4~6 条子句，也不得写长句或复合描述；\n"
    "2. 每一条 trigger.clauses 子句都必须严格逐字摘自对应的来源病例原文 x，严禁凭空编造原文中不存在的词句，否则提案将被系统直接拒绝；\n"
    "3. 每条提案只保留 1~4 个核心差分操作；每条 operation 的 reason 与 rationale.explanation 各写一句。操作仅允许 ADD / SUPPRESS / REPLACE，药名使用规范纯中药名；\n"
    "4. 严禁假设或虚构未提供的信息，仅从病历与草稿差异中归纳该医生相对教科书先验的稳定偏置；整段输出尽量控制在 1500 tokens 内。\n"
    "请严格仅输出一个合法的 JSON 对象：\n"
    '{"proposals": [\n'
    '  {"action": "CREATE", "target_skill_id": "", "source_case_id": "对应病例ID",\n'
    '   "trigger": {"logic": "all_of", "clauses": ["鼻塞", "苔黄腻"]},\n'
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
    "硬性约束：\n"
    "1. all_of 通常使用 1~2 条、最多 3 条跨多例可复用的高频原子临床表现；any_of 使用 2~4 条同类表现；每条 2~5 字（如“鼻痒”“喷嚏”“哮喘”）。"
    "严禁拼接单例的 4~6 项舌脉细节或写复合长句；\n"
    "2. 每条子句必须逐字出现在所引用正例的病历原文 x 中！\n"
    "3. 只返回一个可复用 trigger，reason 用一句话；输出尽量控制在 1500 tokens 内。\n"
    "请严格仅输出一个合法的 JSON 对象：\n"
    '{"source_case_id": "正例病例ID", "trigger": {"logic": "all_of", "clauses": ["咳嗽", "咽痒"]}, "reason": "简短说明"}'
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
        synonym_table: TriggerSynonymTable | None = None,
        synonym_table_path: str | Path | None = DEFAULT_SYNONYM_TABLE_PATH,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
        propose_max_tokens: int = 4096,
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
        self.propose_max_tokens = max(1, int(propose_max_tokens))
        self.embedder: Embedder = embedder if embedder is not None else TfidfSVDEmbedder(n_components=64)
        self.trigger_matcher = trigger_matcher
        if synonym_table is not None:
            self.synonym_table: TriggerSynonymTable | None = synonym_table
        elif synonym_table_path is not None:
            self.synonym_table = TriggerSynonymTable.load(synonym_table_path)
        else:
            self.synonym_table = None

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
        self.batch_count: int = 0
        self.batch_diagnostics: list[dict[str, Any]] = []
        self._d0_runtime_cache: dict[str, Prediction] = {}
        self._lock = threading.RLock()

    @property
    def pending_validation_pool(self) -> list[DiffSkill]:
        return self.library.pending_validation_pool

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
            sk
            for sk in pool
            if match_trigger(
                sk.trigger,
                case_input.text,
                custom_matcher=self.trigger_matcher,
                synonym_table=self.synonym_table,
            )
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

    def _chat_json_compact_retry(
        self,
        messages: list[dict[str, str]],
        *,
        task: str,
        sample_id: str,
        temperature: float,
        max_tokens: int,
        compact_hint: str,
    ) -> tuple[Any, int, int]:
        """Retry one failed/truncated JSON call once with a distinct compact cache identity."""
        first = self.llm.chat_json(
            messages,
            task=task,
            sample_id=sample_id,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        first_truncated = str(getattr(first, "finish_reason", "")).strip().lower() == "length"
        if bool(getattr(first, "ok", False)) and not first_truncated:
            return first, 0, 0

        retry_messages = [
            *messages,
            {"role": "user", "content": compact_hint},
        ]
        retried = self.llm.chat_json(
            retry_messages,
            task=task,
            sample_id=f"{sample_id}:retry_compact",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        retry_truncated = str(getattr(retried, "finish_reason", "")).strip().lower() == "length"
        if retry_truncated:
            retried.ok = False
            if not getattr(retried, "error", ""):
                retried.error = "truncated_after_compact_retry"
        return retried, 1, int(first_truncated) + int(retry_truncated)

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
                    "endpoint_id": str(d0.meta.get("endpoint_id", "")),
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
                    "endpoint_id": str(d0.meta.get("endpoint_id", "")),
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
        res, apply_retried, apply_truncated = self._chat_json_compact_retry(
            [
                {"role": "system", "content": _DIFFSKILL_APPLY_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_apply",
            sample_id=f"{self.name}:apply:{case_input.case_id}:s{self.steps_seen}",
            temperature=self.temperature,
            max_tokens=2048,
            compact_hint=(
                "精简重试：只输出完整合法 JSON；保留 syndrome、treatment、formula、至少15味 herbs 和 applied_ops。"
                "缩短每个 note，不省略字段、不输出代码围栏或 JSON 以外文字。"
            ),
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
                "apply_retried": bool(apply_retried),
                "apply_truncated": int(apply_truncated),
                "apply_failed": not bool(res.ok),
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
    ) -> tuple[bool, str, str]:
        """Verify atomic clause length (2..10) + strict verbatim grounding against source case `x`.

        NEVER uses synonym normalization. Returns `(ok, resolved_case_id, reason_code)`.
        """
        max_len = self.verifier_config.max_clause_len
        min_len = self.verifier_config.min_clause_len
        if not trigger.clauses:
            return False, "", "empty_clauses"
        # Check atomic clause length gate first (independent of case text)
        for cl in trigger.clauses:
            nc = _normalize_clause(cl)
            if len(nc) < min_len:
                return False, source_case_id, "clause_too_short"
            if len(nc) > max_len:
                return False, source_case_id, "clause_too_long"

        if source_case_id and source_case_id in batch_by_id:
            ok, reason = verify_trigger_grounding(
                trigger,
                batch_by_id[source_case_id].text,
                max_clause_len=max_len,
                min_clause_len=min_len,
            )
            return ok, source_case_id, reason
        # Fallback if LLM omitted or misformatted source_case_id: require all clauses grounded in one batch case
        for r in batch_records:
            ok, reason = verify_trigger_grounding(
                trigger,
                r.text,
                max_clause_len=max_len,
                min_clause_len=min_len,
            )
            if ok:
                return True, r.case_id, "ok"
        return False, source_case_id, "ungrounded"

    def _record_grounding_rejection(self, reason: str, diag: dict[str, Any] | None = None) -> None:
        if reason in ("clause_too_long", "clause_too_short"):
            self.library.audit_counters["rejected_clause_too_long"] += 1
            if diag is not None:
                diag["rejected_clause_too_long"] += 1
        elif reason == "ungrounded":
            self.library.audit_counters["rejected_ungrounded"] += 1
            if diag is not None:
                diag["rejected_ungrounded"] += 1
        else:
            self.library.audit_counters["rejected_malformed"] += 1
            if diag is not None:
                diag["rejected_malformed"] += 1

    def _record_clause_count_rejection(self, diag: dict[str, Any] | None = None) -> None:
        self.library.audit_counters["rejected_too_many_clauses"] += 1
        if diag is not None:
            diag["rejected_too_many_clauses"] += 1

    def _record_verifier_rejection(self, reason: str, diag: dict[str, Any] | None = None) -> None:
        self.library.audit_counters["rejected_verifier"] += 1
        if reason == "low_support":
            self.library.audit_counters["rejected_low_support"] += 1
            if diag is not None:
                diag["rejected_low_support"] += 1
        elif reason == "wilson_threshold":
            self.library.audit_counters["rejected_wilson_threshold"] += 1
            if diag is not None:
                diag["rejected_wilson_threshold"] += 1
        elif reason == "nonpositive_gain":
            self.library.audit_counters["rejected_nonpositive_gain"] += 1
            if diag is not None:
                diag["rejected_nonpositive_gain"] += 1
        else:
            self.library.audit_counters["rejected_malformed"] += 1
            if diag is not None:
                diag["rejected_malformed"] += 1

    def _enqueue_pending_candidate(self, cand: DiffSkill, diag: dict[str, Any]) -> None:
        """Place a grounded candidate with insufficient OOS support into `pending_validation_pool`."""
        max_sz = max(1, int(self.verifier_config.max_pending_pool_size))
        while len(self.library.pending_validation_pool) >= max_sz:
            self.library.pending_validation_pool.pop(0)
            self._record_verifier_rejection("low_support", diag)
        self.library.pending_validation_pool.append(cand)
        self.library.audit_counters["deferred_to_pending"] += 1
        diag["proposals_deferred_to_pending"] += 1

    def _verify_pending_pool(self, batch_idx: int, diag: dict[str, Any]) -> None:
        """Re-verify every candidate in `pending_validation_pool` strictly OUT-OF-SAMPLE."""
        if not self.library.pending_validation_pool:
            return
        remaining: list[DiffSkill] = []
        max_wait = max(1, int(self.verifier_config.pending_max_wait_batches))
        for cand in self.library.pending_validation_pool:
            prior_pruned = cand.stats.pruned_ops_count
            accepted, stats, case_deltas = verify_skill_candidate(
                cand,
                self.revealed_records,
                config=self.verifier_config,
                ignore_trigger=self.ignore_trigger,
                trigger_matcher=self.trigger_matcher,
                synonym_table=self.synonym_table,
                exclude_case_ids=cand.source_batch_case_ids,
                step=self.steps_seen,
                prune_ops=not self.skip_verification,
            )
            cand.stats = stats
            diag["pruned_ops_count"] += max(0, stats.pruned_ops_count - prior_pruned)
            cand.updated_step = self.steps_seen
            if len(cand.prototypes) < 3 and case_deltas:
                for rec, _ in sorted(case_deltas, key=lambda x: (-x[1], x[0].case_id)):
                    if rec.case_id not in cand.prototypes:
                        cand.prototypes.append(rec.case_id)
                    if len(cand.prototypes) >= 3:
                        break

            if stats.support < self.verifier_config.min_support:
                wait_batches = int(batch_idx) - int(cand.created_batch_id)
                if wait_batches >= max_wait:
                    self._record_verifier_rejection("low_support", diag)
                else:
                    remaining.append(cand)
                continue

            if not accepted:
                self._record_verifier_rejection(stats.reject_reason or "wilson_threshold", diag)
                continue

            # Accepted on strictly out-of-sample revealed cases -> promote to active library!
            target_id = cand.pending_target_skill_id
            existing_skill = self.library.get(target_id) if target_id else None
            if existing_skill is not None:
                if cand.stats.utility_score > existing_skill.stats.utility_score + 1e-12:
                    cand.pending_target_skill_id = ""
                    idx = next(i for i, s in enumerate(self.library.skills) if s.skill_id == existing_skill.skill_id)
                    self.library.skills[idx] = cand
                    self.library.audit_counters["accepted"] += 1
                    self.library.audit_counters["accepted_from_pending"] += 1
                    diag["accepted_from_pending"] += 1
                    diag["accepted_total"] += 1
                else:
                    self._record_verifier_rejection("nonpositive_gain", diag)
            else:
                cand.pending_target_skill_id = ""
                self.library.add(cand)
                self.library.audit_counters["accepted"] += 1
                self.library.audit_counters["accepted_from_pending"] += 1
                diag["accepted_from_pending"] += 1
                diag["accepted_total"] += 1

        self.library.pending_validation_pool = remaining

    def _propose_from_batch(
        self,
        batch_records: Sequence[RevealedDraftRecord],
        batch_idx: int,
        diag: dict[str, Any],
    ) -> None:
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
                if match_trigger(
                    s.trigger,
                    r.text,
                    custom_matcher=self.trigger_matcher,
                    synonym_table=self.synonym_table,
                )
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
            + "\n\n请基于上述残差提出 1~3 条结构化差分技能提案 JSON"
            "（trigger.clauses 每条须为 2~8 字原子化临床表现且逐字摘自来源病例原文 x，超过 10 字将被拒收）。"
        )

        res, proposal_retried, proposal_truncated = self._chat_json_compact_retry(
            [
                {"role": "system", "content": _DIFFSKILL_PROPOSE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_propose",
            sample_id=f"{self.name}:prop:s{self.steps_seen}",
            temperature=0.0,
            max_tokens=self.propose_max_tokens,
            compact_hint=(
                "精简重试：只输出完整 JSON；最多1条提案、最多2条短 trigger clauses、最多2个核心 ops，"
                "保留 source_case_id、action、rationale、ops 与每条操作理由，禁止代码围栏或额外文字。"
            ),
        )
        diag["proposal_retried"] += proposal_retried
        diag["proposal_truncated"] += proposal_truncated
        for key, value in (("proposal_retried", proposal_retried), ("proposal_truncated", proposal_truncated)):
            self.library.audit_counters[key] = self.library.audit_counters.get(key, 0) + int(value)
        if not res.ok or not isinstance(res.data, dict):
            diag["proposal_failed"] += 1
            self.library.audit_counters["proposal_failed"] = self.library.audit_counters.get("proposal_failed", 0) + 1
            return
        raw_proposals = res.data.get("proposals")
        if not isinstance(raw_proposals, list):
            diag["proposal_failed"] += 1
            self.library.audit_counters["proposal_failed"] = self.library.audit_counters.get("proposal_failed", 0) + 1
            return

        batch_case_ids = [r.case_id for r in batch_records]
        batch_by_id = {r.case_id: r for r in batch_records}
        for prop in raw_proposals[:4]:
            if not isinstance(prop, Mapping):
                continue
            audit_entry: dict[str, Any] = {"proposal": copy.deepcopy(dict(prop)), "status": "rejected", "reason": ""}
            diag["proposal_audit"].append(audit_entry)
            self.library.audit_counters["proposed"] += 1
            diag["proposals_total"] += 1
            action = str(prop.get("action", "CREATE")).strip().upper()
            target_id = str(prop.get("target_skill_id", "") or "").strip()
            src_cid = str(prop.get("source_case_id", "") or "").strip()

            try:
                trigger = SkillTrigger.from_dict(prop.get("trigger") or {})
            except ValueError:
                audit_entry["reason"] = "malformed"
                self.library.audit_counters["rejected_malformed"] += 1
                diag["rejected_malformed"] += 1
                continue

            max_clauses = 3 if trigger.logic == "all_of" else 4
            if len(trigger.clauses) > max_clauses:
                audit_entry["reason"] = "too_many_clauses"
                self._record_clause_count_rejection(diag)
                continue

            ops = self._parse_ops_from_raw(prop.get("ops"))
            if not ops:
                audit_entry["reason"] = "malformed"
                self.library.audit_counters["rejected_malformed"] += 1
                diag["rejected_malformed"] += 1
                continue

            # Hard atomic length (2..10 chars) + verbatim source-text grounding gate
            grounded, resolved_cid, ground_reason = self._check_proposal_grounding(
                trigger, src_cid, batch_by_id, batch_records
            )
            if not grounded:
                audit_entry["reason"] = ground_reason
                self._record_grounding_rejection(ground_reason, diag)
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

            # Immutable provenance: REFINE unions old source_batch_case_ids with current batch_case_ids
            # to strictly prevent double-overfitting on the batch that triggered the refinement!
            if existing_skill is not None:
                excl_batch_ids = list(dict.fromkeys(list(existing_skill.source_batch_case_ids) + batch_case_ids))
                src_case_ids = list(
                    dict.fromkeys(list(existing_skill.source_case_ids) + ([resolved_cid] if resolved_cid else []))
                )
                src_batch_id = existing_skill.source_batch_id if existing_skill.source_batch_id > 0 else batch_idx
            else:
                excl_batch_ids = list(batch_case_ids)
                src_case_ids = [resolved_cid] if resolved_cid else []
                src_batch_id = batch_idx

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
                source_batch_id=src_batch_id,
                source_batch_case_ids=excl_batch_ids,
                source_case_ids=src_case_ids,
                created_batch_id=batch_idx,
                pending_target_skill_id=existing_skill.skill_id if existing_skill is not None else "",
            )

            # Strictly OUT-OF-SAMPLE verification (excludes cand.source_batch_case_ids)
            prior_pruned = cand.stats.pruned_ops_count
            accepted, stats, case_deltas = verify_skill_candidate(
                cand,
                self.revealed_records,
                config=self.verifier_config,
                ignore_trigger=self.ignore_trigger,
                trigger_matcher=self.trigger_matcher,
                synonym_table=self.synonym_table,
                exclude_case_ids=cand.source_batch_case_ids,
                step=self.steps_seen,
                prune_ops=not self.skip_verification,
            )
            cand.stats = stats
            diag["pruned_ops_count"] += max(0, stats.pruned_ops_count - prior_pruned)
            audit_entry["pruned_ops_count"] = max(0, stats.pruned_ops_count - prior_pruned)
            audit_entry["verified_ops"] = [op.to_dict() for op in cand.ops]
            audit_entry["oos_support"] = stats.support
            audit_entry["net_noncore_f1_gain"] = stats.net_noncore_f1_gain

            # Enrich prototypes up to 3 using highest-gain OOS covered revealed cases
            if len(cand.prototypes) < 3 and case_deltas:
                for rec, _ in sorted(case_deltas, key=lambda x: (-x[1], x[0].case_id)):
                    if rec.case_id not in cand.prototypes:
                        cand.prototypes.append(rec.case_id)
                    if len(cand.prototypes) >= 3:
                        break

            if self.skip_verification:
                audit_entry["status"] = "accepted"
                audit_entry["reason"] = "skip_verification"
                cand.pending_target_skill_id = ""
                if existing_skill is not None:
                    idx = next(i for i, s in enumerate(self.library.skills) if s.skill_id == existing_skill.skill_id)
                    self.library.skills[idx] = cand
                else:
                    self.library.add(cand)
                self.library.audit_counters["accepted"] += 1
                self.library.audit_counters["accepted_new"] += 1
                diag["accepted_new"] += 1
                diag["accepted_total"] += 1
                continue

            # Cold-start or insufficient OOS support -> defer to pending_validation_pool!
            if stats.support < self.verifier_config.min_support:
                audit_entry["status"] = "pending"
                audit_entry["reason"] = "low_support"
                self._enqueue_pending_candidate(cand, diag)
                continue

            if not accepted:
                audit_entry["reason"] = stats.reject_reason or "wilson_threshold"
                self._record_verifier_rejection(stats.reject_reason or "wilson_threshold", diag)
                continue

            if existing_skill is not None:
                if cand.stats.utility_score > existing_skill.stats.utility_score + 1e-12:
                    audit_entry["status"] = "accepted"
                    audit_entry["reason"] = "accepted_refine"
                    cand.pending_target_skill_id = ""
                    idx = next(i for i, s in enumerate(self.library.skills) if s.skill_id == existing_skill.skill_id)
                    self.library.skills[idx] = cand
                    self.library.audit_counters["accepted"] += 1
                    self.library.audit_counters["accepted_new"] += 1
                    diag["accepted_new"] += 1
                    diag["accepted_total"] += 1
                else:
                    audit_entry["reason"] = "nonpositive_gain"
                    self._record_verifier_rejection("nonpositive_gain", diag)
            else:
                audit_entry["status"] = "accepted"
                audit_entry["reason"] = "accepted_new"
                cand.pending_target_skill_id = ""
                self.library.add(cand)
                self.library.audit_counters["accepted"] += 1
                self.library.audit_counters["accepted_new"] += 1
                diag["accepted_new"] += 1
                diag["accepted_total"] += 1

    # ------------------------------------------------------------------
    # Library Maintenance: Strictly Out-of-Sample Re-verify, Merge, Split, Prune
    # ------------------------------------------------------------------

    def _reverify_all(
        self, diag: dict[str, Any] | None = None
    ) -> dict[str, list[tuple[RevealedDraftRecord, float]]]:
        """Re-verify every active skill strictly OUT-OF-SAMPLE (excluding `sk.source_batch_case_ids`)."""
        deltas_by_id: dict[str, list[tuple[RevealedDraftRecord, float]]] = {}
        for sk in self.library.skills:
            prior_pruned = sk.stats.pruned_ops_count
            _, stats, cdeltas = verify_skill_candidate(
                sk,
                self.revealed_records,
                config=self.verifier_config,
                ignore_trigger=self.ignore_trigger,
                trigger_matcher=self.trigger_matcher,
                synonym_table=self.synonym_table,
                exclude_case_ids=sk.source_batch_case_ids,
                step=self.steps_seen,
                prune_ops=not self.skip_verification,
            )
            sk.stats = stats
            if diag is not None:
                diag["pruned_ops_count"] += max(0, stats.pruned_ops_count - prior_pruned)
            deltas_by_id[sk.skill_id] = cdeltas
        return deltas_by_id

    def _maintain_merge(self, diag: dict[str, Any] | None = None) -> int:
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
                # Merge s2 into s1: combine prototypes (<=3).
                # Only union source_batch_case_ids if we actually adopt s2's trigger clauses;
                # dropping a redundant duplicate s2 whose trigger is not adopted does NOT taint s1's OOS split!
                combined_protos = list(dict.fromkeys(s1.prototypes + s2.prototypes))[:3]
                s1.prototypes = combined_protos
                s1.source_case_ids = list(dict.fromkeys(s1.source_case_ids + s2.source_case_ids))
                if s1.trigger.clauses != s2.trigger.clauses:
                    cand_clauses = list(dict.fromkeys(s1.trigger.clauses + s2.trigger.clauses))
                    if s1.trigger.logic == "any_of" and s2.trigger.logic == "any_of":
                        merged_trig = SkillTrigger(logic="any_of", clauses=cand_clauses)
                    elif len(s1.trigger.clauses) == 1 and len(s2.trigger.clauses) == 1:
                        merged_trig = SkillTrigger(logic="any_of", clauses=cand_clauses)
                    else:
                        merged_trig = s1.trigger
                    if merged_trig.clauses != s1.trigger.clauses or merged_trig.logic != s1.trigger.logic:
                        union_excl = list(dict.fromkeys(s1.source_batch_case_ids + s2.source_batch_case_ids))
                        probe = copy.deepcopy(s1)
                        probe.trigger = merged_trig
                        probe.source_batch_case_ids = union_excl
                        prior_pruned = probe.stats.pruned_ops_count
                        _, m_stats, _ = verify_skill_candidate(
                            probe,
                            self.revealed_records,
                            config=self.verifier_config,
                            ignore_trigger=self.ignore_trigger,
                            trigger_matcher=self.trigger_matcher,
                            synonym_table=self.synonym_table,
                            exclude_case_ids=union_excl,
                            step=self.steps_seen,
                            prune_ops=not self.skip_verification,
                        )
                        if (
                            m_stats.support >= self.verifier_config.min_support
                            and bool(m_stats.op_stats)
                            and all(os.passed for os in m_stats.op_stats)
                            and m_stats.net_noncore_f1_gain > 1e-12
                            and m_stats.utility_score >= s1.stats.utility_score - 1e-12
                        ):
                            s1.trigger = merged_trig
                            s1.source_batch_case_ids = union_excl
                            s1.ops = probe.ops
                            s1.stats = m_stats
                            if diag is not None:
                                diag["pruned_ops_count"] += max(0, m_stats.pruned_ops_count - prior_pruned)
                s1.updated_step = self.steps_seen
                merged_ids.add(s2.skill_id)
                n_merged += 1

        if merged_ids:
            self.library.skills = [s for s in self.library.skills if s.skill_id not in merged_ids]
            self.library.audit_counters["merged"] += n_merged
            self._reverify_all(diag)
        return n_merged

    def _maintain_split_refine(
        self,
        deltas_by_id: Mapping[str, list[tuple[RevealedDraftRecord, float]]],
        diag: dict[str, Any] | None = None,
    ) -> int:
        """Contrastive trigger refinement on strictly OOS positive vs negative/zero cases."""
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
                f"当前样本外统计：oos_support={sk.stats.support}, precision={sk.stats.trigger_precision:.2f}, "
                f"net_noncore_f1_gain={sk.stats.net_noncore_f1_gain:+.4f}\n\n"
                f"【正例（应用技能后非核心 F1 提升）】\n{pos_blocks}\n\n"
                f"【反例（应用技能后无提升或下降）】\n{neg_blocks}\n\n"
                "请对比正反例原文，提出细化后的新 trigger JSON（每条 clause 须为 2~8 字原子化临床表现且逐字来自正例病历原文）。"
            )
            res, refine_retried, refine_truncated = self._chat_json_compact_retry(
                [
                    {"role": "system", "content": _DIFFSKILL_CONTRASTIVE_REFINE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                task=f"{self.name}_contrastive_refine",
                sample_id=f"{self.name}:refine:{sk.skill_id}:s{self.steps_seen}",
                temperature=0.0,
                max_tokens=1024,
                compact_hint=(
                    "精简重试：只输出完整 JSON；trigger 使用至多2条简短原文症状，保留 source_case_id 与 reason，"
                    "禁止代码围栏或 JSON 之外的文字。"
                ),
            )
            if diag is not None:
                diag["refine_retried"] += refine_retried
                diag["refine_truncated"] += refine_truncated
            self.library.audit_counters["refine_retried"] = (
                self.library.audit_counters.get("refine_retried", 0) + refine_retried
            )
            self.library.audit_counters["refine_truncated"] = (
                self.library.audit_counters.get("refine_truncated", 0) + refine_truncated
            )
            if not res.ok or not isinstance(res.data, dict):
                if diag is not None:
                    diag["refine_failed"] += 1
                continue
            try:
                new_trig = SkillTrigger.from_dict(res.data.get("trigger") or {})
            except ValueError:
                continue
            max_clauses = 3 if new_trig.logic == "all_of" else 4
            if len(new_trig.clauses) > max_clauses:
                self._record_clause_count_rejection(diag)
                continue
            src_cid = str(res.data.get("source_case_id", "") or "").strip()
            pos_by_id = {r.case_id: r for r in pos_cases}
            grounded, _, ground_reason = self._check_proposal_grounding(new_trig, src_cid, pos_by_id, pos_cases)
            if not grounded:
                self._record_grounding_rejection(ground_reason, None)
                continue

            probe = copy.deepcopy(sk)
            probe.trigger = new_trig
            prior_pruned = probe.stats.pruned_ops_count
            ok, new_stats, new_deltas = verify_skill_candidate(
                probe,
                self.revealed_records,
                config=self.verifier_config,
                ignore_trigger=False,
                trigger_matcher=self.trigger_matcher,
                synonym_table=self.synonym_table,
                exclude_case_ids=probe.source_batch_case_ids,
                step=self.steps_seen,
                prune_ops=not self.skip_verification,
            )
            if diag is not None:
                diag["pruned_ops_count"] += max(0, new_stats.pruned_ops_count - prior_pruned)
            if (self.skip_verification or ok) and (
                new_stats.net_noncore_f1_gain > sk.stats.net_noncore_f1_gain + 1e-12
            ):
                sk.trigger = new_trig
                sk.ops = probe.ops
                sk.stats = new_stats
                sk.updated_step = self.steps_seen
                sk.prototypes = [r.case_id for r, _ in sorted(new_deltas, key=lambda x: (-x[1], x[0].case_id))][:3]
                self.library.audit_counters["split_refined"] += 1
                refined_count += 1
        return refined_count

    def _maintain_prune(self) -> int:
        """Retire skills without positive strictly OOS gain or any surviving verified operations."""
        if self.skip_verification:
            return 0
        retired_n = 0
        for sk in list(self.library.skills):
            if (
                sk.stats.net_noncore_f1_gain <= 1e-12
                or sk.stats.reject_reason == "wilson_threshold"
                or not sk.ops
            ):
                reason = (
                    "no_oos_passing_ops"
                    if sk.stats.reject_reason == "wilson_threshold"
                    else f"non_positive_oos_gain({sk.stats.net_noncore_f1_gain:+.4f})"
                )
                self.library.retire(
                    sk,
                    reason=f"{reason}_at_step_{self.steps_seen}",
                )
                retired_n += 1
        return retired_n

    def run_maintenance(self, diag: dict[str, Any] | None = None) -> dict[str, int]:
        """Run full library maintenance strictly on OOS statistics: re-verify -> merge -> split -> prune."""
        deltas_by_id = self._reverify_all(diag)
        n_merged = self._maintain_merge(diag)
        if n_merged > 0:
            deltas_by_id = self._reverify_all(diag)
        n_refined = self._maintain_split_refine(deltas_by_id, diag)
        if n_refined > 0:
            self._reverify_all(diag)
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
            self.batch_count += 1
            batch_idx = self.batch_count
            diag: dict[str, Any] = {
                "batch_idx": batch_idx,
                "step": int(self.steps_seen),
                "proposals_total": 0,
                "proposals_deferred_to_pending": 0,
                "proposal_truncated": 0,
                "proposal_retried": 0,
                "proposal_failed": 0,
                "refine_truncated": 0,
                "refine_retried": 0,
                "refine_failed": 0,
                "rejected_clause_too_long": 0,
                "rejected_too_many_clauses": 0,
                "rejected_ungrounded": 0,
                "rejected_low_support": 0,
                "rejected_wilson_threshold": 0,
                "rejected_nonpositive_gain": 0,
                "rejected_malformed": 0,
                "accepted_new": 0,
                "accepted_from_pending": 0,
                "accepted_total": 0,
                "pruned_ops_count": 0,
                "proposal_audit": [],
                "pending_pool_size": 0,
                "active_skill_count": 0,
                "oos_support_distribution": _compute_support_distribution([]),
            }
            # 1. Re-verify pending pool FIRST strictly OOS on all revealed cases outside each candidate's source batch
            self._verify_pending_pool(batch_idx, diag)
            # 2. Propose new / refined candidates from current batch (verified strictly OOS)
            self._propose_from_batch(batch_recs, batch_idx, diag)
            # 3. Run OOS maintenance (re-verify, merge, contrastive split/refine, prune)
            self.run_maintenance(diag)
            # 4. Finalize per-batch diagnostic telemetry
            active_list = self.library.active_skills()
            diag["pending_pool_size"] = len(self.library.pending_validation_pool)
            diag["active_skill_count"] = len(active_list)
            diag["oos_support_distribution"] = _compute_support_distribution([s.stats.support for s in active_list])
            self.batch_diagnostics.append(diag)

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
            "propose_max_tokens": self.propose_max_tokens,
            "batch_count": int(self.batch_count),
            "verifier_config": self.verifier_config.to_dict(),
            "library": self.library.to_dict(),
            "revealed_records": [r.to_dict() for r in self.revealed_records],
            "pending_batch_ids": list(self._pending_batch_ids),
            "batch_diagnostics": copy.deepcopy(self.batch_diagnostics),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self.library = DiffSkillLibrary.from_dict(state.get("library") or {})
            self.revealed_records = [RevealedDraftRecord.from_dict(x) for x in (state.get("revealed_records") or [])]
            self._pending_batch_ids = [str(x) for x in (state.get("pending_batch_ids") or [])]
            self.batch_count = int(state.get("batch_count", len(state.get("batch_diagnostics") or [])))
            self.batch_diagnostics = copy.deepcopy(list(state.get("batch_diagnostics") or []))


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
