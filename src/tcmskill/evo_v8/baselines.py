from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from tcmskill.evo_v8.engine import StreamCase
from tcmskill.evo_v8.spec import DomainSpec, FrozenRoutingKey, SkillLibrary, SkillSOP


class SameNCaseRAG:
    """Strict prequential same-N Case-RAG retriever (zero self-retrieval & zero cluster leakage).

    Only revealed cases added via `add_revealed(case)` enter the index, ensuring exact same-N
    fairness against evolving Skill SOP libraries, ACE, GEPA, and HtT.
    """

    def __init__(self, *, analyzer: str = "char_wb", ngram_range: tuple[int, int] = (2, 4), max_features: int = 40000):
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.cases: list[StreamCase] = []
        self._seen_ids: set[str] = set()
        self._vec: TfidfVectorizer | None = None
        self._mat: Any = None
        self._dirty: bool = True
        self._lock = threading.Lock()

    def add_revealed(self, case: StreamCase) -> None:
        with self._lock:
            if case.case_id in self._seen_ids:
                raise ValueError(f"Duplicate revealed case_id={case.case_id!r} in SameNCaseRAG")
            self._seen_ids.add(case.case_id)
            self.cases.append(case)
            self._dirty = True

    def _rebuild(self) -> None:
        if not self.cases:
            self._vec = None
            self._mat = None
            self._dirty = False
            return
        vec = TfidfVectorizer(
            analyzer=self.analyzer,
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            sublinear_tf=True,
        )
        mat = vec.fit_transform([c.text for c in self.cases])
        self._vec = vec
        self._mat = mat
        self._dirty = False

    def retrieve(
        self,
        query_text: str,
        *,
        k: int = 5,
        exclude_case_id: str = "",
        exclude_cluster_id: str = "",
    ) -> list[tuple[StreamCase, float]]:
        with self._lock:
            if not self.cases:
                return []
            if self._dirty:
                self._rebuild()
            vec = self._vec
            mat = self._mat
            cases_snap = list(self.cases)
        assert vec is not None and mat is not None
        q = vec.transform([query_text])
        sims = (q @ mat.T).toarray().ravel()
        order = np.argsort(-sims)
        out: list[tuple[StreamCase, float]] = []
        for idx in order:
            c = cases_snap[int(idx)]
            if exclude_case_id and c.case_id == exclude_case_id:
                continue
            if exclude_cluster_id and c.cluster_id == exclude_cluster_id:
                continue
            out.append((c, float(sims[int(idx)])))
            if len(out) >= k:
                break
        return out


@dataclass
class ACEBullet:
    """One itemized bullet in a monolithic ACE-style Playbook (Zhang et al., ICLR 2026)."""

    bullet_id: str
    section: str
    content: str
    helpful: int = 0
    harmful: int = 0
    origin_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bullet_id": self.bullet_id,
            "section": self.section,
            "content": self.content,
            "helpful": self.helpful,
            "harmful": self.harmful,
            "origin_step": self.origin_step,
        }


@dataclass
class MonolithicACEPlaybook:
    """Faithful monolithic ACE Playbook container (incremental delta updates + helpful/harmful grow-and-refine).

    Used both as the primary ACE baseline (alongside official `ace-agent/ace` reproduction on FiNER)
    and for Ablation #1 (Monolithic vs Modular Skill SOP).
    """

    bullets: list[ACEBullet] = field(default_factory=list)
    _counter: int = 0

    def add_delta(self, section: str, content: str, *, step: int = 0, dedup_jaccard: float = 0.80) -> ACEBullet | None:
        norm_new = set(re.findall(r"\w+", content.lower()))
        for b in self.bullets:
            norm_old = set(re.findall(r"\w+", b.content.lower()))
            union = len(norm_new | norm_old)
            if union > 0 and (len(norm_new & norm_old) / union) >= dedup_jaccard:
                b.helpful += 1
                return None
        self._counter += 1
        bullet = ACEBullet(
            bullet_id=f"ace_{self._counter:04d}",
            section=section,
            content=content.strip(),
            origin_step=step,
        )
        self.bullets.append(bullet)
        return bullet

    def record_feedback(self, bullet_id: str, *, helpful: bool) -> None:
        for b in self.bullets:
            if b.bullet_id == bullet_id:
                if helpful:
                    b.helpful += 1
                else:
                    b.harmful += 1
                break

    def prune_harmful(self, *, min_harmful: int = 3, max_harm_ratio: float = 0.60) -> int:
        kept: list[ACEBullet] = []
        pruned = 0
        for b in self.bullets:
            tot = b.helpful + b.harmful
            if b.harmful >= min_harmful and tot > 0 and (b.harmful / tot) >= max_harm_ratio:
                pruned += 1
            else:
                kept.append(b)
        self.bullets = kept
        return pruned

    def render_prompt_text(self) -> str:
        """Render entire monolithic playbook into a single prompt context (exposes context bloat at M=100)."""
        return "\n".join(
            f"[{b.bullet_id} | {b.section} | +{b.helpful}/-{b.harmful}] {b.content}"
            for b in self.bullets
        )


@dataclass
class HtTRule:
    """One offline frequency+accuracy-filtered rule for the HtT baseline (Zhu et al., ICLR 2024)."""

    rule_id: str
    text: str
    n_correct: int = 0
    n_total: int = 0

    @property
    def accuracy(self) -> float:
        return (self.n_correct / self.n_total) if self.n_total > 0 else 0.0


class HtTRuleLibrary:
    """Faithful HtT (Hypotheses-to-Theories) frequency + accuracy rule library baseline."""

    def __init__(self, *, min_freq: int = 3, min_acc: float = 0.70):
        self.min_freq = int(min_freq)
        self.min_acc = float(min_acc)
        self.candidates: dict[str, HtTRule] = {}

    def record_rule_outcome(self, rule_text: str, *, correct: bool) -> None:
        key = rule_text.strip()
        if key not in self.candidates:
            self.candidates[key] = HtTRule(rule_id=f"htt_{len(self.candidates)+1:04d}", text=key)
        r = self.candidates[key]
        r.n_total += 1
        if correct:
            r.n_correct += 1

    def accepted_rules(self) -> list[HtTRule]:
        out = [r for r in self.candidates.values() if r.n_total >= self.min_freq and r.accuracy >= self.min_acc]
        out.sort(key=lambda r: (-r.accuracy, -r.n_total, r.rule_id))
        return out


def check_gepa_environment() -> dict[str, Any]:
    """Check whether `dspy` and `dspy.GEPA` are installed for opponent baseline runs."""
    try:
        import dspy  # type: ignore[import-not-found]

        has_gepa = hasattr(dspy, "GEPA")
        return {"dspy_installed": True, "dspy_version": getattr(dspy, "__version__", "?"), "has_gepa": has_gepa}
    except ImportError:
        return {
            "dspy_installed": False,
            "dspy_version": None,
            "has_gepa": False,
            "install_cmd": "python -m pip install -U dspy gepa datasets",
        }


def load_finer_benchmark(data_dir: Path | str = Path("data/external/FiNER")) -> dict[str, Any]:
    """Zero-truncation loader for FiNER-139 / official ACE FiNER JSONL files (US-GAAP XBRL taxonomy)."""
    d = Path(data_dir)
    if not d.exists():
        raise FileNotFoundError(
            f"FiNER directory {d} not found. Fetch `ace-agent/ace` or `nlpaueb/finer-139` before running FiNER."
        )
    train_path = d / "train.jsonl"
    val_path = d / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Expected {train_path} and {val_path} inside {d}.")
    tr_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    va_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    tags = sorted({str(r["label"]) for r in tr_rows + va_rows if r.get("label")})
    seed_lib = SkillLibrary(domain="finer")
    for tag in tags:
        sid = f"finer_{re.sub(r'[^a-zA-Z0-9]+', '_', tag).strip('_').lower()}"
        seed_lib.add_skill(
            SkillSOP(
                routing_key=FrozenRoutingKey(skill_id=sid, domain="finer", canonical_name=tag, group="us_gaap_xbrl"),
                seed_definition=f"US-GAAP XBRL accounting concept '{tag}': tag numeric financial spans reporting {tag}.",
                seed_source="US-GAAP XBRL Official Taxonomy / FiNER-139 (ace-agent/ace)",
            )
        )
    spec = DomainSpec(
        domain="finer",
        spec_source="US-GAAP XBRL Official Taxonomy / FiNER-139 (ACE Home Turf)",
        composition_type="identity",
        invertibility="identity_trivial",
        custom_adapter_note="Verbatim official FiNER-139 / ace-agent/ace XBRL tagging task.",
        seed_library=seed_lib,
    )
    return {"spec": spec, "tags": tags, "train_rows": tr_rows, "val_rows": va_rows}
