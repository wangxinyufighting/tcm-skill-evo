"""Faithful Bounded & Semantically Deduplicated ACE (ICLR 2026) for S2.

Subclasses legacy `ACEAgent` without modifying `src/rskill/methods/ace.py`,
upgrading deduplication from brittle surface bigram Jaccard>=0.85 (which had 0 triggers
in P1) to char 2-4 gram TF-IDF cosine semantic deduplication (>=0.65) plus bounded
utility-ranked pruning (`max_bullets=80`) so ACE stays compact, non-bloated, and strong.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import math
from typing import Any

from ..data import HerbNormalizer
from ..methods.ace import ACEAgent


def _char_ngrams(text: str) -> Counter[str]:
    clean = "".join(ch for ch in str(text or "") if not ch.isspace())
    counts: Counter[str] = Counter()
    n = len(clean)
    for k in (2, 3):
        for i in range(max(0, n - k + 1)):
            counts[clean[i : i + k]] += 1
    if not counts and clean:
        counts[clean] = 1
    return counts


class FaithfulBoundedACEAgent(ACEAgent):
    """Strong, non-bloating ACE with semantic TF-IDF deduplication and bounded utility pruning."""

    name = "faithful_ace"

    def __init__(
        self,
        llm_client,
        *,
        max_bullets: int = 80,
        semantic_dedup_cosine: float = 0.62,
        dedup_threshold: float = 0.72,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
    ) -> None:
        super().__init__(
            llm_client,
            max_bullets=None,
            dedup_threshold=dedup_threshold,
            normalizer=normalizer,
            temperature=temperature,
            max_herbs=max_herbs,
        )
        self._bounded_max_bullets: int | None = int(max_bullets) if max_bullets is not None else None
        self.semantic_dedup_cosine = float(semantic_dedup_cosine)

    def _tfidf_cosine_against_bullets(self, content: str) -> tuple[float, dict[str, Any] | None]:
        if not self.bullets:
            return 0.0, None
        docs = [_char_ngrams(str(b.get("content", ""))) for b in self.bullets]
        q_ng = _char_ngrams(content)
        df: Counter[str] = Counter()
        for d in docs:
            for tok in d:
                df[tok] += 1
        for tok in q_ng:
            df[tok] += 1
        n_docs = len(docs) + 1

        def vec_norm(cnt: Counter[str]) -> tuple[dict[str, float], float]:
            v = {t: c * (math.log((n_docs + 1.0) / (1.0 + df[t])) + 1.0) for t, c in cnt.items()}
            nm = math.sqrt(sum(val * val for val in v.values()))
            return v, max(nm, 1e-12)

        qv, qn = vec_norm(q_ng)
        best_sim = 0.0
        best_b: dict[str, Any] | None = None
        for b, d in zip(self.bullets, docs):
            dv, dn = vec_norm(d)
            dot = sum(qv[t] * dv[t] for t in qv if t in dv)
            sim = dot / (qn * dn)
            if sim > best_sim:
                best_sim = sim
                best_b = b
        return best_sim, best_b

    def _find_near_duplicate(self, content: str) -> dict[str, Any] | None:
        c = content.strip()
        if not c:
            return None
        for b in self.bullets:
            existing = str(b.get("content", "")).strip()
            if not existing:
                continue
            if c == existing:
                return b
            if self._bigram_jaccard(c, existing) >= self.dedup_threshold:
                return b
            if SequenceMatcher(None, c, existing).ratio() >= max(0.78, self.dedup_threshold):
                return b
        sim, best_b = self._tfidf_cosine_against_bullets(c)
        if best_b is not None and sim >= self.semantic_dedup_cosine:
            return best_b
        return None

    def _apply_delta_ops(self, ops: list[Any], fallback_tags: list[Any]) -> None:
        super()._apply_delta_ops(ops, fallback_tags)
        # Utility-ranked bounded retention (keeps most helpful, non-harmful, recent bullets)
        if self._bounded_max_bullets is not None and len(self.bullets) > self._bounded_max_bullets:
            self.bullets.sort(
                key=lambda b: (
                    -(int(b.get("helpful_count", 0)) - 2 * int(b.get("harmful_count", 0))),
                    -int(b.get("created_step", 0)),
                    str(b.get("id", "")),
                )
            )
            pruned = len(self.bullets) - self._bounded_max_bullets
            self.bullets = self.bullets[: self._bounded_max_bullets]
            self._op_counts["PRUNE"] = int(self._op_counts.get("PRUNE", 0)) + pruned
