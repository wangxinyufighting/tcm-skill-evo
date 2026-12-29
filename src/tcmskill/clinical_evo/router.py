from __future__ import annotations

import collections
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .partitions import CanonicalSymptomExtractor
from .schema import ClinicalSkillCard, EditOp, apply_edit_op


@dataclass(frozen=True)
class RouteResult:
    cid: str
    routed_card_ids: tuple[str, ...]
    top_score: float
    abstained: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cid": self.cid,
            "routed_card_ids": list(self.routed_card_ids),
            "top_score": round(float(self.top_score), 6),
            "abstained": bool(self.abstained),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RouteResult:
        return cls(
            cid=str(d["cid"]),
            routed_card_ids=tuple(str(x) for x in (d.get("routed_card_ids") or ())),
            top_score=float(d.get("top_score", 0.0)),
            abstained=bool(d.get("abstained", False)),
        )


class FrozenSkillRouter:
    """Content-independent deterministic router enforcing the Locality Theorem by construction.

    Hard Architectural Invariants:
      1. Routing depends ONLY on `(case_symptoms, case_department)` and each card's frozen `RoutingKey`
         — NEVER on `ClinicalBody` fields (`core_herbs`, `jiajian_rules`, `syndrome_name`, `evidence`, etc.).
      2. Multi-card ordering breaks ties strictly by frozen `(-score, card_id)`.
      3. Prompt rendering contains ZERO global mutable library metadata (no version, no card count N, no timestamps).
      4. Routing decisions are cached/persisted per `(cid, routing_fingerprint)` so content edits NEVER
         recompute routing or touch non-routed cases.
    """

    def __init__(
        self,
        cards: list[ClinicalSkillCard],
        *,
        symptom_extractor: CanonicalSymptomExtractor,
        abstain_threshold: float = 0.20,
        top_k: int = 3,
        cache_path: Path | None = None,
    ):
        self.cards: list[ClinicalSkillCard] = list(cards)
        self.by_id: dict[str, ClinicalSkillCard] = {c.card_id: c for c in self.cards}
        self.extractor = symptom_extractor
        self.abstain_threshold = float(abstain_threshold)
        self.top_k = int(top_k)
        self.cache_path = cache_path

        # IDF strictly over frozen RoutingKey canonical_symptoms (NEVER depends on ClinicalBody!)
        df: collections.Counter[str] = collections.Counter()
        for c in self.cards:
            for s in set(c.routing_key.canonical_symptoms):
                df[s] += 1
        n_cards = max(1, len(self.cards))
        self.idf: dict[str, float] = {
            s: math.log((n_cards + 1.0) / (cnt + 0.5)) + 1.0 for s, cnt in df.items()
        }
        self._routing_fingerprint = self._compute_routing_fingerprint()
        self._cache: dict[str, RouteResult] = {}
        if self.cache_path and self.cache_path.exists():
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if raw.get("routing_fingerprint") == self._routing_fingerprint:
                for cid, rd in (raw.get("routes") or {}).items():
                    self._cache[cid] = RouteResult.from_dict(rd)

    def _compute_routing_fingerprint(self) -> str:
        """Hash ONLY frozen RoutingKeys + threshold + top_k (strictly invariant under content edits!)."""
        spec = {
            "abstain_threshold": self.abstain_threshold,
            "top_k": self.top_k,
            "keys": sorted(
                (c.routing_key.card_id, c.routing_key.department, c.routing_key.canonical_symptoms, c.routing_key.routing_version)
                for c in self.cards
            ),
        }
        blob = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:20]

    @property
    def routing_fingerprint(self) -> str:
        return self._routing_fingerprint

    def _score_key(self, case_syms: set[str], case_dept: str | None, rk_syms: tuple[str, ...], rk_dept: str) -> float:
        if case_dept and rk_dept and case_dept != "全科" and rk_dept != "全科" and case_dept != rk_dept:
            return 0.0
        if not case_syms or not rk_syms:
            return 0.0
        rset = set(rk_syms)
        inter = case_syms & rset
        if not inter:
            return 0.0
        num = sum(self.idf.get(s, 1.0) ** 2 for s in inter)
        denom_q = math.sqrt(sum(self.idf.get(s, 1.0) ** 2 for s in case_syms)) or 1.0
        denom_k = math.sqrt(sum(self.idf.get(s, 1.0) ** 2 for s in rset)) or 1.0
        # Exact IDF-weighted cosine similarity strictly over frozen canonical symptom signatures
        return float(num / (denom_q * denom_k))

    def route(
        self,
        cid: str,
        text: str,
        *,
        given_symptoms: list[str] | None = None,
        department: str | None = None,
    ) -> RouteResult:
        if cid in self._cache:
            return self._cache[cid]
        case_syms = set(self.extractor.extract(text, given_symptoms))
        scored: list[tuple[float, str]] = []
        for c in self.cards:
            sc = self._score_key(case_syms, department, c.routing_key.canonical_symptoms, c.routing_key.department)
            if sc > 0.0:
                scored.append((sc, c.routing_key.card_id))
        # Deterministic ordering strictly by frozen (-score, card_id)
        scored.sort(key=lambda x: (-round(x[0], 10), x[1]))
        top_sc = scored[0][0] if scored else 0.0
        if not scored or top_sc < self.abstain_threshold:
            res = RouteResult(cid=cid, routed_card_ids=(), top_score=top_sc, abstained=True)
        else:
            picked = tuple(cid_k for sc_k, cid_k in scored[: self.top_k] if sc_k >= self.abstain_threshold * 0.65)
            res = RouteResult(cid=cid, routed_card_ids=picked, top_score=top_sc, abstained=False)
        self._cache[cid] = res
        return res

    def save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "routing_fingerprint": self._routing_fingerprint,
            "routes": {cid: rr.to_dict() for cid, rr in sorted(self._cache.items())},
        }
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.cache_path)

    def render_user_prompt(self, case_text: str, route_res: RouteResult) -> str:
        """Render deterministic JSON prompt payload with ZERO global library state."""
        if route_res.abstained or not route_res.routed_card_ids:
            payload: dict[str, Any] = {"case_text": case_text, "skill_cards": []}
        else:
            # Preserve strictly frozen routing order
            cards_payload = [
                self.by_id[cid_k].to_prompt_dict()
                for cid_k in route_res.routed_card_ids
                if cid_k in self.by_id
            ]
            payload = {"case_text": case_text, "skill_cards": cards_payload}
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def prompt_sha256(self, case_text: str, route_res: RouteResult) -> str:
        return hashlib.sha256(self.render_user_prompt(case_text, route_res).encode("utf-8")).hexdigest()


def verify_content_edit_locality(
    cards_before: list[ClinicalSkillCard],
    op: EditOp,
    cases: list[dict[str, Any]],
    *,
    symptom_extractor: CanonicalSymptomExtractor,
    abstain_threshold: float = 0.20,
    top_k: int = 3,
) -> dict[str, Any]:
    """Programmatically audit exact prompt byte-identity before vs after an EditOp.

    For any CONTENT_OP on card `c`:
      - `routing_fingerprint_unchanged` MUST be True.
      - `non_routed_prompt_byte_identical_rate` MUST be 1.0000 (Locality Theorem).
    For any STRUCTURAL_OP:
      - Explicitly measures routing boundary shift rate and non-target prompt drift rate.
    """
    cards_after = apply_edit_op(cards_before, op)
    r_before = FrozenSkillRouter(
        cards_before, symptom_extractor=symptom_extractor, abstain_threshold=abstain_threshold, top_k=top_k
    )
    r_after = FrozenSkillRouter(
        cards_after, symptom_extractor=symptom_extractor, abstain_threshold=abstain_threshold, top_k=top_k
    )

    routed_to_target = 0
    non_routed_total = 0
    non_routed_identical = 0
    routing_changed_cases = 0

    for rec in cases:
        cid = str(rec["cid"])
        text = str(rec["desc"])
        dept = rec.get("department")
        syms = rec.get("symptoms")
        rb = r_before.route(cid, text, given_symptoms=syms, department=dept)
        ra = r_after.route(cid, text, given_symptoms=syms, department=dept)
        if rb.routed_card_ids != ra.routed_card_ids:
            routing_changed_cases += 1
        hb = r_before.prompt_sha256(text, rb)
        ha = r_after.prompt_sha256(text, ra)
        if op.target_card_id in rb.routed_card_ids or op.target_card_id in ra.routed_card_ids:
            routed_to_target += 1
        else:
            non_routed_total += 1
            if hb == ha:
                non_routed_identical += 1

    return {
        "op_id": op.op_id,
        "op_type": op.op_type,
        "edit_class": "content" if op.is_content_edit else "structural",
        "target_card_id": op.target_card_id,
        "routing_fingerprint_unchanged": r_before.routing_fingerprint == r_after.routing_fingerprint,
        "n_cases": len(cases),
        "routed_to_target": routed_to_target,
        "non_routed_total": non_routed_total,
        "non_routed_prompt_byte_identical_rate": round(non_routed_identical / max(1, non_routed_total), 6),
        "routing_boundary_shift_rate": round(routing_changed_cases / max(1, len(cases)), 6),
    }
