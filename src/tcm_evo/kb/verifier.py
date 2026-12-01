from __future__ import annotations

from .store import TCMKnowledgeBase


class KnowledgeVerifier:
    def __init__(self, kb: TCMKnowledgeBase):
        self.kb = kb

    def score(self, herbs: list[str], text: str, evidence: dict | None = None) -> dict:
        evidence = self.kb.evidence(text) if evidence is None else evidence
        present = set(herbs)
        supported, covered = set(), set()
        for symptom, matches in evidence["direct"].items():
            overlap = present & set(matches)
            if overlap:
                supported |= overlap
                covered.add(symptom)
        precision = len(supported) / max(1, len(present))
        recall = len(covered) / max(1, len(evidence["symptoms"]))
        k_sym = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        path_herbs = {path[2] for path in evidence["paths"]}
        cat_counts: dict[str, int] = {}
        for h in path_herbs:
            for c in self.kb.categories.get(h, set()):
                cat_counts[c] = cat_counts.get(c, 0) + 1
        top_cats = {c for c, _ in sorted(cat_counts.items(), key=lambda x: (-x[1], x[0]))[:5]}
        kg_supported = set()
        kg_score = 0.0
        for h in present:
            if h in path_herbs:
                kg_supported.add(h)
                kg_score += 1.0
            elif self.kb.categories.get(h, set()) & top_cats:
                kg_supported.add(h)
                kg_score += 0.5
        k_kg = kg_score / max(1, len(present))
        available = [score for score, usable in ((k_sym, evidence["sym_available"]),
                                                (k_kg, evidence["kg_available"])) if usable]
        return {"k_sym": k_sym, "k_kg": k_kg,
                "raw": sum(available) / len(available) if available else 0.0,
                "available": bool(available), "supported": sorted(supported),
                "covered": sorted(covered), "kg_supported": sorted(kg_supported)}

    def contrast(self, text: str, gold: list[str], good: list[list[str]], bad: list[list[str]]) -> dict:
        good_union = set().union(*map(set, good))
        bad_union = set().union(*map(set, bad))
        herbs = sorted(good_union | bad_union | set(gold))
        return {"evidence": self.kb.evidence(text),
                "good_only": sorted(good_union - bad_union),
                "bad_only": sorted(bad_union - good_union),
                "missed_gold": [h for h in gold if h not in good_union | bad_union],
                "herbs": {h: {"categories": sorted(self.kb.categories.get(h, ())),
                               "description": self.kb.descriptions.get(h, "")[:160]}
                          for h in herbs},
                "bad_risks": [self.kb.safety.violations(p) for p in bad]}
