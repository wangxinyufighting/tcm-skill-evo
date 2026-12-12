from __future__ import annotations

from collections import Counter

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

        # Monograph 功效/主治 semantic alignment (read-only herb_category + KG 功能/主治)
        mono_scores = evidence.get("mono_scores") or {}
        mono_scale = float(evidence.get("mono_scale", 0.0))
        if evidence.get("mono_available") and mono_scale > 0 and present:
            top_herbs = list(dict.fromkeys(herbs))[:8]
            vals = [min(1.0, mono_scores.get(h, 0.0) / mono_scale) for h in top_herbs]
            k_mono = sum(vals) / len(vals)
        else:
            k_mono = 0.0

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
                                                (k_mono, evidence.get("mono_available", False)),
                                                (k_kg, evidence["kg_available"])) if usable]
        return {"k_sym": k_sym, "k_mono": k_mono, "k_kg": k_kg,
                "raw": sum(available) / len(available) if available else 0.0,
                "available": bool(available), "supported": sorted(supported),
                "covered": sorted(covered), "kg_supported": sorted(kg_supported)}

    def _category_dist(self, herbs: set[str]) -> dict[str, int]:
        counts = Counter(c for h in herbs for c in self.kb.categories.get(h, ()))
        return dict(counts.most_common(6))

    def _nature_dist(self, herbs: set[str]) -> dict[str, int]:
        counts = Counter(n for h in herbs for n in self.kb.herb_nature.get(h, ()))
        return dict(counts.most_common(5))

    def contrast(self, text: str, gold: list[str], good: list[list[str]], bad: list[list[str]]) -> dict:
        good_union = set().union(*map(set, good)) if good else set()
        bad_union = set().union(*map(set, bad)) if bad else set()
        good_top5 = set().union(*(set(p[:5]) for p in good)) if good else set()
        bad_top5 = set().union(*(set(p[:5]) for p in bad)) if bad else set()
        gold_set = set(gold)
        herbs = sorted(good_union | bad_union | gold_set)
        ev = self.kb.evidence(text)
        compact_ev = {"symptoms": ev["symptoms"],
                      "direct_hits": {s: ev["direct"][s][:12] for s in ev["symptoms"] if ev["direct"].get(s)},
                      "paths": ev["paths"][:15]}
        return {"evidence": compact_ev,
                "good_only": sorted(good_union - bad_union),
                "bad_only": sorted(bad_union - good_union),
                "good_top5_gold_hits": sorted(good_top5 & gold_set),
                "bad_top5_false_positives": sorted(bad_top5 - gold_set),
                "missed_gold": [h for h in gold if h not in good_union | bad_union],
                "missed_gold_top5": [h for h in gold if h not in good_top5],
                "category_contrast": {"gold": self._category_dist(gold_set),
                                      "good": self._category_dist(good_top5 or good_union),
                                      "bad": self._category_dist(bad_top5 or bad_union)},
                "nature_contrast": {"gold": self._nature_dist(gold_set),
                                    "good": self._nature_dist(good_top5 or good_union),
                                    "bad": self._nature_dist(bad_top5 or bad_union)},
                "herbs": {h: self.kb.herb_profile(h) for h in herbs[:40]},
                "bad_risks": [self.kb.safety.violations(p) for p in bad]}
