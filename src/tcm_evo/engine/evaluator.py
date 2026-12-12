from __future__ import annotations

from ..eval.metrics import category_f1, f1, f1_at_k, ndcg, precision_at_k, recall_at_k, soft_f1
from ..kb.verifier import KnowledgeVerifier
from ..types import BucketResult, EvalResult, Prescription


class Evaluator:
    def __init__(self, cfg, kb):
        self.cfg, self.kb = cfg.evaluator, kb
        self.verifier = KnowledgeVerifier(kb)

    def score(self, prescription: Prescription, text: str, gold: list[str], evidence=None) -> EvalResult:
        if not gold:
            raise ValueError("empty gold prescription is not a scorable case")
        result = EvalResult(prescription.slot_id, ok=prescription.ok and bool(prescription.herbs))
        if not result.ok:
            result.failure_type = "Type-S"
            return result
        pred = prescription.herbs
        result.f1, result.ndcg5 = f1(pred, gold), ndcg(pred, gold)
        result.soft_f1 = soft_f1(pred, gold, self.kb.categories)
        result.cat_f1 = category_f1(pred, gold, self.kb.categories)
        result.p5 = precision_at_k(pred, gold, 5)
        result.r5 = recall_at_k(pred, gold, 5)
        result.f1_5 = f1_at_k(pred, gold, 5)
        result.p10 = precision_at_k(pred, gold, 10)
        result.r10 = recall_at_k(pred, gold, 10)
        base_gold = sum(w * score for w, score in zip(self.cfg.gold_weights,
                        (result.f1, result.ndcg5, result.soft_f1, result.cat_f1)))
        top5_w = float(getattr(self.cfg, "top5_weight", 0.0))
        if top5_w > 0.0:
            s_top5 = 0.45 * result.p5 + 0.55 * result.r5
            result.s_gold = (1.0 - top5_w) * base_gold + top5_w * s_top5
        else:
            result.s_gold = base_gold
        evidence = self.kb.evidence(text) if evidence is None else evidence
        pk = self.verifier.score(pred, text, evidence)
        gk = self.verifier.score(gold, text, evidence)
        result.k_sym, result.k_mono, result.k_kg, result.k_raw = pk["k_sym"], pk["k_mono"], pk["k_kg"], pk["raw"]
        result.kb_norm = min(1.0, pk["raw"] / max(gk["raw"], self.cfg.kb_tau)) if self.cfg.gold_calibration else pk["raw"]
        result.kb_weight = self.cfg.kb_weight if pk["available"] else 0.0
        risk = set(self.kb.safety.violations(pred))
        gold_risk = set(self.kb.safety.violations(gold))
        result.risk, result.new_risk = len(risk), len(risk - gold_risk)
        length_penalty = max(0.0, abs(len(set(pred)) - len(set(gold))) / len(set(gold)) - 0.6)
        bloat = max(0, len(set(pred)) - max(12, len(set(gold)) + 4)) * 0.015 if top5_w > 0.0 else 0.0
        result.penalty = (self.cfg.risk_penalty * max(0, len(risk) - len(gold_risk))
                          + self.cfg.length_penalty * length_penalty + bloat)
        result.utility = max(0.0, min(1.0, (1 - result.kb_weight) * result.s_gold
                                     + result.kb_weight * result.kb_norm - result.penalty))
        return result

    def bucket(self, prescriptions: list[Prescription], text: str, gold: list[str],
               seen_references: list[list[str]] = ()) -> BucketResult:
        if len({p.slot_id for p in prescriptions}) != len(prescriptions):
            raise ValueError("duplicate rollout slot IDs")
        evidence = self.kb.evidence(text)
        scores = {p.slot_id: self.score(p, text, gold, evidence) for p in prescriptions}
        result = BucketResult(scores=scores)
        best = max((score.utility for score in scores.values()), default=0.0)
        for prescription in prescriptions:
            score = scores[prescription.slot_id]
            recovered = score.cat_f1 >= 0.60 and score.kb_norm >= 0.80
            if score.ok and not score.new_risk and best - score.utility <= self.cfg.good_margin + 1e-12 and (score.f1 > 0 or recovered):
                result.good.append(prescription.slot_id)
        good_sets = [set(p.herbs) for p in prescriptions if p.slot_id in result.good]
        top5_w = float(getattr(self.cfg, "top5_weight", 0.0))
        for prescription in prescriptions:
            slot, score = prescription.slot_id, scores[prescription.slot_id]
            if slot in result.good:
                continue
            # Invalid and newly unsafe prescriptions can never escape through the shield/noise rules.
            if not score.ok or score.new_risk:
                result.bad.append(slot)
                score.failure_type = "Type-S"
                continue
            if self.cfg.multiref_shield:
                alternatives = [self.score(prescription, text, ref, evidence) for ref in seen_references]
                score.alternative_utility = max((s.utility for s in alternatives if s.ok and not s.new_risk), default=0.0)
                if alternatives and score.alternative_utility >= self.cfg.multiref_thr:
                    result.alternative.append(slot)
                    continue
            if self.cfg.noise_max_diff > 0 and (
                any(len(set(prescription.herbs) ^ good) <= self.cfg.noise_max_diff for good in good_sets)
                or best - score.utility < self.cfg.bad_gap - 1e-12
            ):
                result.noise.append(slot)
                continue
            result.bad.append(slot)
            if score.cat_f1 < 0.4:
                score.failure_type = "Type-A"
            elif top5_w > 0.0 and score.f1 > 0 and score.p5 < 0.25:
                score.failure_type = "Type-R"
            elif score.ndcg5 < 0.3:
                score.failure_type = "Type-B"
            elif (evidence["sym_available"] or evidence["kg_available"]) and score.kb_norm < 0.5:
                score.failure_type = "Type-K"
            else:
                score.failure_type = "Type-B"
        return result
