from __future__ import annotations

from ..data.dataset import text_similarity
from ..eval.metrics import f1
from ..skill.validator import contains_case_copy

METHODS = {"kd_cse", "s0", "case_rag", "copy_top3", "resample", "reflexion", "expel", "naive_contrastive"}


def validate_method(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"unknown method {method}; choose from {sorted(METHODS)}")


def consensus_order(prescriptions) -> list[str]:
    valid = [p for p in prescriptions if p.ok and p.herbs]
    scores = {p.slot_id: sum(f1(p.herbs, q.herbs) for q in valid) / max(1, len(valid)) for p in valid}
    return [p.slot_id for p in sorted(valid, key=lambda p: (-scores[p.slot_id], p.slot_id))]


class BaselineMemory:
    """Task-adapted Reflexion/ExpeL/naive-contrastive controls, not official reproductions."""

    def __init__(self, rules: list[dict] = ()):
        self.rules = [dict(rule) for rule in rules]

    def retrieve(self, case, method: str) -> list[str]:
        if method not in {"reflexion", "expel", "naive_contrastive"}:
            return []
        rows = [r for r in self.rules if r["cid"] != case.cid]
        if method == "reflexion":
            return [r["rule"] for r in rows[-5:]]
        ranked = sorted(rows, key=lambda r: (-text_similarity(case.text, r["text"]), r["cid"]))
        return [r["rule"] for r in ranked[:8]]

    def update(self, case, gold, prescriptions, llm, method: str) -> dict:
        from ..engine.prompts import REFLECT, messages

        if case.split != "train":
            raise ValueError("baseline reflection is train-only")
        if method not in {"reflexion", "expel", "naive_contrastive"}:
            return {"status": "frozen_baseline"}
        valid = [p for p in prescriptions if p.ok]
        if not valid:
            return {"status": "no_valid_trajectory"}
        ranked = sorted(valid, key=lambda p: (-f1(p.herbs, gold), p.slot_id))
        if method == "reflexion" and f1(ranked[0].herbs, gold) >= 0.8:
            return {"status": "success_no_reflection"}
        if method == "naive_contrastive" and f1(ranked[0].herbs, gold) - f1(ranked[-1].herbs, gold) < 0.06:
            return {"status": "no_f1_contrast"}
        payload = {"mode": method, "case": case.public(), "gold": gold,
                   "good": ranked[0].to_dict(), "bad": ranked[-1].to_dict(),
                   "previous_rules": self.retrieve(case, method)}
        if method == "expel":
            payload["experience_window"] = self.rules[-20:]
        result = llm.chat_json(messages(REFLECT, payload), sample_key=f"{case.cid}:{method}:reflect", task="reflect")
        rule = result.data.get("rule") if result.ok else None
        if not isinstance(rule, str) or not rule.strip() or len(rule) > 400 or contains_case_copy(rule):
            return {"status": "invalid_or_empty_rule"}
        if rule not in {r["rule"] for r in self.rules}:
            self.rules.append({"cid": case.cid, "text": case.text, "rule": rule})
        self.rules = self.rules[-200:]
        return {"status": "reflected"}
