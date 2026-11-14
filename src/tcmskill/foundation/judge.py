"""底座的评分：知识库退出生成和奖励，只保留功效类别。

- f1 / p / r：与原方逐药比较（主监督）；
- soft_f1：同功效类别的药给半分（最优匹配）；
- category_f1：治法级评分，把处方和原方各自看成功效类别分布（每味药 1 份权重平分到它的类别上），比较两个分布的重合。
三者都以原方为参照，方向与 F1 一致；不再使用药–症关系的"症状覆盖 / 有据用药"（它们与 F1 方向相反）。
"""
from __future__ import annotations

from collections import Counter

from ..knowledge_policy import optimal_soft_f1
from ..metrics import prf


def category_profile(herbs, categories) -> Counter:
    prof = Counter()
    for h in set(herbs):
        cats = categories(h)
        for c in cats:
            prof[c] += 1.0 / len(cats)
    return prof


def category_f1(pred, gold, categories):
    p, g = category_profile(pred, categories), category_profile(gold, categories)
    total = sum(p.values()) + sum(g.values())
    if not total:
        return None
    return 2 * sum(min(p[c], g[c]) for c in p) / total


class FoundationJudge:
    def __init__(self, res):
        self.res = res

    def scores(self, herbs, gold, ok=True) -> dict:
        p, r, f = prf(herbs, gold)
        valid = bool(ok and herbs)
        info = self.res.herb_info
        return {"f1": f if valid else 0.0, "p": p, "r": r, "len_pred": len(set(herbs)), "valid_output": int(valid),
                "soft_f1": optimal_soft_f1(herbs, gold, info.same_category) if valid else 0.0,
                "category_f1": (category_f1(herbs, gold, info.categories) or 0.0) if valid else 0.0,
                "risk_flags": len(self.res.incompat.violations(herbs))}


def preference_pairs(scores: list[dict], min_gap: float = 0.05) -> list[dict]:
    """只按 F1 差 ≥ min_gap 成对；不再有知识同分比较。"""
    return [{"better": i, "worse": j, "f1_delta": a["f1"] - b["f1"], "basis": "reference_f1"}
            for i, a in enumerate(scores) for j, b in enumerate(scores)
            if i != j and a["valid_output"] and a["f1"] - b["f1"] >= min_gap - 1e-12]
