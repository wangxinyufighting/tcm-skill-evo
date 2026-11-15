"""病例库（只含已揭晓病例）、相似医案检索、先例类型与模糊度 u(x)。

揭晓前只用描述和病例库；当前病例自己永不在库里，练习时还可排除同描述病例（6.3 第 2 条）。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..decision import text_key
from ..stats import SeenStore
from .principle import Categories, cat_f1

U_DEFS = ("dispersion", "sim", "margin")


class Memory:
    def __init__(self, res, cats: Categories):
        self.res, self.cats = res, cats
        self.store = SeenStore(res)
        self.by_key: dict[str, list[str]] = defaultdict(list)

    def __len__(self):
        return self.store.n

    def __contains__(self, cid):
        return cid in self.store.pos

    def add(self, cases):
        cases = list(cases)
        bad = [c.cid for c in cases if c.split != "train"]
        if bad:   # 6.3-3：val / test 永不入库
            raise ValueError(f"只有训练病例可以入库：{bad[:3]}")
        new = [c for c in cases if c.cid not in self.store.pos]
        self.store.add(new)
        for c in new:
            self.by_key[text_key(c.desc)].append(c.cid)

    def neighbors(self, cases, k, exclude_same_text=False) -> list[list[dict]]:
        if not len(self) or k <= 0:
            return [[] for _ in cases]
        excl = [{c.cid} | (set(self.by_key.get(text_key(c.desc), ())) if exclude_same_text else set()) for c in cases]
        hits = self.store.neighbors_by_text([self.res.text(c) for c in cases], k, exclude=excl)
        return [[{"cid": cid, "sim": round(float(s), 4), "text": self.store.texts[self.store.pos[cid]],
                  "herbs": list(self.res.cases[cid].herbs)} for cid, s in row] for row in hits]

    def precedent(self, case, exclude_same_text=False) -> str:
        """unique：库里有同描述病例且处方全相同；ambiguous：同描述但处方不同；none：没有。"""
        if exclude_same_text:
            return "none"
        same = [c for c in self.by_key.get(text_key(case.desc), ()) if c != case.cid]
        if not same:
            return "none"
        return "unique" if len({frozenset(self.res.cases[c].herbs) for c in same}) == 1 else "ambiguous"


def ambiguity(neighbors: list[dict], cats: Categories, k=5) -> dict[str, float]:
    """几种事前模糊度（越大越模糊）：
    dispersion：前 k 医案治法构成两两 category F1 的加权平均，取 1 −；
    sim：1 − C1 相似度；margin：1 − (C1 − C2 相似度)。
    """
    top = neighbors[:k]
    if not top:
        return dict.fromkeys(U_DEFS, 1.0)
    s1 = top[0]["sim"]
    s2 = top[1]["sim"] if len(top) > 1 else 0.0
    if len(top) > 1:
        prof = np.stack([cats.vec(n["herbs"]) for n in top])
        w = np.array([max(n["sim"], 1e-6) for n in top])
        num = den = 0.0
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                num += w[i] * w[j] * float(cat_f1(prof[i], prof[j])[0])
                den += w[i] * w[j]
        disp = 1 - num / den
    else:
        disp = 1.0
    return {"dispersion": float(disp), "sim": float(1 - s1), "margin": float(1 - (s1 - s2))}
