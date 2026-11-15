"""治法构成（30 个功效类别上的权重，一味药属多类时平分）、类别集合，以及按类别组方的程序执行器。

治法标签由原方经 herb_category 确定性算出，只在揭晓后计算；揭晓前的输入只能是已揭晓病例的原方。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..foundation.judge import category_profile


class Categories:
    def __init__(self, res):
        self.res = res
        self.names = sorted({c for h in res.lexicon.labels for c in res.herb_info.categories(h)})
        self.index = {c: i for i, c in enumerate(self.names)}
        self._vec: dict[str, np.ndarray] = {}

    def vec(self, herbs) -> np.ndarray:
        v = np.zeros(len(self.names))
        for c, w in category_profile(herbs, self.res.herb_info.categories).items():
            v[self.index[c]] = w
        return v

    def herb_vec(self, herb) -> np.ndarray:
        if herb not in self._vec:
            self._vec[herb] = self.vec([herb])
        return self._vec[herb]

    def cat_set(self, v, min_weight=0.5) -> list[str]:
        """粗粒度类别集合：权重 ≥ min_weight 的类别，按权重降序。"""
        return [self.names[i] for i in np.argsort(-v) if v[i] >= min_weight]

    def hint(self, v, min_weight=0.25, level="counts") -> str:
        if level == "set":
            return "、".join(self.cat_set(v)) or "（无）"
        items = sorted(((w, c) for c, w in zip(self.names, v) if w >= min_weight), reverse=True)
        return "、".join(f"{c} {round(w * 2) / 2:g}" for w, c in items) or "（无）"


def cat_f1(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    """逐行治法级 F1：2·Σmin(p,g)/(Σp+Σg)；两者都空记 0。"""
    p, g = np.atleast_2d(np.clip(p, 0, None)), np.atleast_2d(g)
    den = p.sum(1) + g.sum(1)
    return np.where(den > 0, 2 * np.minimum(p, g).sum(1) / np.maximum(den, 1e-12), 0.0)


def half(v):
    """治法神谕提示的粒度：取整到 0.5，丢掉 < 0.25 的类别。"""
    return np.where(v >= 0.25, np.round(v * 2) / 2, 0.0)


def pool_scores(neighbors, k, global_freq=None, weight=1e-3) -> dict[str, float]:
    """前 k 个医案按相似度加权的用药频次；可用全库频次兜底（权重很小，只在医案里没有该类药时起作用）。"""
    score = defaultdict(float)
    for n in neighbors[:k]:
        for h in n["herbs"]:
            score[h] += max(n["sim"], 1e-6)
    if global_freq:
        top = max(global_freq.values())
        for h, f in global_freq.items():
            score[h] += weight * f / top
    return score


def compose(target: np.ndarray, score: dict, cats: Categories, size: int) -> list[str]:
    """按类别组方：每次取对剩余构成补得最多的药（同等时取频次高的），取满 size 味或补不动为止。"""
    residual = np.asarray(target, dtype=float).copy()
    vecs = {h: cats.herb_vec(h) for h in score}
    pool = {h: s for h, s in score.items() if float(np.minimum(residual, vecs[h]).sum()) > 1e-9}
    chosen = []
    while len(chosen) < size:
        best, best_key = None, None
        for h, s in pool.items():
            gain = float(np.minimum(residual, vecs[h]).sum())
            if gain > 1e-9 and (best_key is None or (round(gain, 6), s) > best_key):
                best, best_key = h, (round(gain, 6), s)
        if best is None:
            break
        chosen.append(best)
        del pool[best]
        residual = np.clip(residual - vecs[best], 0, None)
    return chosen


def cluster_types(profiles: np.ndarray, weights: np.ndarray, max_k=3, min_gain=0.05) -> list[list[int]]:
    """把医案按治法构成聚成至多 max_k 类（相似度 = category F1 的加权设施选址贪心，确定性）。

    返回各类的成员下标，按类内权重降序。新中心的覆盖增益（占总权重的比例）低于 min_gain 就停止。
    """
    n = len(profiles)
    if n == 0:
        return []
    sim = np.stack([cat_f1(np.tile(p, (n, 1)), profiles) for p in profiles])   # sim[i, j]
    w = weights / weights.sum()
    centers, cover = [], np.zeros(n)
    for _ in range(max_k):
        gains = [(np.maximum(cover, sim[c]) - cover) @ w for c in range(n)]
        c = int(np.argmax(gains))
        if centers and gains[c] < min_gain:
            break
        centers.append(c)
        cover = np.maximum(cover, sim[c])
    assign = np.argmax(sim[centers], 0)
    groups = [[j for j in range(n) if assign[j] == i] for i in range(len(centers))]
    groups = [g for g in groups if g]
    return sorted(groups, key=lambda g: -w[g].sum())


def type_prescription(members: list[dict], cats: Categories, global_freq) -> tuple[list[str], np.ndarray]:
    """一个分型的处方：目标构成 = 成员构成的相似度加权平均，味数 = 成员味数的加权平均，药从成员里取、全库兜底。"""
    w = np.array([max(m["sim"], 1e-6) for m in members])
    prof = np.stack([cats.vec(m["herbs"]) for m in members])
    target = (w[:, None] * prof).sum(0) / w.sum()
    size = max(1, round(float((w * [len(m["herbs"]) for m in members]).sum() / w.sum())))
    return compose(target, pool_scores(members, len(members), global_freq), cats, size), target
