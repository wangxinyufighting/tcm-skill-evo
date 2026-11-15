"""输出策略：每例给几个方（K(x)）、备选用哪个生成器。阈值在数据流或 val 上确定性拟合。

- adaptive：按模糊度 u 的两个阈值给 1 / 2 / 3 个方；
- uniform（平均分配）：按病例 ID 哈希确定性地分配，使平均方数等于预算；
- always：永远 K 个。
备选来源：有先例（unique / ambiguous）→ G1 先例；否则 → G2 分型，再用 G1 补足。
"""
from __future__ import annotations

import hashlib

import numpy as np


def unit_hash(*parts) -> float:
    """[0, 1) 的确定性哈希，用于抽样与平均分配。"""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def alternatives(precedent: str, g1: list[dict], g2: list[dict]) -> list[dict]:
    return (g1 + g2) if precedent in ("unique", "ambiguous") else (g2 + g1)


def k_uniform(cid, budget, k_max=3, seed=0) -> int:
    base = int(np.floor(budget))
    k = base + (unit_hash("uniform", seed, cid) < budget - base)
    return int(min(max(k, 1), k_max))


def k_adaptive(u: float, thresholds) -> int:
    t1, t2 = thresholds
    return 1 + int(u >= t1) + int(u >= t2)


def fit_thresholds(u, f1_at, budget, tol=0.05, grid=41):
    """在阈值网格上选 (t1 ≤ t2)，使平均方数在 budget ± tol 内且平均 F1@K 最高。

    u：每例模糊度；f1_at：n×3，第 k 列为给 k+1 个方时的 F1@K（事后量，只在拟合集上用）。
    预算内没有可行解时取平均方数最接近预算的一组。返回 (t1, t2, 平均方数, 平均 F1@K)。
    """
    u, f1_at = np.asarray(u, float), np.asarray(f1_at, float)
    qs = np.unique(np.concatenate([np.quantile(u, np.linspace(0, 1, grid)), [1e9]]))   # 1e9 = 永不触发（JSON 可存）
    best, near = None, None
    rows = np.arange(len(u))
    for i, t1 in enumerate(qs):
        for t2 in qs[i:]:
            k = 1 + (u >= t1) + (u >= t2)
            mk, f = float(k.mean()), float(f1_at[rows, k - 1].mean())
            if abs(mk - budget) <= tol and (best is None or f > best[3]):
                best = (float(t1), float(t2), mk, f)
            if near is None or abs(mk - budget) < abs(near[2] - budget) or (abs(mk - budget) == abs(near[2] - budget) and f > near[3]):
                near = (float(t1), float(t2), mk, f)
    return best or near
