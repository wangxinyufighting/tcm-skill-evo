from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment


def f1(pred: list[str], gold: list[str]) -> float:
    a, b = set(pred), set(gold)
    return 2 * len(a & b) / (len(a) + len(b)) if a or b else 0.0


def precision_at_k(pred: list[str], gold: list[str], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    top = list(dict.fromkeys(pred))[:k]
    return len(set(top) & set(gold)) / k


def recall_at_k(pred: list[str], gold: list[str], k: int = 5) -> float:
    target = set(gold)
    if k <= 0 or not target:
        return 0.0
    top = list(dict.fromkeys(pred))[:k]
    return len(set(top) & target) / len(target)


def f1_at_k(pred: list[str], gold: list[str], k: int = 5) -> float:
    p = precision_at_k(pred, gold, k)
    r = recall_at_k(pred, gold, k)
    return 2 * p * r / (p + r) if p + r else 0.0


def ndcg(pred: list[str], gold: list[str], k: int = 5) -> float:
    """Graded relevance from the reference's original order (an imperfect rank proxy)."""
    target = list(dict.fromkeys(gold))
    weights = {h: 1 / math.log2(i + 2) for i, h in enumerate(target)}
    ordered = list(dict.fromkeys(pred))[:k]
    dcg = sum(weights.get(h, 0) / math.log2(i + 2) for i, h in enumerate(ordered))
    ideal = sum(weights[h] / math.log2(i + 2) for i, h in enumerate(target[:k]))
    return dcg / ideal if ideal else 0.0


def soft_f1(pred: list[str], gold: list[str], categories: dict) -> float:
    a, b = list(dict.fromkeys(pred)), list(dict.fromkeys(gold))
    if not a or not b:
        return 0.0
    weights = np.array([[1.0 if x == y else 0.5 if categories.get(x, set()) & categories.get(y, set()) else 0.0
                         for y in b] for x in a])
    rows, cols = linear_sum_assignment(-weights)
    return float(2 * weights[rows, cols].sum() / (len(a) + len(b)))


def category_f1(pred: list[str], gold: list[str], categories: dict) -> float:
    a = set().union(*(categories.get(h, set()) for h in pred))
    b = set().union(*(categories.get(h, set()) for h in gold))
    return f1(list(a), list(b))


def set_f1(predictions: list[list[str]], gold: list[str], k: int = 3) -> float:
    return max((f1(pred, gold) for pred in predictions[:k]), default=0.0)


def multi_ref_f1(pred: list[str], references: list[list[str]]) -> float:
    return max((f1(pred, gold) for gold in references), default=0.0)


def diversity(predictions: list[list[str]], principles: list[str] = ()) -> dict:
    distances = [1 - len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
                 for a, b in combinations(predictions, 2)]
    counts = Counter(p for p in principles if p)
    total = sum(counts.values())
    entropy = -sum(n / total * math.log(n / total) for n in counts.values()) if total else 0.0
    return {"jaccard_distance": sum(distances) / len(distances) if distances else 0.0,
            "principle_entropy": entropy,
            "unique_prescriptions": len({tuple(sorted(set(p))) for p in predictions})}


def paired_bootstrap(left: dict[str, float], right: dict[str, float], *, samples: int = 2000,
                     seed: int = 42) -> dict:
    if not left or set(left) != set(right):
        raise ValueError("paired bootstrap requires identical nonempty case ID sets")
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    delta = np.array([left[key] - right[key] for key in sorted(left)], dtype=float)
    if not np.isfinite(delta).all():
        raise ValueError("bootstrap inputs must be finite")
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    null_extreme = 0
    observed = float(delta.mean())
    for index in range(samples):
        draw = delta[rng.integers(0, len(delta), len(delta))]
        means[index] = draw.mean()
        null_extreme += abs(float(draw.mean()) - observed) >= abs(observed) - 1e-15
    return {"n": len(delta), "mean_difference": observed,
            "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "p_value": (null_extreme + 1) / (samples + 1), "samples": samples, "seed": seed}
