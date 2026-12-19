"""Clustered bootstrap confidence intervals, paired tests, and Holm-Bonferroni correction."""
from __future__ import annotations

from collections import defaultdict
from typing import Mapping

import numpy as np


def cluster_bootstrap_ci(
    values_by_id: Mapping[str, float],
    group_by_id: Mapping[str, str],
    *,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Case-weighted cluster bootstrap CI resampling independent `text_key` clusters."""
    if not values_by_id:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n_cases": 0, "n_clusters": 0, "n_boot": n_boot, "seed": seed}
    by_g: dict[str, list[float]] = defaultdict(list)
    for cid in sorted(values_by_id):
        v = float(values_by_id[cid])
        if not np.isfinite(v):
            raise ValueError(f"Non-finite value for {cid}: {v}")
        by_g[str(group_by_id.get(cid, cid))].append(v)

    keys = sorted(by_g)
    sums = np.array([sum(by_g[g]) for g in keys], dtype=float)
    sizes = np.array([len(by_g[g]) for g in keys], dtype=float)
    obs = float(sums.sum() / sizes.sum())
    n_g = len(keys)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": obs,
        "ci95": [float(lo), float(hi)],
        "n_cases": len(values_by_id),
        "n_clusters": n_g,
        "n_boot": n_boot,
        "seed": seed,
    }


def cluster_paired_bootstrap(
    left_by_id: Mapping[str, float],
    right_by_id: Mapping[str, float],
    group_by_id: Mapping[str, str],
    *,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Two-sided cluster-resampled paired bootstrap test for mean(left - right)."""
    if not left_by_id or set(left_by_id.keys()) != set(right_by_id.keys()):
        raise ValueError("cluster_paired_bootstrap requires identical nonempty ID sets")
    by_g: dict[str, list[float]] = defaultdict(list)
    for cid in sorted(left_by_id):
        d = float(left_by_id[cid]) - float(right_by_id[cid])
        if not np.isfinite(d):
            raise ValueError(f"Non-finite delta for {cid}")
        by_g[str(group_by_id.get(cid, cid))].append(d)

    keys = sorted(by_g)
    sums = np.array([sum(by_g[g]) for g in keys], dtype=float)
    sizes = np.array([len(by_g[g]) for g in keys], dtype=float)
    obs = float(sums.sum() / sizes.sum())
    n_g = len(keys)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    # Centered bootstrap null distribution for two-sided p-value
    null_extreme = int(np.sum(np.abs(boot - obs) >= abs(obs) - 1e-15))
    p_val = float((null_extreme + 1) / (n_boot + 1))
    return {
        "diff": obs,
        "ci95": [float(lo), float(hi)],
        "p_value": min(1.0, p_val),
        "n_cases": len(left_by_id),
        "n_clusters": n_g,
        "n_boot": n_boot,
        "seed": seed,
    }


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER adjustment."""
    m = len(p_values)
    if m == 0:
        return {}
    order = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    out: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(order):
        adj = min(1.0, float(p) * (m - i))
        running_max = max(running_max, adj)
        out[k] = float(running_max)
    return out
