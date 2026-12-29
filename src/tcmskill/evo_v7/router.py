from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RouteDecision:
    """Case-only routing decision using test-time neighbor coverage proxy `c_hat` and task-level `kappa_spec`."""

    track: str  # "skill" | "rag" | "abstain"
    c_hat: float
    top1_sim: float
    neighbor_agreement: float
    kappa_spec: float


def compute_coverage_proxy(
    neighbor_sims: list[float],
    neighbor_labels: list[Any],
    *,
    top_k: int = 5,
) -> tuple[float, float, float]:
    """Compute strictly test-time, gold-blind neighbor coverage proxy `c_hat(x) in [0, 1]`.

    Combines:
      - `top1_sim`: top-1 normalized similarity in `[0, 1]`
      - `neighbor_agreement`: label consistency among top-k retrieved training neighbors:
          * For single-label classification (e.g. TCM-SD, RareBench): similarity-weighted majority mass.
          * For multi-label sets (e.g. PTM herbs): mean pairwise Jaccard of top-k prescriptions.
      - `c_hat = sqrt(max(0, top1_sim) * max(0, neighbor_agreement))` (geometric mean).
    """
    sims = [max(0.0, float(s)) for s in neighbor_sims[:top_k]]
    labs = neighbor_labels[:top_k]
    if not sims or not labs:
        return 0.0, 0.0, 0.0
    top1 = min(1.0, sims[0])

    # Multi-label set agreement vs single-label majority consistency
    if isinstance(labs[0], (set, list, tuple)):
        sets = [set(x) for x in labs if x]
        if len(sets) < 2:
            agree = 1.0 if sets else 0.0
        else:
            jaccs = []
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    u = len(sets[i] | sets[j])
                    jaccs.append(len(sets[i] & sets[j]) / u if u > 0 else 0.0)
            agree = float(np.mean(jaccs)) if jaccs else 0.0
    else:
        w_by_lab: dict[Any, float] = collections.defaultdict(float)
        tot_w = 0.0
        for s, lb in zip(sims, labs):
            w = max(1e-3, s)
            w_by_lab[lb] += w
            tot_w += w
        agree = max(w_by_lab.values()) / max(1e-9, tot_w) if w_by_lab else 0.0

    c_hat = math.sqrt(max(0.0, top1) * max(0.0, min(1.0, agree)))
    return float(c_hat), float(top1), float(agree)


class TwoFactorInstanceRouter:
    """Instance-level router welding two-factor boundary diagnostics (`c_hat(x)`, `kappa_spec`)
    into an executable decision component (with train-CV threshold selection + Oracle Router reference)."""

    def __init__(
        self,
        *,
        tau_rag: float = 0.45,
        tau_abstain: float = 0.15,
    ):
        self.tau_rag = float(tau_rag)
        self.tau_abstain = float(tau_abstain)

    def route(
        self,
        *,
        neighbor_sims: list[float],
        neighbor_labels: list[Any],
        kappa_spec: float,
    ) -> RouteDecision:
        c_hat, top1, agree = compute_coverage_proxy(neighbor_sims, neighbor_labels)
        ks = float(kappa_spec)
        if ks >= 0.5:
            # External spec exists (MedCalc / TCM-SD): use RAG only when test-time neighbor coverage is strong
            track = "rag" if c_hat >= self.tau_rag else "skill"
        else:
            # No external authoritative spec (PTM): use lossless RAG when covered, abstain when uncovered
            track = "rag" if c_hat >= self.tau_abstain else "abstain"
        return RouteDecision(track=track, c_hat=c_hat, top1_sim=top1, neighbor_agreement=agree, kappa_spec=ks)

    @classmethod
    def calibrate_tau_oof(
        cls,
        c_hats: list[float],
        skill_scores: list[float],
        rag_scores: list[float],
        *,
        kappa_spec: float = 1.0,
        grid: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.01),
    ) -> tuple[float, dict[str, float]]:
        """Select `tau_rag` strictly on train/OOF data (never peeking at test!)."""
        best_tau = 0.50
        best_val = -1.0
        for tau in grid:
            vals = [r if ch >= tau else s for ch, s, r in zip(c_hats, skill_scores, rag_scores)]
            mean_v = float(np.mean(vals)) if vals else 0.0
            if mean_v > best_val + 1e-12:
                best_val = mean_v
                best_tau = float(tau)
        oracle_val = float(np.mean([max(s, r) for s, r in zip(skill_scores, rag_scores)])) if skill_scores else 0.0
        return best_tau, {
            "oof_routed_score": round(best_val, 4),
            "oof_skill_score": round(float(np.mean(skill_scores)) if skill_scores else 0.0, 4),
            "oof_rag_score": round(float(np.mean(rag_scores)) if rag_scores else 0.0, 4),
            "oof_oracle_router_upper_bound": round(oracle_val, 4),
            "selected_tau_rag": best_tau,
        }


def evaluate_router_with_oracle(
    c_hats: list[float],
    skill_scores: list[float],
    rag_scores: list[float],
    *,
    tau_rag: float,
) -> dict[str, float]:
    """Report Skill-only, RAG-only, Routed, and Oracle Router Upper Bound (mandated by AC review)."""
    routed = [r if ch >= tau_rag else s for ch, s, r in zip(c_hats, skill_scores, rag_scores)]
    oracle = [max(s, r) for s, r in zip(skill_scores, rag_scores)]
    rag_rate = float(np.mean([1.0 if ch >= tau_rag else 0.0 for ch in c_hats])) if c_hats else 0.0
    return {
        "skill_only": float(np.mean(skill_scores)) if skill_scores else 0.0,
        "rag_only": float(np.mean(rag_scores)) if rag_scores else 0.0,
        "routed": float(np.mean(routed)) if routed else 0.0,
        "oracle_upper_bound": float(np.mean(oracle)) if oracle else 0.0,
        "rag_route_rate": rag_rate,
        "skill_route_rate": 1.0 - rag_rate,
    }
