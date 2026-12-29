from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np

from tcmskill.clinical_evo import clustered_paired_bootstrap, holm_bonferroni
from .schema import PATCH_OPERATORS, SkillLibrary, TypedPatch


def bh_fdr_adjust(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values (preserving input order)."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q_raw = [0.0] * m
    prev = 1.0
    for rank_rev in range(m, 0, -1):
        idx = order[rank_rev - 1]
        val = min(prev, pvals[idx] * m / rank_rev)
        q_raw[idx] = min(1.0, max(0.0, val))
        prev = q_raw[idx]
    return q_raw


@dataclass
class GateVerdict:
    patch_id: str
    operator: str
    scope: str
    target_skill_id: str | None
    n_triggered: int
    n_clusters: int
    base_score: float
    patched_score: float
    mean_diff: float
    p_value_one_sided: float
    q_fdr: float
    accepted: bool
    underpowered: bool
    non_routed_byte_identical: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "operator": self.operator,
            "scope": self.scope,
            "target_skill_id": self.target_skill_id,
            "n_triggered": self.n_triggered,
            "n_clusters": self.n_clusters,
            "base_score": round(self.base_score, 4),
            "patched_score": round(self.patched_score, 4),
            "mean_diff": round(self.mean_diff, 4),
            "p_value_one_sided": round(self.p_value_one_sided, 4),
            "q_fdr": round(self.q_fdr, 4),
            "accepted": self.accepted,
            "underpowered": self.underpowered,
            "non_routed_byte_identical": self.non_routed_byte_identical,
            "reason": self.reason,
        }


class DomainExecutor(Protocol):
    """Minimal domain-specific interface; all evolution, gating, permuted-null, and locality logic
    lives strictly inside domain-agnostic `DisjointPatchGate` and `GatedPatchEvolver`."""

    domain: str

    def case_id(self, case: dict[str, Any]) -> str: ...
    def cluster_key(self, case: dict[str, Any]) -> str: ...
    def skill_id_for_case(self, case: dict[str, Any]) -> str: ...
    def evaluate_cases(self, cases: list[dict[str, Any]], library: SkillLibrary, *, tag: str) -> dict[str, float]: ...
    def permute_labels(self, cases: list[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]: ...


class DisjointPatchGate:
    """Domain-agnostic, power-checked, BH-FDR controlled patch verification gate.

    Enforces four hard invariants:
      1. Zero patient/cluster overlap between a patch's `trigger_case_ids` and `gate_cases` (raises ValueError).
      2. Minimum triggered gate sample size (`min_triggered`, default 20; flags `underpowered=True` otherwise).
      3. Paired cluster-bootstrap one-sided p-value + Benjamini-Hochberg FDR control (`q <= fdr_q`) AND
         minimum effect size (`min_delta`) — preventing small-sample winner's curse!
      4. Programmatic Frozen-Router Locality check: for every `task_specific` patch on skill S, asserts
         `library.prompt_sha256(other_skill)` is 100.00% byte-identical for ALL other skills!
    """

    def __init__(
        self,
        *,
        fdr_q: float = 0.10,
        min_delta: float = 0.02,
        min_triggered: int = 20,
        n_resamples: int = 4000,
        seed: int = 42,
    ):
        self.fdr_q = float(fdr_q)
        self.min_delta = float(min_delta)
        self.min_triggered = int(min_triggered)
        self.n_resamples = int(n_resamples)
        self.seed = int(seed)

    def verify_batch(
        self,
        candidates: list[TypedPatch],
        library: SkillLibrary,
        gate_cases: list[dict[str, Any]],
        executor: DomainExecutor,
        *,
        trigger_cluster_keys: set[str] | None = None,
        run_tag: str = "gate",
    ) -> tuple[list[TypedPatch], list[GateVerdict]]:
        if not candidates:
            return [], []

        gate_cids = {executor.case_id(c) for c in gate_cases}
        gate_clusters = {executor.cluster_key(c) for c in gate_cases}

        # Hard invariant 1: strict trigger-vs-gate isolation!
        if trigger_cluster_keys:
            leak_cl = trigger_cluster_keys & gate_clusters
            if leak_cl:
                raise ValueError(f"Gate leakage detected: {len(leak_cl)} shared cluster keys between reflect and gate!")
        for p in candidates:
            leak_id = set(p.trigger_case_ids) & gate_cids
            if leak_id:
                raise ValueError(f"Gate leakage on patch {p.patch_id}: {len(leak_id)} trigger_case_ids in gate_cases!")

        # Precompute baseline prompt hashes across all skills for locality audit
        base_hashes = {sid: library.prompt_sha256(sid) for sid in library.skills}

        # Evaluate baseline ONCE across all unique gate cases needed by this batch
        needed_cids: set[str] = set()
        per_patch_cases: list[list[dict[str, Any]]] = []
        for p in candidates:
            if p.scope == "universal":
                sub = list(gate_cases)
            else:
                sub = [c for c in gate_cases if executor.skill_id_for_case(c) == p.target_skill_id]
            per_patch_cases.append(sub)
            for c in sub:
                needed_cids.add(executor.case_id(c))

        needed_cases = [c for c in gate_cases if executor.case_id(c) in needed_cids]
        base_scores = executor.evaluate_cases(needed_cases, library, tag=f"{run_tag}:base")

        raw_stats: list[dict[str, Any]] = []
        pvals_one_sided: list[float] = []

        for idx, (patch, sub_cases) in enumerate(zip(candidates, per_patch_cases)):
            # Verify Frozen-Router Locality for task-specific patches
            cand_lib = library.clone()
            cand_lib.apply_patch(patch)
            byte_ok = True
            if patch.scope == "task_specific":
                for sid, h0 in base_hashes.items():
                    if sid != patch.target_skill_id and cand_lib.prompt_sha256(sid) != h0:
                        byte_ok = False
                        break

            n_trig = len(sub_cases)
            clusters_map = {executor.case_id(c): executor.cluster_key(c) for c in sub_cases}
            n_cl = len(set(clusters_map.values()))
            underpowered = n_trig < self.min_triggered

            if n_trig == 0 or not byte_ok:
                raw_stats.append({
                    "n_trig": n_trig, "n_cl": n_cl, "base": 0.0, "patched": 0.0, "diff": 0.0,
                    "p_one": 1.0, "underpowered": True, "byte_ok": byte_ok,
                    "early_reason": "locality_violation" if not byte_ok else "no_triggered_cases",
                })
                pvals_one_sided.append(1.0)
                continue

            patched_scores = executor.evaluate_cases(sub_cases, cand_lib, tag=f"{run_tag}:{patch.patch_id}")
            b_sub = {executor.case_id(c): base_scores[executor.case_id(c)] for c in sub_cases}
            p_sub = {executor.case_id(c): patched_scores[executor.case_id(c)] for c in sub_cases}
            boot = clustered_paired_bootstrap(
                p_sub, b_sub, clusters_map, n_resamples=self.n_resamples, seed=self.seed + idx
            )
            diff = float(boot["mean_diff"])
            p_two = float(boot["p_value"])
            # Convert two-sided paired bootstrap p to conservative one-sided p for H1: diff > 0
            p_one = (p_two / 2.0) if diff > 0.0 else (1.0 - p_two / 2.0)
            p_one = min(1.0, max(1e-4, p_one))
            raw_stats.append({
                "n_trig": n_trig,
                "n_cl": n_cl,
                "base": float(np.mean(list(b_sub.values()))),
                "patched": float(np.mean(list(p_sub.values()))),
                "diff": diff,
                "p_one": p_one,
                "underpowered": underpowered,
                "byte_ok": byte_ok,
                "early_reason": "",
            })
            pvals_one_sided.append(p_one)

        q_vals = bh_fdr_adjust(pvals_one_sided)
        accepted: list[TypedPatch] = []
        verdicts: list[GateVerdict] = []

        for patch, st, qv in zip(candidates, raw_stats, q_vals):
            if st["early_reason"]:
                ok, reason = False, st["early_reason"]
            elif st["underpowered"]:
                ok, reason = False, f"underpowered(n={st['n_trig']}<{self.min_triggered})"
            elif st["diff"] < self.min_delta:
                ok, reason = False, f"below_min_delta({st['diff']:+.4f}<{self.min_delta:+.4f})"
            elif qv > self.fdr_q:
                ok, reason = False, f"fdr_reject(q={qv:.4f}>{self.fdr_q:.2f})"
            else:
                ok, reason = True, "accepted_bh_fdr"

            v = GateVerdict(
                patch_id=patch.patch_id,
                operator=patch.operator,
                scope=patch.scope,
                target_skill_id=patch.target_skill_id,
                n_triggered=st["n_trig"],
                n_clusters=st["n_cl"],
                base_score=st["base"],
                patched_score=st["patched"],
                mean_diff=st["diff"],
                p_value_one_sided=st["p_one"],
                q_fdr=float(qv),
                accepted=ok,
                underpowered=st["underpowered"],
                non_routed_byte_identical=st["byte_ok"],
                reason=reason,
            )
            verdicts.append(v)
            if ok:
                patch.gate_stats = v.to_dict()
                accepted.append(patch)

        return accepted, verdicts


def apply_accepted_patches_sequentially(
    library: SkillLibrary,
    accepted: list[TypedPatch],
    gate_cases: list[dict[str, Any]],
    executor: DomainExecutor,
    *,
    run_tag: str = "seq_commit",
) -> tuple[SkillLibrary, list[dict[str, Any]]]:
    """Commit accepted patches in descending order of gate delta, checking incremental non-regression
    so two individually good patches cannot interfere destructively."""
    ranked = sorted(accepted, key=lambda p: (-float(p.gate_stats.get("mean_diff", 0.0)), p.patch_id))
    cur_lib = library.clone()
    cur_scores = executor.evaluate_cases(gate_cases, cur_lib, tag=f"{run_tag}:init")
    cur_mean = float(np.mean(list(cur_scores.values()))) if cur_scores else 0.0
    commit_log: list[dict[str, Any]] = []

    for p in ranked:
        trial_lib = cur_lib.clone()
        trial_lib.apply_patch(p)
        t_scores = executor.evaluate_cases(gate_cases, trial_lib, tag=f"{run_tag}:{p.patch_id}")
        t_mean = float(np.mean(list(t_scores.values()))) if t_scores else 0.0
        delta_inc = t_mean - cur_mean
        if delta_inc >= 0.0:
            cur_lib = trial_lib
            cur_mean = t_mean
            commit_log.append({"patch_id": p.patch_id, "committed": True, "inc_delta": round(delta_inc, 4), "cum_score": round(cur_mean, 4)})
        else:
            commit_log.append({"patch_id": p.patch_id, "committed": False, "inc_delta": round(delta_inc, 4), "reason": "interaction_regression"})
    return cur_lib, commit_log
