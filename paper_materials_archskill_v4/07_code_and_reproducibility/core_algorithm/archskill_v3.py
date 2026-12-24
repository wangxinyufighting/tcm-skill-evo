"""ArchSkill v3: Counterfactual-Attributed Self-Evolving Skill Agent.

Extends ArchSkill v2 (`LOO-OSL v2A` + `EB-DAMR-4`) with a closed-loop empirical
credit assignment and self-reflection layer that remains strictly prefix-causal
(zero future/val/test leakage) and O(C) card-only at inference:

1. Exact 2-Player Counterfactual Shapley Attribution ({empty, A, B, A+B}) on
   every prequential training block prior to card absorption:
     phi_A = 0.5 * (u(A) - u(empty)) + 0.5 * (u(A+B) - u(B))
     phi_B = 0.5 * (u(B) - u(empty)) + 0.5 * (u(A+B) - u(A))
     delta_{B|A} = u(A+B) - u(A)   (directional synergy vs conflict)
     I_{AB}      = u(A+B) - u(A) - u(B) + u(empty)
2. Readable Per-Skill Growth Ledger (`SkillGrowthRecord` / `SkillGrowthLedger`):
   tracks status (`active`/`probation`/`retired`), usage counts, pos/neg/neutral
   contribution counts, Empirical-Bayes Shapley reliability, secondary marginal
   utility, pairwise conflict/synergy statistics, counterfactual failure symptom
   enrichment (log-odds lift of failure vs success cases), out-of-sample herb
   FP/FN telemetry, reflections, proposed revisions, and prequential validation
   gate state (`accepted`/`rejected`/`pending`).
3. Closed-Loop Credit-, Conflict-, and Boundary-Aware EB-DAMR Routing:
   - Empirical-Bayes Shapley quality prior (`alpha_quality`)
   - Counterfactual negative-boundary guard learned from verified failure cases (`eta_neg_boundary`)
   - Pairwise conflict/synergy-aware secondary card selection (`beta_pair`, `alpha_secondary`)
   - Adaptive Top-1 / Top-2 mixing & soft secondary gating (`adaptive_k`, `soft_gate`)
   - Out-of-sample herb precision calibration (`oos_herb_cal`)
   - Automatic probation/demotion for persistently harmful cards (`enable_demotion`)
   - Prequential Champion-vs-Challenger acceptance gate for skill revisions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
from time import perf_counter_ns
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse

from archskill_scaling import Node, SEED, csr, kmeans, list15, rank, terms, unit
from archskill_scaling_v2 import (
    IncrementalV2,
    PolicyV2,
    _card_x_y_matrices,
    build_subprototypes,
)


@dataclass(frozen=True)
class V3Config:
    """Composable ablation flags for ArchSkill v3 (all defaults disabled = exact v2 EB-DAMR-4)."""

    # Block-prequential replay cadence (strictly prefix-causal: routes block BEFORE observe())
    replay_block: int = 64
    deadband_eps: float = 0.01  # +/- 1.0pp deadband for positive/negative/neutral classification
    utility_metric: str = "nc_f1"  # "nc_f1" or "f1"

    # Empirical-Bayes shrinkage priors
    eb_m_card: float = 10.0
    eb_m_pair: float = 5.0
    eb_m_neg: float = 6.0

    # Module A: Shapley quality prior on primary/candidate scores
    alpha_quality: float = 0.0

    # Module B: Secondary card marginal utility + pairwise conflict/synergy adjustment
    alpha_secondary: float = 0.0
    beta_pair: float = 0.0
    synergy_diversity_lam: float = 0.0  # optional penalty on high S_Y(A, B) redundancy

    # Module C: Adaptive Top-1 vs Top-2 gating (or soft secondary weighting)
    adaptive_k: bool = False
    min_secondary_ratio: float = 0.35
    conflict_abstain_thr: float = -0.015
    secondary_abstain_thr: float = -0.015
    soft_secondary_gate: bool = False
    soft_gate_kappa: float = 6.0

    # Module D: Counterfactual failure-driven negative boundary guard
    eta_neg_boundary: float = 0.0
    min_neg_cases: int = 3

    # Module E: Out-of-sample counterfactual herb precision calibration
    oos_herb_weight: float = 0.0  # omega in (n*p_in + omega*tp) / (n + omega*(tp+fp))
    oos_fn_boost: float = 0.0     # optional gentle recall boost from consistent OOS misses

    # Module F: Automatic probation / demotion for persistently harmful cards
    enable_demotion: bool = False
    demote_min_uses: int = 12
    demote_shapley_thr: float = -0.02
    demote_neg_rate_thr: float = 0.55
    probation_penalty: float = 0.15

    # Module G: Prequential Champion-vs-Challenger acceptance gate for OOS herb revisions
    enable_prequential_gate: bool = False
    gate_window: int = 8
    gate_min_gain: float = 0.002

    # S3.0b counterfactual PA residual options.
    residual_mode: str = "none"  # none | g1 | g2 | g3
    b_norm_secondary: bool = False
    e_noncore_only: bool = False
    pa_top_k: int = 8
    pa_margin: float = 0.05
    pa_min_regret: float = 0.03
    pa_decay: float = 0.998
    pa_max_features_per_card: int = 512

    # Base EB-DAMR-4 hyperparameters (locked from S1.6 / S2)
    gamma: float = 0.5
    max_sub_k: int = 4
    min_sub_size: int = 8


def exact_two_player_shapley(
    u_empty: float,
    u_a: float,
    u_b: float,
    u_ab: float,
) -> dict[str, float]:
    """Compute exact 2-player Shapley values and directional pairwise interaction.

    Satisfies the Shapley Efficiency axiom identically:
      phi_a + phi_b == u_ab - u_empty.
    """
    phi_a = 0.5 * (u_a - u_empty) + 0.5 * (u_ab - u_b)
    phi_b = 0.5 * (u_b - u_empty) + 0.5 * (u_ab - u_a)
    delta_b_given_a = u_ab - u_a
    delta_a_given_b = u_ab - u_b
    interaction = u_ab - u_a - u_b + u_empty
    return {
        "phi_a": float(phi_a),
        "phi_b": float(phi_b),
        "delta_b_given_a": float(delta_b_given_a),
        "delta_a_given_b": float(delta_a_given_b),
        "interaction": float(interaction),
    }


def _score_herbs_fast(pred_codes: Sequence[int], gold_set: set[int], core_set: set[int]) -> tuple[float, float]:
    """Return (nc_f1@15, f1@15) on integer herb codes."""
    p_set = set(pred_codes[:15])
    if not gold_set:
        return 1.0, 0.0
    hits = len(p_set & gold_set)
    f15 = (2.0 * hits) / (15.0 + len(gold_set))
    pa = p_set - core_set
    gb = gold_set - core_set
    den = len(pa) + len(gb)
    nc15 = (2.0 * len(pa & gb) / den) if den else 1.0
    return float(nc15), float(f15)


@dataclass
class PairInteractionStats:
    count: int = 0
    delta_sum: float = 0.0
    interaction_sum: float = 0.0
    pos_count: int = 0
    neg_count: int = 0

    def eb_delta(self, m: float = 5.0) -> float:
        return self.delta_sum / (self.count + m)

    def eb_interaction(self, m: float = 5.0) -> float:
        return self.interaction_sum / (self.count + m)


@dataclass
class SkillGrowthRecord:
    """Readable per-skill growth ledger tracking counterfactual empirical evidence."""

    uid: int
    version: int = 1
    status: str = "active"  # active | probation | retired
    origin: str = "observed"  # bootstrap | add | split | refine | observed
    created_at: int | None = None
    parent_uid: int | None = None
    usage_count: int = 0
    primary_count: int = 0
    secondary_count: int = 0
    positive_contribution: int = 0
    negative_contribution: int = 0
    neutral_contribution: int = 0

    shapley_sum: float = 0.0
    shapley_f1_sum: float = 0.0
    primary_gain_sum: float = 0.0
    secondary_delta_sum: float = 0.0

    # O(C)-sized summary counters (zero raw cases retained for inference!)
    pos_sym_counts: Counter[int] = field(default_factory=Counter)
    neg_sym_counts: Counter[int] = field(default_factory=Counter)
    pos_sym_cases: int = 0
    neg_sym_cases: int = 0

    # Out-of-sample herb precision / recall telemetry (integer herb codes)
    oos_herb_tp: Counter[int] = field(default_factory=Counter)
    oos_herb_fp: Counter[int] = field(default_factory=Counter)
    oos_herb_fn: Counter[int] = field(default_factory=Counter)
    oos_eval_cases: int = 0

    # Self-reflection & prequential validation gate fields
    reflection: list[str] = field(default_factory=list)
    proposed_revision: list[str] = field(default_factory=list)
    validation_status: str = "stable"  # stable | pending | accepted | rejected
    gate_history: list[dict[str, Any]] = field(default_factory=list)

    # Prequential Champion-vs-Challenger state (for OOS-calibrated profile gating)
    pending_profile: dict[int, float] | None = None
    accepted_profile: dict[int, float] | None = None
    pending_champ_sum: float = 0.0
    pending_chall_sum: float = 0.0
    pending_n: int = 0
    pending_trigger_n: int | None = None

    @property
    def skill_id(self) -> str:
        return f"U{self.uid:04d}"

    def eb_shapley(self, m: float = 10.0) -> float:
        return self.shapley_sum / (self.usage_count + m)

    def eb_secondary_delta(self, m: float = 10.0) -> float:
        return self.secondary_delta_sum / (self.secondary_count + m)

    def neg_rate(self) -> float:
        return self.negative_contribution / max(1, self.usage_count)

    def pos_rate(self) -> float:
        return self.positive_contribution / max(1, self.usage_count)

    def failure_symptom_cues(self, inv_lex: Mapping[int, str], top_n: int = 8) -> list[dict[str, Any]]:
        """Compute log-odds enrichment of symptom tokens in failure vs success cases."""
        if self.neg_sym_cases < 2 or not self.neg_sym_counts:
            return []
        n_neg = float(self.neg_sym_cases)
        n_pos = float(max(1, self.pos_sym_cases))
        scored = []
        for tid, neg_c in self.neg_sym_counts.items():
            if neg_c < 2:
                continue
            pos_c = self.pos_sym_counts.get(tid, 0)
            p_neg = (neg_c + 0.5) / (n_neg + 1.0)
            p_pos = (pos_c + 0.5) / (n_pos + 1.0)
            lift = p_neg / p_pos
            if lift <= 1.25:
                continue
            token = inv_lex.get(tid, "")
            if len(token) < 2:
                continue
            scored.append({
                "cue": token,
                "neg_rate": round(neg_c / n_neg, 3),
                "pos_rate": round(pos_c / n_pos, 3),
                "lift": round(lift, 2),
                "neg_count": int(neg_c),
            })
        scored.sort(key=lambda x: (-x["lift"] * math.log1p(x["neg_count"]), -x["neg_count"], x["cue"]))
        return scored[:top_n]

    def oos_false_positive_herbs(self, hvocab: Sequence[str], top_n: int = 6) -> list[dict[str, Any]]:
        """Identify herbs frequently over-prescribed (high FP, low precision) out-of-sample."""
        out = []
        for code, fp in self.oos_herb_fp.items():
            tp = self.oos_herb_tp.get(code, 0)
            tot = tp + fp
            if tot < 4 or fp < 3:
                continue
            prec = tp / float(tot)
            if prec < 0.30 and code < len(hvocab):
                out.append({
                    "herb": hvocab[code],
                    "oos_precision": round(prec, 3),
                    "oos_tp": int(tp),
                    "oos_fp": int(fp),
                })
        out.sort(key=lambda x: (x["oos_precision"], -x["oos_fp"], x["herb"]))
        return out[:top_n]

    def oos_missed_herbs(self, hvocab: Sequence[str], top_n: int = 6) -> list[dict[str, Any]]:
        """Identify herbs consistently missed when this card is invoked out-of-sample."""
        if self.oos_eval_cases < 4:
            return []
        out = []
        for code, fn in self.oos_herb_fn.items():
            if fn < 3 or code >= len(hvocab):
                continue
            rate = fn / float(self.oos_eval_cases)
            if rate >= 0.25:
                out.append({"herb": hvocab[code], "miss_rate": round(rate, 3), "oos_fn": int(fn)})
        out.sort(key=lambda x: (-x["miss_rate"], -x["oos_fn"], x["herb"]))
        return out[:top_n]

    def to_readable_dict(
        self,
        *,
        inv_lex: Mapping[int, str],
        hvocab: Sequence[str],
        conflict_pairs: list[dict[str, Any]],
        synergy_pairs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "uid": self.uid,
            "status": self.status,
            "version": self.version,
            "origin": self.origin,
            "created_at": self.created_at,
            "parent_uid": self.parent_uid,
            "usage_count": self.usage_count,
            "primary_count": self.primary_count,
            "secondary_count": self.secondary_count,
            "positive_contribution": self.positive_contribution,
            "negative_contribution": self.negative_contribution,
            "neutral_contribution": self.neutral_contribution,
            "eb_shapley_pp": round(self.eb_shapley() * 100.0, 2),
            "eb_secondary_delta_pp": round(self.eb_secondary_delta() * 100.0, 2),
            "mean_shapley_f1_pp": round((self.shapley_f1_sum / max(1, self.usage_count)) * 100.0, 2),
            "conflict_pairs": conflict_pairs,
            "synergy_pairs": synergy_pairs,
            "failure_symptom_cues": self.failure_symptom_cues(inv_lex),
            "oos_fp_herbs": self.oos_false_positive_herbs(hvocab),
            "oos_missed_herbs": self.oos_missed_herbs(hvocab),
            "reflection": list(self.reflection),
            "proposed_revision": list(self.proposed_revision),
            "validation_status": self.validation_status,
            "gate_history": list(self.gate_history),
        }


class SkillGrowthLedger:
    """Repository of per-skill growth records and pairwise synergy/conflict tables."""

    def __init__(self, cfg: V3Config) -> None:
        self.cfg = cfg
        self.records: dict[int, SkillGrowthRecord] = {}
        # Sparse ordered pair stats, capped to prevent dense C×C growth.
        self.pair_stats: dict[tuple[int, int], PairInteractionStats] = {}
        self.max_pair_records = 4096
        self.ignored_pair_events = 0
        # Global counterfactual telemetry
        self.total_replayed: int = 0
        self.total_conflicts_logged: int = 0
        self.total_synergies_logged: int = 0
        self.gate_accepted: int = 0
        self.gate_rejected: int = 0
        self.demotions: int = 0

    @staticmethod
    def _bounded_update(counter: Counter[int], values: Sequence[int] | set[int], limit: int) -> None:
        counter.update(values)
        if len(counter) > limit:
            keep = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
            counter.clear()
            counter.update(dict(keep))

    def get(self, uid: int) -> SkillGrowthRecord:
        rec = self.records.get(uid)
        if rec is None:
            rec = SkillGrowthRecord(uid=uid)
            self.records[uid] = rec
        return rec

    def peek(self, uid: int) -> SkillGrowthRecord:
        """Read a record without allowing inference to create validation-touched state."""
        return self.records.get(int(uid)) or SkillGrowthRecord(uid=int(uid))

    def register_split(self, parent_uid: int, child_uids: Sequence[int]) -> None:
        for cu in child_uids:
            rec = self.get(int(cu))
            rec.parent_uid = int(parent_uid)
            rec.origin = "split"

    def register_card(self, uid: int, *, n: int, origin: str) -> None:
        rec = self.get(int(uid))
        rec.created_at = int(n)
        rec.origin = str(origin)

    def propose_revision(
        self, uid: int, profile: Mapping[int, float], *, trigger_n: int, description: str
    ) -> None:
        rec = self.get(int(uid))
        if rec.validation_status == "pending":
            raise ValueError("a challenger is already pending for this skill")
        if not profile:
            raise ValueError("challenger profile must not be empty")
        rec.pending_profile = {int(k): float(v) for k, v in profile.items()}
        rec.pending_champ_sum = 0.0
        rec.pending_chall_sum = 0.0
        rec.pending_n = 0
        rec.pending_trigger_n = int(trigger_n)
        rec.validation_status = "pending"
        rec.proposed_revision = [str(description)]

    def gate_observe(
        self,
        uid: int,
        *,
        champion_utility: float,
        challenger_utility: float,
        decision_n: int,
        window: int,
        min_gain: float,
    ) -> dict[str, Any] | None:
        rec = self.get(int(uid))
        if rec.validation_status != "pending" or not rec.pending_profile:
            return None
        rec.pending_champ_sum += float(champion_utility)
        rec.pending_chall_sum += float(challenger_utility)
        rec.pending_n += 1
        if rec.pending_n < int(window):
            return None
        gain = (rec.pending_chall_sum - rec.pending_champ_sum) / float(rec.pending_n)
        decision = "accepted" if gain >= float(min_gain) else "rejected"
        if decision == "accepted":
            rec.accepted_profile = dict(rec.pending_profile)
            rec.version += 1
            self.gate_accepted += 1
        else:
            self.gate_rejected += 1
        outcome = {
            "trigger_n": rec.pending_trigger_n,
            "decision_n": int(decision_n),
            "window": rec.pending_n,
            "delta_pp": round(gain * 100.0, 2),
            "decision": decision,
        }
        rec.validation_status = decision
        rec.gate_history.append(outcome)
        rec.pending_profile = None
        rec.pending_trigger_n = None
        return outcome

    def register_refine(self, uid: int) -> None:
        rec = self.get(int(uid))
        rec.version += 1

    def record_attribution(
        self,
        *,
        uid_a: int,
        uid_b: int,
        u_empty: float,
        u_a: float,
        u_b: float,
        u_ab: float,
        f1_empty: float,
        f1_a: float,
        f1_b: float,
        f1_ab: float,
        case_tokens: Sequence[int],
        pred_a_codes: Sequence[int],
        pred_b_codes: Sequence[int],
        gold_codes: set[int],
    ) -> dict[str, float]:
        """Update both cards' growth records and ordered pairwise interaction stats."""
        sh = exact_two_player_shapley(u_empty, u_a, u_b, u_ab)
        sh_f1 = exact_two_player_shapley(f1_empty, f1_a, f1_b, f1_ab)
        eps = self.cfg.deadband_eps
        self.total_replayed += 1
        uniq_tokens = set(case_tokens)

        for role, uid, phi, phi_f1, pred_codes, u_single in (
            ("primary", uid_a, sh["phi_a"], sh_f1["phi_a"], pred_a_codes, u_a),
            ("secondary", uid_b, sh["phi_b"], sh_f1["phi_b"], pred_b_codes, u_b),
        ):
            rec = self.get(uid)
            rec.usage_count += 1
            rec.shapley_sum += phi
            rec.shapley_f1_sum += phi_f1
            if role == "primary":
                rec.primary_count += 1
                rec.primary_gain_sum += (u_single - u_empty)
            else:
                rec.secondary_count += 1
                rec.secondary_delta_sum += sh["delta_b_given_a"]

            if phi > eps:
                rec.positive_contribution += 1
                rec.pos_sym_cases += 1
                self._bounded_update(rec.pos_sym_counts, uniq_tokens, 256)
            elif phi < -eps:
                rec.negative_contribution += 1
                rec.neg_sym_cases += 1
                self._bounded_update(rec.neg_sym_counts, uniq_tokens, 256)
            else:
                rec.neutral_contribution += 1

            # Out-of-sample herb precision / miss counters (strictly on unseen training case!)
            p_set = set(pred_codes[:15])
            rec.oos_eval_cases += 1
            for h in p_set:
                if h in gold_codes:
                    self._bounded_update(rec.oos_herb_tp, [h], 256)
                else:
                    self._bounded_update(rec.oos_herb_fp, [h], 256)
            for h in gold_codes - p_set:
                self._bounded_update(rec.oos_herb_fn, [h], 256)

            # Automatic probation / demotion check
            if self.cfg.enable_demotion and rec.status == "active":
                if (
                    rec.usage_count >= self.cfg.demote_min_uses
                    and rec.eb_shapley(self.cfg.eb_m_card) <= self.cfg.demote_shapley_thr
                    and rec.neg_rate() >= self.cfg.demote_neg_rate_thr
                ):
                    rec.status = "probation"
                    self.demotions += 1
            elif self.cfg.enable_demotion and rec.status == "probation":
                # Allow rehabilitation if recent evidence turns positive
                if rec.eb_shapley(self.cfg.eb_m_card) > 0.0 and rec.neg_rate() < 0.40:
                    rec.status = "active"

        # Ordered pair (A -> B) interaction stats
        pkey = (uid_a, uid_b)
        ps = self.pair_stats.get(pkey)
        if ps is None:
            if len(self.pair_stats) >= self.max_pair_records:
                self.ignored_pair_events += 1
                return sh
            ps = PairInteractionStats()
            self.pair_stats[pkey] = ps
        ps.count += 1
        ps.delta_sum += sh["delta_b_given_a"]
        ps.interaction_sum += sh["interaction"]
        if sh["delta_b_given_a"] < -eps:
            ps.neg_count += 1
            self.total_conflicts_logged += 1
        elif sh["delta_b_given_a"] > eps:
            ps.pos_count += 1
            self.total_synergies_logged += 1

        return sh

    def pair_eb_delta(self, uid_a: int, uid_b: int) -> float:
        ps = self.pair_stats.get((uid_a, uid_b))
        if ps is None:
            return 0.0
        return ps.eb_delta(self.cfg.eb_m_pair)

    def summarize_pair_relations(self, uid: int, top_n: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        conflicts, synergies = [], []
        for (a, b), ps in self.pair_stats.items():
            if ps.count < 2:
                continue
            if a != uid and b != uid:
                continue
            other = b if a == uid else a
            role = "as_primary_with" if a == uid else "as_secondary_with"
            eb_d = ps.eb_delta(self.cfg.eb_m_pair)
            item = {
                "other_skill_id": f"U{other:04d}",
                "role": role,
                "count": ps.count,
                "eb_delta_pp": round(eb_d * 100.0, 2),
                "neg_count": ps.neg_count,
                "pos_count": ps.pos_count,
            }
            if eb_d < -0.005:
                conflicts.append(item)
            elif eb_d > 0.005:
                synergies.append(item)
        conflicts.sort(key=lambda x: (x["eb_delta_pp"], -x["count"]))
        synergies.sort(key=lambda x: (-x["eb_delta_pp"], -x["count"]))
        return conflicts[:top_n], synergies[:top_n]

    def synthesize_rule_reflections(
        self,
        active_uids: Sequence[int],
        *,
        inv_lex: Mapping[int, str],
        hvocab: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Populate structured, auditable diagnostic reflections on active cards (zero-API)."""
        out = []
        for uid in active_uids:
            rec = self.get(int(uid))
            conflicts, synergies = self.summarize_pair_relations(int(uid))
            cues = rec.failure_symptom_cues(inv_lex, top_n=5)
            fp_herbs = rec.oos_false_positive_herbs(hvocab, top_n=4)
            fn_herbs = rec.oos_missed_herbs(hvocab, top_n=4)

            refs: list[str] = []
            revs: list[str] = []
            eb_sh = rec.eb_shapley(self.cfg.eb_m_card) * 100.0
            if rec.usage_count >= 5:
                if eb_sh >= 1.5 and rec.pos_rate() >= 0.55:
                    refs.append(f"该技能长期表现稳健（调用{rec.usage_count}次，正向{rec.positive_contribution}次，EB Shapley {eb_sh:+.2f}pp）")
                elif eb_sh <= -1.0 or rec.neg_rate() >= 0.45:
                    refs.append(f"该技能存在显著误触发或负贡献风险（调用{rec.usage_count}次，负向{rec.negative_contribution}次，EB Shapley {eb_sh:+.2f}pp）")
                    revs.append("收紧适用症边界并在路由中降低先验权重，必要时按负例症状拆分")
            if cues:
                cue_str = "、".join(c["cue"] for c in cues[:4])
                refs.append(f"反事实负贡献病例显著富集特征：{cue_str}，提示当前适用范围偏宽")
                revs.append(f"明确排除或鉴别含「{cue_str}」的病例，避免跨证误用")
            if conflicts:
                c0 = conflicts[0]
                refs.append(f"与技能 {c0['other_skill_id']} 组合时平均损失 {c0['eb_delta_pp']:+.2f}pp（共{c0['count']}次，负向{c0['neg_count']}次）")
                revs.append(f"建立与 {c0['other_skill_id']} 的冲突回避或主次互斥规则")
            if fp_herbs:
                h_str = "、".join(h["herb"] for h in fp_herbs[:4])
                refs.append(f"样本外路由时高频误推药物：{h_str}（样本外精确率 < 30%）")
                revs.append(f"将「{h_str}」从默认骨干降级为条件加减药")
            if fn_herbs:
                m_str = "、".join(h["herb"] for h in fn_herbs[:3])
                revs.append(f"核查样本外高频漏选药物「{m_str}」对应的兼证加药线索")

            rec.reflection = refs
            rec.proposed_revision = revs
            out.append(rec.to_readable_dict(
                inv_lex=inv_lex,
                hvocab=hvocab,
                conflict_pairs=conflicts,
                synergy_pairs=synergies,
            ))
        return out

    def audit_summary(self, active_uids: Sequence[int]) -> dict[str, Any]:
        recs = [self.get(int(u)) for u in active_uids]
        used = [r for r in recs if r.usage_count > 0]
        eb_vals = [r.eb_shapley(self.cfg.eb_m_card) * 100.0 for r in used]
        neg_cards = [r for r in used if r.usage_count >= 5 and r.eb_shapley(self.cfg.eb_m_card) < -0.01]
        conflict_pairs_n = sum(1 for ps in self.pair_stats.values() if ps.count >= 2 and ps.eb_delta(self.cfg.eb_m_pair) < -0.01)
        synergy_pairs_n = sum(1 for ps in self.pair_stats.values() if ps.count >= 2 and ps.eb_delta(self.cfg.eb_m_pair) > 0.01)
        return {
            "total_replayed_cases": self.total_replayed,
            "active_cards": len(active_uids),
            "cards_with_usage": len(used),
            "cards_on_probation": sum(1 for r in recs if r.status == "probation"),
            "cards_negative_eb": len(neg_cards),
            "mean_eb_shapley_pp": round(float(np.mean(eb_vals)), 2) if eb_vals else 0.0,
            "p10_eb_shapley_pp": round(float(np.percentile(eb_vals, 10)), 2) if eb_vals else 0.0,
            "p90_eb_shapley_pp": round(float(np.percentile(eb_vals, 90)), 2) if eb_vals else 0.0,
            "total_conflicts_logged": self.total_conflicts_logged,
            "total_synergies_logged": self.total_synergies_logged,
            "distinct_conflict_pairs": conflict_pairs_n,
            "distinct_synergy_pairs": synergy_pairs_n,
            "demotions": self.demotions,
            "gate_accepted": self.gate_accepted,
            "gate_rejected": self.gate_rejected,
        }


class PrefixResidualAdapter:
    """Bounded UID-aligned G1/G2/G3 PA residuals with per-card Polyak averages.

    G1 stores at most ``max_features_per_card`` sparse symptom weights per UID.
    G2 keeps only active UID rows/columns in a dense C-by-C matrix; this is the
    explicit O(C^2) memory and query path used by the RKHS arm. A split child is
    a new UID and starts at zero. G1 averaging is over updates touching a card;
    G2 averaging is over qualifying PA updates. Both clocks are serialized.
    """

    def __init__(
        self,
        mode: str,
        *,
        max_features_per_card: int = 512,
        decay: float = 0.998,
        top_k: int = 8,
        margin: float = 0.05,
        min_regret: float = 0.03,
    ) -> None:
        if mode not in ("g1", "g2", "g3"):
            raise ValueError("residual mode must be g1, g2, or g3")
        self.mode = mode
        self.max_features_per_card = int(max_features_per_card)
        self.decay = float(decay)
        self.top_k = int(top_k)
        self.margin = float(margin)
        self.min_regret = float(min_regret)
        self.uids: list[int] = []
        self.g1_live: dict[int, dict[int, float]] = {}
        self.g1_avg: dict[int, dict[int, float]] = {}
        self.g1_touch_n: Counter[int] = Counter()
        self.g2_live = np.zeros((0, 0), dtype=np.float64)
        self.g2_avg = np.zeros((0, 0), dtype=np.float64)
        self.g2_update_n = 0
        self.qualifying_examples = 0
        self.pa_updates = 0
        self.last_tau = 0.0

    @staticmethod
    def _prune(values: dict[int, float], limit: int) -> dict[int, float]:
        kept = sorted(values.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:limit]
        return {int(k): float(v) for k, v in kept if v != 0.0}

    def sync(self, cards: Sequence[Any]) -> None:
        active = [int(card.uid) for card in cards]
        if len(active) != len(set(active)):
            raise ValueError("active skill UIDs must be unique")
        keep = set(active)
        self.g1_live = {u: self.g1_live.get(u, {}) for u in active}
        self.g1_avg = {u: self.g1_avg.get(u, {}) for u in active}
        self.g1_touch_n = Counter({u: self.g1_touch_n[u] for u in active if self.g1_touch_n[u]})
        if active != self.uids:
            old_index = {uid: i for i, uid in enumerate(self.uids)}
            live = np.zeros((len(active), len(active)), dtype=np.float64)
            avg = np.zeros_like(live)
            for i, row_uid in enumerate(active):
                old_i = old_index.get(row_uid)
                if old_i is None:
                    continue
                for j, col_uid in enumerate(active):
                    old_j = old_index.get(col_uid)
                    if old_j is not None:
                        live[i, j] = self.g2_live[old_i, old_j]
                        avg[i, j] = self.g2_avg[old_i, old_j]
            self.g2_live, self.g2_avg, self.uids = live, avg, active
        else:
            self.uids = active

    def _g1_matrix(self, width: int) -> sparse.csr_matrix:
        rows = []
        for uid in self.uids:
            row = self.g1_avg.get(uid, {})
            rows.append({i: v for i, v in row.items() if 0 <= i < width})
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        for row in rows:
            for i, value in sorted(row.items()):
                indices.append(i)
                data.append(value)
            indptr.append(len(indices))
        return sparse.csr_matrix(
            (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int32),
             np.asarray(indptr, dtype=np.int32)),
            shape=(len(rows), width),
        )

    def score_delta(self, q_sparse, base_scores: np.ndarray, *, width: int) -> np.ndarray:
        if not self.uids:
            return np.zeros_like(base_scores, dtype=np.float64)
        delta = np.zeros_like(base_scores, dtype=np.float64)
        if self.mode in ("g1", "g3"):
            mat = self._g1_matrix(width)
            g1 = (q_sparse @ mat.T).toarray().astype(np.float64, copy=False)
            delta += (1.0 if self.mode == "g1" else 0.5) * g1
        if self.mode in ("g2", "g3"):
            z = np.maximum(0.0, np.asarray(base_scores, dtype=np.float64))
            norms = np.linalg.norm(z, axis=1, keepdims=True)
            z = z / np.maximum(norms, 1e-12)
            g2 = z @ self.g2_avg.T
            delta += (1.0 if self.mode == "g2" else 0.5) * g2
        return delta

    def _update_g1_uid(self, uid: int, q_sparse, sign: float, tau: float) -> None:
        row = self.g1_live.setdefault(uid, {})
        start, end = q_sparse.indptr[0], q_sparse.indptr[1]
        for col, value in zip(q_sparse.indices[start:end], q_sparse.data[start:end]):
            row[int(col)] = self.decay * row.get(int(col), 0.0) + sign * tau * float(value)
        for col in tuple(row):
            if col not in set(map(int, q_sparse.indices[start:end])):
                row[col] *= self.decay
                if abs(row[col]) < 1e-12:
                    del row[col]
        row = self._prune(row, self.max_features_per_card)
        self.g1_live[uid] = row
        count = self.g1_touch_n[uid] + 1
        self.g1_touch_n[uid] = count
        avg = self.g1_avg.setdefault(uid, {})
        new_avg = dict(avg)
        for col in set(avg) | set(row):
            new_avg[col] = avg.get(col, 0.0) + (row.get(col, 0.0) - avg.get(col, 0.0)) / count
        self.g1_avg[uid] = self._prune(new_avg, self.max_features_per_card)

    def update_one(
        self,
        *,
        q_sparse,
        z: np.ndarray,
        uid_a: int,
        uid_star: int,
        regret: float,
        diff: float,
    ) -> float:
        self.qualifying_examples += 1
        norm_sq = float(q_sparse.multiply(q_sparse).sum())
        if (
            uid_a == uid_star or regret <= self.min_regret or diff >= self.margin or norm_sq <= 1e-12
        ):
            return 0.0
        tau = min(0.15, regret * (self.margin - diff) / (2.0 * norm_sq + 1e-6))
        if tau <= 0:
            return 0.0
        self.last_tau = float(tau)
        self.pa_updates += 1
        if self.mode in ("g1", "g3"):
            self._update_g1_uid(int(uid_star), q_sparse, +1.0, tau)
            self._update_g1_uid(int(uid_a), q_sparse, -1.0, tau)
        if self.mode in ("g2", "g3"):
            pos = {uid: i for i, uid in enumerate(self.uids)}
            if uid_a not in pos or uid_star not in pos:
                raise ValueError("PA update referenced inactive skill UID")
            self.g2_live *= self.decay
            self.g2_live[pos[uid_star], :] += tau * z
            self.g2_live[pos[uid_a], :] -= tau * z
            self.g2_update_n += 1
            self.g2_avg += (self.g2_live - self.g2_avg) / float(self.g2_update_n)
        return float(tau)

    def update_block(
        self,
        *,
        node: Node,
        cards: Sequence[Any],
        base_scores: np.ndarray,
        effective_scores: np.ndarray,
        indices: Sequence[Sequence[int]],
        card_top15: Sequence[Sequence[int]],
        block_rows: Sequence[Mapping[str, Any]],
        core_node_codes: set[int],
    ) -> None:
        """Apply case-level PA only after all block predictions have been frozen."""
        self.sync(cards)
        card_pos = {int(card.uid): i for i, card in enumerate(cards)}
        k = min(self.top_k, len(cards))
        for i, row in enumerate(block_rows):
            gold_herbs = set(row["herbs"])
            gold = {node.code[h] for h in gold_herbs if h in node.code}
            unseen_offset = len(node.vocab) + 1
            for j, herb in enumerate(sorted(gold_herbs)):
                if herb not in node.code:
                    gold.add(unseen_offset + j)
            candidate_ids = np.argsort(-effective_scores[i], kind="stable")[:k]
            utilities = [
                _score_herbs_fast(card_top15[int(cid)], gold, core_node_codes)[0]
                for cid in candidate_ids
            ]
            best_local = max(range(len(utilities)), key=lambda j: (utilities[j], -j))
            star_idx = int(candidate_ids[best_local])
            a_idx = int(indices[i][0])
            regret = float(utilities[best_local] - _score_herbs_fast(card_top15[a_idx], gold, core_node_codes)[0])
            diff = float(effective_scores[i, star_idx] - effective_scores[i, a_idx])
            q_i = node.q[i]
            base_pos = np.maximum(0.0, np.asarray(base_scores[i], dtype=np.float64))
            base_norm = float(np.linalg.norm(base_pos))
            z = base_pos / max(base_norm, 1e-12)
            self.update_one(
                q_sparse=q_i,
                z=z,
                uid_a=int(cards[a_idx].uid),
                uid_star=int(cards[star_idx].uid),
                regret=regret,
                diff=diff,
            )

    def readable_cues(self, uid: int, inv_lex: Mapping[int, str], top_n: int = 12) -> dict[str, Any]:
        row = self.g1_avg.get(int(uid), {})
        positive = sorted(((i, w) for i, w in row.items() if w > 0), key=lambda x: (-x[1], x[0]))[:top_n]
        negative = sorted(((i, w) for i, w in row.items() if w < 0), key=lambda x: (x[1], x[0]))[:top_n]
        def encode(items):
            return [
                {"feature_id": "f_" + hashlib.sha256(str(inv_lex.get(i, "")).encode("utf-8")).hexdigest()[:12],
                 "weight": round(float(w), 8)}
                for i, w in items
            ]
        return {"discriminative_inclusion_cues": encode(positive), "discriminative_exclusion_cues": encode(negative)}

    def audit_summary(self) -> dict[str, Any]:
        g1_live_nnz = sum(len(v) for v in self.g1_live.values())
        g1_avg_nnz = sum(len(v) for v in self.g1_avg.values())
        return {
            "mode": self.mode,
            "active_uids": len(self.uids),
            "qualifying_examples": self.qualifying_examples,
            "pa_updates": self.pa_updates,
            "max_features_per_card": self.max_features_per_card,
            "g1_live_nnz": g1_live_nnz,
            "g1_average_nnz": g1_avg_nnz,
            "g1_live_feature_cap_respected": all(len(v) <= self.max_features_per_card for v in self.g1_live.values()),
            "g1_average_feature_cap_respected": all(len(v) <= self.max_features_per_card for v in self.g1_avg.values()),
            "g2_shape": list(self.g2_live.shape),
            "g2_cells": int(self.g2_live.size),
            "g2_update_count": self.g2_update_n,
            "average_rule": "G1 per-card update-touch Polyak mean; G2 qualifying-PA-step Polyak mean",
            "last_tau": self.last_tau,
        }


class IncrementalPrefixNodeCache:
    """Incrementally append raw prefix CSR rows, then reproduce Node's exact weighting.

    Symptom columns follow the stream's append-only lex IDs. Herb columns are
    cached by append-only stream herb IDs and permuted into the same sorted
    vocabulary order used by ``Node`` on each prefix. TF-IDF is always recomputed
    from the current prefix in the original operation order, so no future IDF is
    reused.
    """

    def __init__(self, stream: IncrementalV2) -> None:
        self.stream = stream
        self.n_rows = 0
        self.raw_x = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.raw_y_insertion = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.rows_appended = 0
        self.x_column_expansions = 0
        self.y_column_expansions = 0
        self.build_count = 0

    @staticmethod
    def _resize_csr_columns(matrix: sparse.csr_matrix, width: int) -> sparse.csr_matrix:
        if matrix.shape[1] == width:
            return matrix
        if matrix.shape[1] > width:
            raise ValueError("prefix feature vocabulary cannot shrink")
        return sparse.csr_matrix(
            (matrix.data.copy(), matrix.indices.copy(), matrix.indptr.copy()),
            shape=(matrix.shape[0], width),
            dtype=matrix.dtype,
        )

    def sync(self) -> tuple[sparse.csr_matrix, list[str], sparse.csr_matrix]:
        stream = self.stream
        n = len(stream.herbs)
        if n < self.n_rows:
            raise ValueError("prefix node cache cannot rewind")
        x_width, y_width = len(stream.lex), len(stream.hvocab)
        if self.raw_x.shape[1] < x_width:
            self.raw_x = self._resize_csr_columns(self.raw_x, x_width)
            self.x_column_expansions += 1
        if self.raw_y_insertion.shape[1] < y_width:
            self.raw_y_insertion = self._resize_csr_columns(self.raw_y_insertion, y_width)
            self.y_column_expansions += 1
        if n > self.n_rows:
            x_new = csr(stream.features[self.n_rows:n], x_width)
            y_new = csr(stream.herb_codes[self.n_rows:n], y_width)
            self.raw_x = sparse.vstack((self.raw_x, x_new), format="csr")
            self.raw_y_insertion = sparse.vstack((self.raw_y_insertion, y_new), format="csr")
            self.rows_appended += n - self.n_rows
            self.n_rows = n
        elif self.raw_x.shape[1] != x_width or self.raw_y_insertion.shape[1] != y_width:
            raise AssertionError("prefix cache vocabulary shape mismatch")
        vocab = sorted(stream.hmap)
        insertion_codes = [int(stream.hmap[herb]) for herb in vocab]
        y_sorted = self.raw_y_insertion[:, insertion_codes].tocsr()
        return self.raw_x, vocab, y_sorted

    def build(self, queries: Sequence[str]) -> Node:
        stream = self.stream
        raw_x, vocab, y = self.sync()
        node = Node.__new__(Node)
        node.s = stream
        node.n = len(stream.herbs)
        node.queries = list(queries)
        node.words = list(stream.lex)
        node.vocab = vocab
        node.y = y
        node.code = {herb: idx for idx, herb in enumerate(vocab)}
        node.x = raw_x
        query = csr([tuple(stream.lex[t] for t in terms(q) if t in stream.lex) for q in queries], len(stream.lex))
        node.idf = np.log((node.n + 1) / (1 + np.asarray(node.x.sum(axis=0)).ravel())) + 1
        node.q = unit(query.multiply(node.idf))
        idf_y = np.log((1 + node.n) / (1 + np.asarray(node.y.sum(axis=0)).ravel())) + 1
        node.z = unit(node.y.multiply(idf_y))
        node.train = unit(node.x.multiply(node.idf))
        self.build_count += 1
        return node

    def audit_summary(self) -> dict[str, Any]:
        return {
            "rows_cached": self.n_rows,
            "rows_appended_total": self.rows_appended,
            "node_build_count": self.build_count,
            "symptom_column_expansions": self.x_column_expansions,
            "herb_column_expansions": self.y_column_expansions,
            "raw_x_shape": list(self.raw_x.shape),
            "raw_x_nnz": int(self.raw_x.nnz),
            "raw_y_shape_insertion": list(self.raw_y_insertion.shape),
            "raw_y_nnz": int(self.raw_y_insertion.nnz),
        }


class ExactSubprototypeCache:
    """Cache KMeans assignments only for byte-identical normalized inputs."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[tuple[Any, ...], np.ndarray]] = {}
        self.calls = 0
        self.hits = 0
        self.misses = 0
        self.invalidations = 0
        self.low_k_bypasses = 0
        self.evicted_entries = 0

    def sync_active(self, active_uids: Sequence[int]) -> None:
        active = {int(uid) for uid in active_uids}
        stale = [uid for uid in self._entries if uid not in active]
        for uid in stale:
            del self._entries[uid]
        self.evicted_entries += len(stale)

    @staticmethod
    def _fingerprint(matrix: sparse.csr_matrix) -> str:
        h = hashlib.sha256()
        h.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
        h.update(matrix.indptr.tobytes())
        h.update(matrix.indices.tobytes())
        h.update(matrix.data.tobytes())
        return h.hexdigest()

    def labels(
        self,
        *,
        uid: int,
        card_position: int,
        members: Sequence[int],
        sub_x: sparse.csr_matrix,
        k_sub: int,
        min_sub_size: int,
    ) -> np.ndarray:
        self.calls += 1
        seed = SEED + int(card_position)
        key = (
            tuple(int(i) for i in members), int(card_position), int(k_sub), int(min_sub_size),
            seed, 8, self._fingerprint(sub_x),
        )
        previous = self._entries.get(int(uid))
        if previous is not None and previous[0] == key:
            self.hits += 1
            return previous[1].copy()
        if previous is None:
            self.misses += 1
        else:
            self.invalidations += 1
            self.misses += 1
        labels, _ = kmeans(sub_x, k_sub, seed=seed, rounds=8)
        self._entries[int(uid)] = (key, np.asarray(labels, dtype=np.int32).copy())
        return np.asarray(labels, dtype=np.int32)

    def audit_summary(self) -> dict[str, Any]:
        return {
            "kmeans_calls": self.calls,
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "invalidations": self.invalidations,
            "k_le_1_bypasses": self.low_k_bypasses,
            "evicted_inactive_uid_entries": self.evicted_entries,
            "cached_uid_entries": len(self._entries),
            "reuse_condition": "same UID, full ordered member IDs, current card position/seed, sub-cluster params, rounds, and SHA256 of exact normalized CSR input",
        }


def build_subprototypes_exact_cached(
    node: Node,
    cards: Sequence[Any],
    cache: ExactSubprototypeCache,
    *,
    max_k: int = 4,
    min_sub_size: int = 8,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Equivalent to v2 ``build_subprototypes`` with exact-input KMeans reuse."""
    cache.sync_active([int(card.uid) for card in cards])
    rows_x = []
    owners = []
    sub_sizes = []
    for cid, card in enumerate(cards):
        members = card.ids
        k_sub = min(max_k, max(1, len(members) // (min_sub_size * 2)))
        if k_sub <= 1:
            cache.low_k_bypasses += 1
            rows_x.append(sparse.csr_matrix(node.train[members].sum(axis=0)))
            owners.append(cid)
            sub_sizes.append(len(members))
            continue
        sub_x = node.train[members]
        labels = cache.labels(
            uid=int(card.uid), card_position=cid, members=members, sub_x=sub_x,
            k_sub=k_sub, min_sub_size=min_sub_size,
        )
        counts = np.bincount(labels, minlength=k_sub)
        if int(counts.min()) < min_sub_size:
            rows_x.append(sparse.csr_matrix(sub_x.sum(axis=0)))
            owners.append(cid)
            sub_sizes.append(len(members))
        else:
            for group in range(k_sub):
                group_idx = np.flatnonzero(labels == group)
                rows_x.append(sparse.csr_matrix(sub_x[group_idx].sum(axis=0)))
                owners.append(cid)
                sub_sizes.append(len(group_idx))
    sub_m_x = unit(sparse.vstack(rows_x, format="csr"))
    return sub_m_x, np.asarray(owners, dtype=np.int32), np.asarray(sub_sizes, dtype=np.float64)


def _build_eb_damr_4_operator(
    node: Node,
    cards,
    *,
    gamma: float = 0.5,
    max_k: int = 4,
    min_sub_size: int = 8,
    subprototype_cache: ExactSubprototypeCache | None = None,
):
    """Build EB-DAMR-4 card summaries and its prefix-only sub-prototype operator."""
    _, cy_raw, sizes, m_x, m_y, top30 = _card_x_y_matrices(node, cards)
    c = len(cards)
    if subprototype_cache is None:
        sub_m_x, owner, sub_sizes = build_subprototypes(
            node, [card.ids for card in cards], max_k=max_k, min_sub_size=min_sub_size
        )
    else:
        sub_m_x, owner, sub_sizes = build_subprototypes_exact_cached(
            node, cards, subprototype_cache, max_k=max_k, min_sub_size=min_sub_size,
        )
    m_x_t = sub_m_x.T.tocsr()
    g_x = (sub_m_x @ m_x_t).toarray().astype(np.float64)
    m_y_eff = m_y[owner]
    s_raw = (m_y_eff @ m_y_eff.T).astype(np.float64)
    card_sy = (m_y @ m_y.T).astype(np.float64)
    off_mask = ~np.eye(c, dtype=bool)
    s_bar = float(card_sy[off_mask].mean()) if c > 1 else 0.0
    s_y_eff = np.clip((s_raw - s_bar) / max(1e-6, 1.0 - s_bar), 0.0, 1.0)
    w = np.sqrt(np.maximum(sub_sizes, 1.0))
    reg = gamma * (float(np.mean(w)) / w)
    op = np.linalg.solve(g_x + np.diag(reg), s_y_eff.T).T.astype(np.float64)
    return {
        "c": c,
        "sub_m_x_t": m_x_t,
        "owner": owner,
        "op": op,
        "card_sy": card_sy,
        "m_x": m_x,
        "m_y": m_y,
        "sub_m_x": sub_m_x,
        "sub_sizes": sub_sizes,
        "cy_raw": cy_raw,
        "sizes": sizes,
        "top30": top30,
    }


def compile_v3_inference_router(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Compile a fixed library to a case-free linear query router.

    For a fixed prefix, ``q @ (M_sub.T @ op.T)`` is algebraically identical to
    ``(q @ M_sub.T) @ op.T``. The compiled matrix is O(D·S) where D is the
    prefix symptom vocabulary and S <= 4C is the sub-prototype count; each
    sparse query then costs O(nnz(q)·S), with no historical cases in the call.
    """
    compiled = dict(bundle)
    compiled["route_templates"] = np.asarray(
        bundle["sub_m_x_t"] @ np.asarray(bundle["op"], dtype=np.float64).T,
        dtype=np.float64,
    )
    return compiled


def _score_eb_damr_4(q_sparse, bundle: Mapping[str, Any]) -> np.ndarray:
    """Compute base EB-DAMR-4 card scores of shape (n_q, C)."""
    c = int(bundle["c"])
    if "route_templates" in bundle:
        raw = np.asarray(q_sparse @ bundle["route_templates"], dtype=np.float64)
    else:
        raw = (q_sparse @ bundle["sub_m_x_t"]).toarray().astype(np.float64, copy=False) @ bundle["op"].T
    scores = np.full((raw.shape[0], c), -1e9, dtype=np.float64)
    owner = bundle["owner"]
    for s_idx, cid in enumerate(owner):
        scores[:, int(cid)] = np.maximum(scores[:, int(cid)], raw[:, s_idx])
    return scores


def _build_neg_boundary_matrices(node: Node, cards, ledger: SkillGrowthLedger, cfg: V3Config):
    """Build O(C) sparse counterfactual negative- vs positive-symptom centroids."""
    c = len(cards)
    n_words = len(node.words)
    pos_rows, neg_rows = [], []
    neg_weights = np.zeros(c, dtype=np.float64)
    for idx, card in enumerate(cards):
        rec = ledger.peek(int(card.uid))
        if rec.neg_sym_cases >= cfg.min_neg_cases and rec.neg_sym_counts:
            # Map only tokens present in current prefix vocabulary (strictly prefix-safe)
            p_cnt = Counter({t: v for t, v in rec.pos_sym_counts.items() if t < n_words}) if rec.pos_sym_counts else Counter({t: v for t, v in card.x.items() if t < n_words})
            n_cnt = Counter({t: v for t, v in rec.neg_sym_counts.items() if t < n_words})
            pos_rows.append(p_cnt)
            neg_rows.append(n_cnt)
            neg_weights[idx] = rec.neg_sym_cases / (rec.neg_sym_cases + cfg.eb_m_neg)
        else:
            pos_rows.append(Counter())
            neg_rows.append(Counter())
    m_pos = unit(csr(pos_rows, n_words).multiply(node.idf))
    m_neg = unit(csr(neg_rows, n_words).multiply(node.idf))
    return m_pos.T.tocsr(), m_neg.T.tocsr(), neg_weights


def _build_calibrated_top30(
    node: Node,
    cards,
    base_top30: np.ndarray,
    cy_raw: np.ndarray,
    sizes: np.ndarray,
    ledger: SkillGrowthLedger,
    cfg: V3Config,
) -> np.ndarray:
    """Apply OOS counterfactual herb precision calibration (and optional prequential gate)."""
    if cfg.oos_herb_weight <= 0.0 and cfg.oos_fn_boost <= 0.0:
        return base_top30
    probs = cy_raw / np.maximum(sizes[:, None], 1.0)
    cal = probs.copy()
    hmap_node = node.code  # herb_str -> node col idx
    # Note: ledger stores integer herb codes from IncrementalV2.hvocab; align by herb name safely.
    hvocab_stream = getattr(node.s, "hvocab", None)
    if hvocab_stream is None:
        return base_top30
    for idx, card in enumerate(cards):
        rec = ledger.peek(int(card.uid))
        if rec.oos_eval_cases < 4:
            continue
        if cfg.enable_prequential_gate:
            # Only apply if challenger has already been accepted by prequential gate!
            if not rec.accepted_profile:
                continue
            for code, p_new in rec.accepted_profile.items():
                col = hmap_node.get(hvocab_stream[code]) if 0 <= code < len(hvocab_stream) else None
                if col is None:
                    continue
                if col < cal.shape[1]:
                    cal[idx, col] = p_new
            continue
        n_c = float(sizes[idx])
        omega = cfg.oos_herb_weight
        for code, fp in rec.oos_herb_fp.items():
            if code >= len(hvocab_stream):
                continue
            col = hmap_node.get(hvocab_stream[code])
            if col is None:
                continue
            if cfg.e_noncore_only and base_top30[idx, col] <= 0.0:
                continue
            tp = rec.oos_herb_tp.get(code, 0)
            cal[idx, col] = (n_c * probs[idx, col] + omega * tp) / max(1e-6, n_c + omega * (tp + fp))
        if cfg.oos_fn_boost > 0.0 and rec.oos_eval_cases >= 6:
            for code, fn in rec.oos_herb_fn.items():
                if fn < 3 or code >= len(hvocab_stream):
                    continue
                col = hmap_node.get(hvocab_stream[code])
                if col is None:
                    continue
                if cfg.e_noncore_only and base_top30[idx, col] <= 0.0:
                    continue
                cal[idx, col] = min(1.0, cal[idx, col] + cfg.oos_fn_boost * (fn / float(rec.oos_eval_cases)))
    if cfg.e_noncore_only:
        # Preserve each card's total nonresident herb mass exactly while leaving
        # prefix-resident herbs untouched.
        n_prefix = max(1, len(node.s.herbs))
        stream_hmap = getattr(node.s, "hmap", {})
        stream_df = getattr(node.s, "df", [])
        noncore = np.ones(cal.shape[1], dtype=bool)
        for col, herb in enumerate(node.vocab):
            code = stream_hmap.get(herb)
            if code is not None and code < len(stream_df):
                noncore[col] = float(stream_df[code]) / float(n_prefix) < 0.4
        resident = ~noncore
        for idx in range(cal.shape[0]):
            # Keep the v2 display support fixed: no new herb enters the card's
            # 30-slot ballot and resident values remain exactly at baseline.
            cal[idx, resident] = base_top30[idx, resident]
            cal[idx, noncore & (base_top30[idx] <= 0.0)] = 0.0
            old_mass = float(np.sum(base_top30[idx, noncore]))
            new_mass = float(np.sum(cal[idx, noncore]))
            if new_mass > 1e-12:
                cal[idx, noncore] *= old_mass / new_mass
            else:
                cal[idx, noncore] = base_top30[idx, noncore]
    cand = rank(cal, 30)
    out = np.zeros_like(cal)
    np.put_along_axis(out, cand, np.take_along_axis(cal, cand, 1), 1)
    if cfg.e_noncore_only:
        for idx in range(out.shape[0]):
            old_mass = float(np.sum(base_top30[idx, noncore]))
            new_mass = float(np.sum(out[idx, noncore]))
            if new_mass > 1e-12:
                out[idx, noncore] *= old_mass / new_mass
            else:
                out[idx, noncore] = base_top30[idx, noncore]
    return out


def _b_norm_secondary_scores(
    base_scores: np.ndarray,
    eb_secondary: np.ndarray,
    eb_pair: np.ndarray,
    primary_score: float,
) -> np.ndarray:
    """S3.0b B_norm: scale unit-utility evidence by primary score and clip it."""
    return np.asarray(base_scores, dtype=np.float64) + max(float(primary_score), 0.05) * np.clip(
        np.asarray(eb_secondary, dtype=np.float64) + np.asarray(eb_pair, dtype=np.float64),
        -0.35,
        0.35,
    )


def route_and_predict_v3(
    node: Node,
    cards,
    ledger: SkillGrowthLedger,
    cfg: V3Config,
    *,
    q_sparse=None,
    measure_timing: bool = False,
    bundle: Mapping[str, Any] | None = None,
    residual_adapter: PrefixResidualAdapter | None = None,
) -> dict[str, Any]:
    """Label-blind ArchSkill v3 routing & zero-API prescription prediction on queries."""
    q_eff = node.q if q_sparse is None else q_sparse
    bundle = bundle or _build_eb_damr_4_operator(
        node, cards, gamma=cfg.gamma, max_k=cfg.max_sub_k, min_sub_size=cfg.min_sub_size
    )
    c = int(bundle["c"])
    uids = [int(card.uid) for card in cards]
    card_sy = bundle["card_sy"]

    # Optional counterfactual negative-boundary guard matrices
    use_neg = cfg.eta_neg_boundary > 0.0
    if use_neg:
        m_pos_t, m_neg_t, neg_w = _build_neg_boundary_matrices(node, cards, ledger, cfg)
    else:
        m_pos_t = m_neg_t = neg_w = None

    # Precompute O(C) card quality priors, secondary deltas, and probation penalties
    eb_q = np.array([ledger.peek(u).eb_shapley(cfg.eb_m_card) for u in uids], dtype=np.float64)
    eb_sec = np.array([ledger.peek(u).eb_secondary_delta(cfg.eb_m_card) for u in uids], dtype=np.float64)
    prob_pen = np.array(
        [cfg.probation_penalty if (cfg.enable_demotion and ledger.peek(u).status == "probation") else 0.0 for u in uids],
        dtype=np.float64,
    )

    top30 = _build_calibrated_top30(node, cards, bundle["top30"], bundle["cy_raw"], bundle["sizes"], ledger, cfg)

    def select_batch(q_sub):
        base = _score_eb_damr_4(q_sub, bundle)
        eff = base.copy()
        if residual_adapter is not None:
            residual_adapter.sync(cards)
            eff += residual_adapter.score_delta(q_sub, base, width=len(node.words))
        if cfg.alpha_quality != 0.0:
            eff += cfg.alpha_quality * eb_q[None, :]
        if cfg.enable_demotion:
            eff -= prob_pen[None, :]
        if use_neg:
            sim_neg = (q_sub @ m_neg_t).toarray().astype(np.float64, copy=False)
            sim_pos = (q_sub @ m_pos_t).toarray().astype(np.float64, copy=False)
            excess_neg = np.maximum(0.0, sim_neg - sim_pos) * neg_w[None, :]
            eff -= cfg.eta_neg_boundary * excess_neg

        n_q = eff.shape[0]
        top_ids = np.zeros((n_q, 2), dtype=np.int32)
        top_wts = np.zeros((n_q, 2), dtype=np.float32)
        k_used = np.full(n_q, 2, dtype=np.int32)

        for row_i in range(n_q):
            row = eff[row_i]
            # Primary card A
            a_idx = int(np.argmax(row))
            s_a = float(row[a_idx])
            if c < 2:
                top_ids[row_i] = [a_idx, a_idx]
                top_wts[row_i] = [1.0, 0.0]
                k_used[row_i] = 1
                continue

            # Secondary card B given primary A
            sec_scores = row.copy()
            sec_scores[a_idx] = -1e18
            if cfg.beta_pair != 0.0 or cfg.adaptive_k or cfg.soft_secondary_gate or cfg.b_norm_secondary:
                pair_row = np.fromiter(
                    (ledger.pair_eb_delta(uids[a_idx], uids[j]) if j != a_idx else 0.0 for j in range(c)),
                    dtype=np.float64,
                    count=c,
                )
            else:
                pair_row = np.zeros(c, dtype=np.float64)
            if cfg.b_norm_secondary:
                sec_scores = _b_norm_secondary_scores(sec_scores, eb_sec, pair_row, s_a)
            else:
                if cfg.alpha_secondary != 0.0:
                    sec_scores += cfg.alpha_secondary * eb_sec
                if cfg.beta_pair != 0.0:
                    sec_scores += cfg.beta_pair * pair_row
            if cfg.synergy_diversity_lam != 0.0:
                sec_scores -= cfg.synergy_diversity_lam * card_sy[a_idx]

            b_idx = int(np.argmax(sec_scores))
            s_b_raw = float(row[b_idx])
            p_delta = float(pair_row[b_idx])
            b_sec_delta = float(eb_sec[b_idx])

            w_a = max(0.0001, s_a)
            w_b = max(0.0001, s_b_raw)

            abstain = False
            if cfg.adaptive_k:
                ratio = s_b_raw / max(1e-6, s_a) if s_a > 0 else 0.0
                if (
                    ratio < cfg.min_secondary_ratio
                    or p_delta < cfg.conflict_abstain_thr
                    or b_sec_delta < cfg.secondary_abstain_thr
                ):
                    abstain = True

            if abstain:
                top_ids[row_i] = [a_idx, b_idx]
                top_wts[row_i] = [w_a, 0.0]
                k_used[row_i] = 1
            else:
                if cfg.soft_secondary_gate:
                    # Smoothly scale B's vote weight by empirical secondary + pair delta
                    sig_in = cfg.soft_gate_kappa * (p_delta + 0.5 * b_sec_delta)
                    gate = 2.0 / (1.0 + math.exp(-max(-10.0, min(10.0, sig_in))))
                    # gate in (0, 2), centered at 1.0 when zero evidence
                    w_b = max(0.0, w_b * gate)
                top_ids[row_i] = [a_idx, b_idx]
                top_wts[row_i] = [w_a, w_b]
                k_used[row_i] = 2

        return top_ids, top_wts, k_used, eff, base

    ids, wts, k_used, effective_scores, base_scores = select_batch(q_eff)

    # Weighted votes using top30 (when w_b == 0.0, pure Top-1 card A!)
    n_q = ids.shape[0]
    v_y = top30.shape[1]
    agg = np.zeros((n_q, v_y), dtype=np.float32)
    for row_i in range(n_q):
        wa, wb = float(wts[row_i, 0]), float(wts[row_i, 1])
        agg[row_i] = wa * top30[ids[row_i, 0]]
        if wb > 0.0:
            agg[row_i] += wb * top30[ids[row_i, 1]]
    preds = list15(agg)

    timing = {"samples": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    if measure_timing and n_q > 1:
        samples = []
        for i in range(min(65, n_q)):
            t0 = perf_counter_ns()
            select_batch(q_eff[i])
            dt_ms = (perf_counter_ns() - t0) / 1e6
            if i:
                samples.append(dt_ms)
        if samples:
            timing = {
                "samples": len(samples),
                "mean_ms": float(np.mean(samples)),
                "p50_ms": float(np.median(samples)),
                "p95_ms": float(np.percentile(samples, 95)),
            }

    return {
        "indices": ids.tolist(),
        "weights": wts.tolist(),
        "k_used": k_used.tolist(),
        "top1_rate": round(float(np.mean(k_used == 1)), 4),
        "pred": preds,
        "base_scores": base_scores,
        "effective_scores": effective_scores,
        "timing": timing,
        "c": c,
    }


class ArchSkillV3Stream:
    """Strictly prefix-causal online stream running LOO-OSL v2A + Counterfactual Shapley Ledger.

    Guarantee: For every replay block [t0, t1), routing and 4-state counterfactual
    attribution use ONLY state built from `train[:t0]` (before ANY case in [t0, t1)
    is observed/absorbed into cards or `df`).
    """

    def __init__(
        self,
        *,
        n0: int,
        policy: PolicyV2,
        v3_cfg: V3Config,
        k: int = 30,
    ) -> None:
        self.n0 = int(n0)
        self.policy = policy
        self.cfg = v3_cfg
        self.state = IncrementalV2(n0=n0, arm="v2A", k=k, policy=policy)
        self.ledger = SkillGrowthLedger(v3_cfg)
        self.residual_adapter = (
            PrefixResidualAdapter(
                v3_cfg.residual_mode,
                max_features_per_card=v3_cfg.pa_max_features_per_card,
                decay=v3_cfg.pa_decay,
                top_k=v3_cfg.pa_top_k,
                margin=v3_cfg.pa_margin,
                min_regret=v3_cfg.pa_min_regret,
            )
            if v3_cfg.residual_mode != "none" else None
        )
        self._last_event_idx = 0
        self.prequential_sums = {"nc_f1": 0.0, "f1": 0.0, "p5": 0.0, "n": 0.0}

    def _sync_lineage_events(self) -> None:
        while self._last_event_idx < len(self.state.events):
            ev = self.state.events[self._last_event_idx]
            self._last_event_idx += 1
            op = ev.get("op")
            if op == "split":
                self.ledger.register_split(int(ev["parent"]), [int(x) for x in ev["children"]])
            elif op == "refine":
                self.ledger.register_refine(int(ev["uid"]))
            elif op in ("add", "init"):
                uids = ev.get("uids") or ev.get("children") or ([ev["uid"]] if "uid" in ev else [])
                for uid in uids:
                    self.ledger.register_card(int(uid), n=int(ev.get("n", len(self.state.herbs))), origin=op)
        if self.residual_adapter is not None:
            self.residual_adapter.sync(self.state.cards)

    def _propose_oos_revisions(self, node: Node, bundle: Mapping[str, Any]) -> None:
        """For prequential gate mode: propose OOS-calibrated challenger profiles on drifted cards."""
        if not self.cfg.enable_prequential_gate or self.cfg.oos_herb_weight <= 0.0:
            return
        cy_raw = bundle["cy_raw"]
        sizes = bundle["sizes"]
        probs = cy_raw / np.maximum(sizes[:, None], 1.0)
        hmap_node = node.code
        hvocab = self.state.hvocab
        omega = self.cfg.oos_herb_weight
        for idx, card in enumerate(self.state.cards):
            rec = self.ledger.get(int(card.uid))
            if rec.validation_status == "pending" or rec.oos_eval_cases < 8:
                continue
            # Propose challenger only when card has meaningful negative OOS evidence
            if rec.negative_contribution < 3:
                continue
            n_c = float(sizes[idx])
            chall: dict[int, float] = {}
            for code, fp in rec.oos_herb_fp.items():
                if code >= len(hvocab):
                    continue
                col = hmap_node.get(hvocab[code])
                if col is None:
                    continue
                tp = rec.oos_herb_tp.get(code, 0)
                if tp + fp < 3:
                    continue
                p_new = (n_c * probs[idx, col] + omega * tp) / max(1e-6, n_c + omega * (tp + fp))
                if abs(p_new - probs[idx, col]) >= 0.03:
                    # Stable IncrementalV2 herb code; Node's transient column order can change later.
                    chall[code] = float(p_new)
            if chall:
                self.ledger.propose_revision(
                    int(card.uid), chall, trigger_n=len(self.state.herbs),
                    description=f"OOS precision challenger with {len(chall)} herb probability changes",
                )

    def prepare_unseen_block(
        self,
        block_rows: Sequence[Mapping[str, Any]],
        *,
        node: Node | None = None,
        bundle: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Freeze all routes and counterfactual candidates before any block label read."""
        if not block_rows or self.state.initializations == 0 or len(self.state.cards) < 2:
            return None
        texts = [str(r["text"]) for r in block_rows]
        node = node or Node(self.state, texts)
        bundle = bundle or _build_eb_damr_4_operator(
            node, self.state.cards,
            gamma=self.cfg.gamma, max_k=self.cfg.max_sub_k, min_sub_size=self.cfg.min_sub_size,
        )
        r_out = route_and_predict_v3(
            node, self.state.cards, self.ledger, self.cfg, bundle=bundle,
            residual_adapter=self.residual_adapter,
        )
        top30 = _build_calibrated_top30(
            node, self.state.cards, bundle["top30"], bundle["cy_raw"], bundle["sizes"], self.ledger, self.cfg
        )
        n_prev = max(1, len(self.state.herbs))
        prefix_core_names = {
            self.state.hvocab[c] for c, d in enumerate(self.state.df) if (d / float(n_prev)) >= 0.4
        }
        core_node_codes = {node.code[h] for h in prefix_core_names if h in node.code}
        pop_order = sorted(range(len(self.state.df)), key=lambda c: (-self.state.df[c], self.state.hvocab[c]))
        empty_node_codes = [
            node.code[self.state.hvocab[c]] for c in pop_order if self.state.hvocab[c] in node.code
        ][:15]
        card_top15_node = list15(top30)
        node_to_stream = [self.state.hmap.get(h, -1) for h in node.vocab]
        card_top15_stream = [
            [node_to_stream[col] for col in row if node_to_stream[col] >= 0]
            for row in card_top15_node
        ]
        self._propose_oos_revisions(node, bundle)
        return {
            "node": node,
            "bundle": bundle,
            "r_out": r_out,
            "top30": top30,
            "n_prev": n_prev,
            "core_node_codes": core_node_codes,
            "empty_node_codes": empty_node_codes,
            "card_top15_node": card_top15_node,
            "card_top15_stream": card_top15_stream,
        }

    def _replay_unseen_block(
        self,
        block_rows: Sequence[Mapping[str, Any]],
        *,
        node: Node | None = None,
        bundle: Mapping[str, Any] | None = None,
        prepared: Mapping[str, Any] | None = None,
    ) -> None:
        """Reveal/update a block whose complete routes were frozen by ``prepare_unseen_block``."""
        if prepared is None:
            prepared = self.prepare_unseen_block(block_rows, node=node, bundle=bundle)
        if prepared is None:
            return
        texts = [str(r["text"]) for r in block_rows]
        node = prepared["node"]
        bundle = prepared["bundle"]
        r_out = prepared["r_out"]
        n_prev = prepared["n_prev"]
        core_node_codes = prepared["core_node_codes"]
        empty_node_codes = prepared["empty_node_codes"]
        card_top15_node = prepared["card_top15_node"]
        card_top15_stream = prepared["card_top15_stream"]

        for b_idx, row in enumerate(block_rows):
            if row.get("split", "train") != "train":
                raise ValueError("ArchSkillV3Stream replay accepts train split only")
            a_idx, b_card_idx = r_out["indices"][b_idx]
            wa, wb = float(r_out["weights"][b_idx][0]), float(r_out["weights"][b_idx][1])
            uid_a = int(self.state.cards[a_idx].uid)
            uid_b = int(self.state.cards[b_card_idx].uid)

            gold_herbs = set(row["herbs"])
            gold_node_codes = {node.code[h] for h in gold_herbs if h in node.code}
            # Include unseen herbs as distinct negative sentinel IDs so denominator is 100% exact!
            unseen_offset = len(node.vocab) + 1
            for u_i, h in enumerate(sorted(gold_herbs)):
                if h not in node.code:
                    gold_node_codes.add(unseen_offset + u_i)

            # 4-state counterfactual predictions: {empty, A, B, A+B}
            pred_a = card_top15_node[a_idx]
            pred_b = card_top15_node[b_card_idx]
            # A+B is the actual routed prediction, including an adaptive Top-1 abstention.
            pred_ab = r_out["pred"][b_idx]

            nc_0, f1_0 = _score_herbs_fast(empty_node_codes, gold_node_codes, core_node_codes)
            nc_a, f1_a = _score_herbs_fast(pred_a, gold_node_codes, core_node_codes)
            nc_b, f1_b = _score_herbs_fast(pred_b, gold_node_codes, core_node_codes)
            nc_ab, f1_ab = _score_herbs_fast(pred_ab, gold_node_codes, core_node_codes)
            self.prequential_sums["nc_f1"] += nc_ab
            self.prequential_sums["f1"] += f1_ab
            self.prequential_sums["p5"] += len(set(pred_ab[:5]) & gold_node_codes) / 5.0
            self.prequential_sums["n"] += 1.0

            u0, ua, ub, uab = (nc_0, nc_a, nc_b, nc_ab) if self.cfg.utility_metric == "nc_f1" else (f1_0, f1_a, f1_b, f1_ab)

            # Prefix-vocabulary symptom tokens for this unseen case (no mutation of self.state.lex!)
            tok_ids = [self.state.lex[t] for t in terms(texts[b_idx]) if t in self.state.lex]
            gold_stream_codes = {self.state.hmap[h] for h in gold_herbs if h in self.state.hmap}

            self.ledger.record_attribution(
                uid_a=uid_a,
                uid_b=uid_b,
                u_empty=u0,
                u_a=ua,
                u_b=ub,
                u_ab=uab,
                f1_empty=f1_0,
                f1_a=f1_a,
                f1_b=f1_b,
                f1_ab=f1_ab,
                case_tokens=tok_ids,
                pred_a_codes=card_top15_stream[a_idx],
                pred_b_codes=card_top15_stream[b_card_idx],
                gold_codes=gold_stream_codes,
            )

            # Prequential Champion-vs-Challenger Gate evaluation on unseen block case
            if self.cfg.enable_prequential_gate:
                for c_idx, uid, u_champ in ((a_idx, uid_a, ua), (b_card_idx, uid_b, ub)):
                    rec = self.ledger.get(uid)
                    if rec.validation_status == "pending" and rec.pending_profile:
                        chall_vec = bundle["top30"][c_idx].copy()
                        for code, val in rec.pending_profile.items():
                            col = node.code.get(self.state.hvocab[code]) if 0 <= code < len(self.state.hvocab) else None
                            if col is None:
                                continue
                            if col < len(chall_vec):
                                chall_vec[col] = val
                        pred_chall = np.argsort(-chall_vec, kind="stable")[:15].tolist()
                        nc_ch, f1_ch = _score_herbs_fast(pred_chall, gold_node_codes, core_node_codes)
                        u_ch = nc_ch if self.cfg.utility_metric == "nc_f1" else f1_ch
                        self.ledger.gate_observe(
                            uid,
                            champion_utility=u_champ,
                            challenger_utility=u_ch,
                            decision_n=n_prev + b_idx + 1,
                            window=self.cfg.gate_window,
                            min_gain=self.cfg.gate_min_gain,
                        )

        if self.residual_adapter is not None:
            self.residual_adapter.update_block(
                node=node,
                cards=self.state.cards,
                base_scores=r_out["base_scores"],
                effective_scores=r_out["effective_scores"],
                indices=r_out["indices"],
                card_top15=card_top15_node,
                block_rows=block_rows,
                core_node_codes=core_node_codes,
            )

    def advance_to(self, train_rows: Sequence[Mapping[str, Any]], target_n: int) -> dict[str, Any]:
        """Advance stream strictly prefix-causally to `target_n` with counterfactual replay."""
        cur = len(self.state.herbs)
        if target_n < cur:
            raise ValueError(f"cannot rewind stream from {cur} to {target_n}")

        # First bootstrap up to n0 without replay (library doesn't exist until n0).
        if cur < self.n0:
            boot_end = min(target_n, self.n0)
            for r in train_rows[cur:boot_end]:
                self.state.observe(str(r["text"]), r["herbs"], str(r.get("split", "train")))
            self._sync_lineage_events()
            cur = len(self.state.herbs)

        # Then process in strictly causal blocks: replay unseen block BEFORE observe()!
        blk = max(1, int(self.cfg.replay_block))
        while cur < target_n:
            nxt = min(target_n, cur + blk)
            batch = train_rows[cur:nxt]
            self._replay_unseen_block(batch)
            for r in batch:
                self.state.observe(str(r["text"]), r["herbs"], str(r.get("split", "train")))
            self._sync_lineage_events()
            cur = nxt

        self.state.flush_pool()
        self._sync_lineage_events()
        return self.state.audit()

    def evaluate_val(
        self,
        val_rows: Sequence[Mapping[str, Any]],
        *,
        override_cfg: V3Config | None = None,
        measure_timing: bool = False,
        node: Node | None = None,
        bundle: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate on held-out val rows using ONLY frozen prefix state + Growth Ledger."""
        cfg = override_cfg or self.cfg
        val_texts = [str(r["text"]) for r in val_rows]
        node = node or Node(self.state, val_texts)
        bundle = bundle or _build_eb_damr_4_operator(
            node, self.state.cards, gamma=cfg.gamma, max_k=cfg.max_sub_k, min_sub_size=cfg.min_sub_size
        )
        r_out = route_and_predict_v3(
            node, self.state.cards, self.ledger, cfg,
            measure_timing=measure_timing, bundle=bundle,
            residual_adapter=self.residual_adapter,
        )

        # Score against 40% resident herbs computed strictly on training prefix
        n_tr = max(1, len(self.state.herbs))
        core_names = {self.state.hvocab[c] for c, d in enumerate(self.state.df) if (d / float(n_tr)) >= 0.4}
        core_node = {node.code[h] for h in core_names if h in node.code}

        ncs, f1s, p5s = [], [], []
        for idx, row in enumerate(val_rows):
            gold_herbs = set(row["herbs"])
            gold_node = {node.code[h] for h in gold_herbs if h in node.code}
            unseen_off = len(node.vocab) + 1
            for u_i, h in enumerate(sorted(gold_herbs)):
                if h not in node.code:
                    gold_node.add(unseen_off + u_i)
            pred = r_out["pred"][idx]
            nc, f1 = _score_herbs_fast(pred, gold_node, core_node)
            p5 = len(set(pred[:5]) & gold_node) / 5.0
            ncs.append(nc)
            f1s.append(f1)
            p5s.append(p5)

        return {
            "nc_f1@15": round(float(np.mean(ncs)) * 100.0, 2),
            "f1@15": round(float(np.mean(f1s)) * 100.0, 2),
            "p@5": round(float(np.mean(p5s)) * 100.0, 2),
            "top1_rate": r_out["top1_rate"],
            "n_cards": r_out["c"],
            "timing": r_out["timing"],
            "per_case_nc": ncs,
            "per_case_f1": f1s,
        }

    def export_growth_ledgers(self) -> list[dict[str, Any]]:
        inv_lex = {idx: tok for tok, idx in self.state.lex.items()}
        active_uids = [int(c.uid) for c in self.state.cards]
        return self.ledger.synthesize_rule_reflections(
            active_uids, inv_lex=inv_lex, hvocab=self.state.hvocab
        )
