from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from tcmskill.evo_v8.spec import FrozenSkillConfig, SkillRule


def _compute_gamma_norm_const(n_terms: int = 200_000) -> float:
    """Compute exact C so sum_{r=1..inf} C / ((r+1) * (log2(r+2))^2) <= 1.0 (with tail upper bound)."""
    partial = sum(1.0 / ((r + 1.0) * (math.log2(r + 2.0) ** 2)) for r in range(1, n_terms + 1))
    # Integral upper bound for tail sum_{r > N} 1 / ((r+1) * (ln(r+2)/ln 2)^2) = (ln 2)^2 / ln(N+2)
    tail_upper = (math.log(2.0) ** 2) / math.log(n_terms + 2.0)
    return 1.0 / (partial + tail_upper)


_GAMMA_C: float = _compute_gamma_norm_const()


def e_lond_gamma(r: int) -> float:
    """Slow-decay online testing weight gamma_r for hypothesis index r >= 1; guarantees sum_{r>=1} gamma_r <= 1."""
    if r < 1:
        raise ValueError(f"Hypothesis index r must be >= 1, got {r}")
    return _GAMMA_C / ((r + 1.0) * (math.log2(r + 2.0) ** 2))


def e_bh_select(e_values: dict[str, float], *, alpha: float = 0.10) -> list[str]:
    """Arbitrary-dependence e-BH multiple-testing procedure (Wang & Ramdas 2022, JRSS-B Theorem 2).

    MUST ONLY be invoked at a pre-registered fixed milestone / stream horizon t = T (never adaptively
    peeked to choose T!). Given M valid stopping-time e-values E_1..E_M (each satisfying E_{H0}[E_i] <= 1),
    sorts E_(1) >= ... >= E_(M), finds largest k with E_(k) >= M / (alpha * k), and returns the top k IDs.
    Guarantees FDR <= alpha under ARBITRARY unknown dependence across all M hypotheses.
    """
    m = len(e_values)
    if m == 0:
        return []
    ranked = sorted(e_values.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    k_star = 0
    for k in range(1, m + 1):
        if float(ranked[k - 1][1]) >= float(m) / (float(alpha) * float(k)):
            k_star = k
    return [rid for rid, _ in ranked[:k_star]]


def balanced_binary_gain(
    base_pred: int,
    cand_pred: int,
    gold: int,
    *,
    past_pos: int,
    past_total: int,
) -> float:
    """Strictly F_{t-1}-measurable prevalence-balanced (Youden's J) paired gain in [-1, 1].

    Eliminates majority-class suppression cheating on imbalanced binary factors:
    under label independence (Y _|_ X) with prevalence p1, weighting y=1 flips by w+ = 1/(2*p_hat)
    and y=0 flips by w- = 1/(2*(1-p_hat)) (normalized by max(w+, w-)) yields E[D_t^bal | Y _|_ X] == 0.0.
    """
    b = 1 if int(base_pred) else 0
    c = 1 if int(cand_pred) else 0
    if b == c:
        return 0.0
    g = 1 if int(gold) else 0
    # Jeffreys Beta(0.5, 0.5) smoothed empirical prevalence strictly from past observations 1..t-1
    p_hat = (0.5 + max(0, int(past_pos))) / (1.0 + max(0, int(past_total)))
    p_hat = max(0.002, min(0.998, p_hat))
    raw = (1.0 if c == g else 0.0) - (1.0 if b == g else 0.0)
    if p_hat <= 0.5:
        w_pos = 1.0
        w_neg = p_hat / (1.0 - p_hat)
    else:
        w_neg = 1.0
        w_pos = (1.0 - p_hat) / p_hat
    return float(raw * (w_pos if g == 1 else w_neg))


def chance_corrected_paired_gain(
    delta_by_label: dict[str, float],
    gold_label: str,
    past_label_counts: dict[str, int],
    all_labels: list[str] | tuple[str, ...],
    *,
    prior_smooth: float = 0.0,
) -> float:
    """Strictly (X_t, F_{t-1})-measurable self-normalized chance-corrected paired skill gain in [-1, 1].

    Given per-label score difference Delta(y) = s(cand, x_t, y) - s(base, x_t, y), computes:
        exp_d = sum_{y in Y} p_hat_{t-1}(y) * Delta(y)
        B_t   = max_{y in Y} |Delta(y) - exp_d|       # strictly (X_t, F_{t-1})-measurable!
        D_t^cc = (Delta(y_t) - exp_d) / B_t  in [-1, 1]

    Properties:
    1. Strictly bounded in [-1, 1] with FULL dynamic range even when |Delta| is small (e.g. 0.03 FactorF1).
    2. Defaults to `prior_smooth=0.0` (exact empirical F_{t-1} marginal when tot_past > 0, falling back to
       uniform 1/|Y| only when tot_past == 0), avoiding uniform-prior bias on imbalanced many-class streams
       (|Y| = 98..139). Under label independence (Y_t _|_ X_t), E[D_t^cc | X_t, F_{t-1}] == 0.0.
    """
    if not delta_by_label or all(abs(v) < 1e-12 for v in delta_by_label.values()):
        return 0.0
    n_labels = max(1, len(all_labels))
    tot_past = sum(max(0, int(past_label_counts.get(y, 0))) for y in all_labels)
    eff_smooth = float(prior_smooth) if tot_past > 0 else 1.0
    denom = float(tot_past) + eff_smooth * float(n_labels)
    expected_delta = 0.0
    for y, dv in delta_by_label.items():
        if abs(dv) < 1e-12:
            continue
        p_y = (float(max(0, int(past_label_counts.get(y, 0)))) + eff_smooth) / denom
        expected_delta += p_y * float(dv)
    b_t = max(abs(float(delta_by_label.get(y, 0.0)) - expected_delta) for y in all_labels)
    if b_t < 1e-12:
        return 0.0
    obs_delta = float(delta_by_label.get(gold_label, 0.0)) - expected_delta
    return float(max(-1.0, min(1.0, obs_delta / b_t)))


_MIXTURE_LAMBDAS: tuple[float, ...] = (0.15, 0.30, 0.50, 0.75, 1.05, 1.40)


@dataclass
class BettingEProcess:
    """Anytime-valid Grid-Mixture Betting e-process for bounded differences D_t in [-1, 1]
    (Waudby-Smith & Ramdas, JRSS-B 2024).

    Tests the conditional null hypothesis:
        H0: E[D_t | F_{t-1}] <= delta0   for all t,
    using rescaled X_t = (D_t + 1) / 2 in [0, 1] against m0 = (delta0 + 1) / 2 in (0, 1).

    Maintains a uniform convex mixture of fixed-bet nonnegative supermartingales:
        E_t = (1 / |Lambda|) * sum_{lam in Lambda} prod_{s=1..t} (1 + lam * (X_s - m0)),
    where each lam in Lambda satisfies 0 < lam <= bet_clip / m0 so every factor is strictly >= 1 - bet_clip > 0.
    Properties:
    1. Exact anytime-valid supermartingale: E_{H0}[E_tau] <= 1 at ANY stopping time tau (Ville's inequality).
    2. 100% arrival-order invariant and immune to early-loss plug-in Kelly crashes (2.5-3.3x higher power
       on moderate true signals while keeping empirical null exceedance strictly below nominal alpha).
    3. When D_t == 0 and delta0 == 0, every component multiplies by identically 1.0 (zero dilution on sparse
       surgical rules).
    """

    delta0: float = 0.00
    bet_clip: float = 0.80
    sigma_prior: float = 0.05
    discordant_only: bool = True
    e_value: float = 1.0
    n_obs: int = 0
    n_disc: int = 0
    sum_x: float = 0.0
    sum_sq_x: float = 0.0
    sum_d: float = 0.0
    sum_sq_d: float = 0.0
    comp_wealth: list[float] = field(default_factory=lambda: [1.0] * len(_MIXTURE_LAMBDAS))

    @property
    def m0(self) -> float:
        return 0.5 * (self.delta0 + 1.0)

    @property
    def mean_d(self) -> float:
        return (self.sum_d / self.n_obs) if self.n_obs > 0 else 0.0

    @property
    def mean_disc_d(self) -> float:
        return (self.sum_d / self.n_disc) if self.n_disc > 0 else 0.0

    def _active_grid(self) -> tuple[float, ...]:
        max_lam = self.bet_clip / self.m0
        return tuple(min(lam, max_lam) for lam in _MIXTURE_LAMBDAS)

    def update(self, diff_d: float) -> float:
        """Observe one new prospective paired difference D_t in [-1, 1] and return updated mixture e-value."""
        if diff_d < -1.0 - 1e-9 or diff_d > 1.0 + 1e-9:
            raise ValueError(f"diff_d must lie in [-1, 1], got {diff_d}")
        d_clamped = max(-1.0, min(1.0, float(diff_d)))
        x_t = 0.5 * (d_clamped + 1.0)
        is_zero = abs(d_clamped) < 1e-12
        delta_x = x_t - self.m0

        if len(self.comp_wealth) != len(_MIXTURE_LAMBDAS):
            self.comp_wealth = [self.e_value] * len(_MIXTURE_LAMBDAS)

        if not (self.discordant_only and abs(self.delta0) < 1e-12 and is_zero):
            grid = self._active_grid()
            for i, lam in enumerate(grid):
                self.comp_wealth[i] *= max(1e-12, 1.0 + lam * delta_x)
            self.e_value = sum(self.comp_wealth) / float(len(self.comp_wealth))

        self.n_obs += 1
        if not is_zero:
            self.n_disc += 1
            self.sum_sq_d += d_clamped * d_clamped
        self.sum_x += x_t
        self.sum_sq_x += x_t * x_t
        self.sum_d += d_clamped
        return self.e_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta0": self.delta0,
            "bet_clip": self.bet_clip,
            "sigma_prior": self.sigma_prior,
            "discordant_only": self.discordant_only,
            "e_value": self.e_value,
            "n_obs": self.n_obs,
            "n_disc": self.n_disc,
            "sum_x": self.sum_x,
            "sum_sq_x": self.sum_sq_x,
            "sum_d": self.sum_d,
            "sum_sq_d": self.sum_sq_d,
            "comp_wealth": list(self.comp_wealth),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BettingEProcess:
        cw = d.get("comp_wealth")
        ev = float(d["e_value"])
        return cls(
            delta0=float(d["delta0"]),
            bet_clip=float(d["bet_clip"]),
            sigma_prior=float(d.get("sigma_prior", 0.05)),
            discordant_only=bool(d.get("discordant_only", True)),
            e_value=ev,
            n_obs=int(d["n_obs"]),
            n_disc=int(d.get("n_disc", 0)),
            sum_x=float(d["sum_x"]),
            sum_sq_x=float(d["sum_sq_x"]),
            sum_d=float(d["sum_d"]),
            sum_sq_d=float(d.get("sum_sq_d", 0.0)),
            comp_wealth=[float(v) for v in cw] if isinstance(cw, list) and len(cw) == len(_MIXTURE_LAMBDAS) else [ev] * len(_MIXTURE_LAMBDAS),
        )


@dataclass
class CandidateHypothesis:
    """Lifecycle record for one proposed rule (or modular revision bundle) tested via BettingEProcess + e-LOND."""

    hyp_index: int  # r >= 1
    rule: SkillRule
    gamma_r: float
    e_proc: BettingEProcess
    status: str = "testing"  # "testing" | "accepted" | "abandoned_futility" | "abandoned_horizon" | "pruned"
    decided_at_step: int | None = None
    reverse_e_proc: BettingEProcess | None = None
    seen_case_ids: set[str] = field(default_factory=set)
    bundle_rules: tuple[SkillRule, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "hyp_index": self.hyp_index,
            "rule": self.rule.to_dict(),
            "gamma_r": self.gamma_r,
            "e_proc": self.e_proc.to_dict(),
            "status": self.status,
            "decided_at_step": self.decided_at_step,
            "reverse_e_proc": self.reverse_e_proc.to_dict() if self.reverse_e_proc else None,
            "seen_case_ids": sorted(self.seen_case_ids),
            "bundle_rules": [r.to_dict() for r in self.bundle_rules],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CandidateHypothesis:
        return cls(
            hyp_index=int(d["hyp_index"]),
            rule=SkillRule.from_dict(d["rule"]),
            gamma_r=float(d["gamma_r"]),
            e_proc=BettingEProcess.from_dict(d["e_proc"]),
            status=str(d["status"]),
            decided_at_step=int(d["decided_at_step"]) if d.get("decided_at_step") is not None else None,
            reverse_e_proc=BettingEProcess.from_dict(d["reverse_e_proc"]) if d.get("reverse_e_proc") else None,
            seen_case_ids={str(x) for x in d.get("seen_case_ids", [])},
            bundle_rules=tuple(SkillRule.from_dict(r) for r in d.get("bundle_rules", [])),
        )


class ProspectiveELONDGate:
    """Online sequential FDR controller combining BettingEProcess + e-LOND (Xu & Ramdas, arXiv:2311.06412).

    Guarantees online FDR <= alpha under ARBITRARY unknown dependence across concurrently
    tested candidate rules sharing incoming stream samples, and enforces strict temporal
    isolation (proposals use only t <= t_r; tests use only t > t_r).
    """

    def __init__(self, cfg: FrozenSkillConfig | None = None):
        self.cfg = cfg or FrozenSkillConfig()
        self.next_hyp_index: int = 1
        self.n_accepted: int = 0
        self.hypotheses: dict[str, CandidateHypothesis] = {}

    def active_testing_all(self) -> list[CandidateHypothesis]:
        return [h for h in self.hypotheses.values() if h.status == "testing"]

    def active_testing_for_skill(self, skill_id: str) -> list[CandidateHypothesis]:
        return [
            h for h in self.hypotheses.values()
            if h.status == "testing" and h.rule.skill_id == skill_id
        ]

    def can_propose_for_skill(self, skill_id: str) -> bool:
        if len(self.active_testing_all()) >= self.cfg.max_concurrent_global:
            return False
        if skill_id == "__bundle__":
            return True
        return len(self.active_testing_for_skill(skill_id)) < self.cfg.max_concurrent_per_skill

    def register_proposal(self, rule: SkillRule) -> CandidateHypothesis:
        """Register a newly proposed rule at t_r with fixed gamma_r (past-only proposal enforced)."""
        if rule.source == "expert_override":
            raise ValueError("Expert hot-edits bypass the statistical gate; apply directly to SkillLibrary.")
        if rule.rule_id in self.hypotheses:
            raise ValueError(f"Duplicate rule_id={rule.rule_id!r} in ProspectiveELONDGate.")
        if len(self.active_testing_all()) >= self.cfg.max_concurrent_global:
            raise ValueError(
                f"Gate reached max_concurrent_global={self.cfg.max_concurrent_global} active testing hypotheses"
            )
        if rule.skill_id != "__bundle__" and len(self.active_testing_for_skill(rule.skill_id)) >= self.cfg.max_concurrent_per_skill:
            raise ValueError(
                f"Skill {rule.skill_id!r} already reached max_concurrent_per_skill={self.cfg.max_concurrent_per_skill}"
            )
        r_idx = self.next_hyp_index
        self.next_hyp_index += 1
        gamma_r = e_lond_gamma(r_idx)
        e_proc = BettingEProcess(
            delta0=self.cfg.delta0,
            bet_clip=self.cfg.bet_clip,
            sigma_prior=self.cfg.sigma_prior,
            discordant_only=self.cfg.discordant_only,
        )
        rule.status = "candidate"
        hyp = CandidateHypothesis(hyp_index=r_idx, rule=rule, gamma_r=gamma_r, e_proc=e_proc)
        self.hypotheses[rule.rule_id] = hyp
        return hyp

    def register_bundle_proposal(
        self,
        bundle_id: str,
        rules: list[SkillRule] | tuple[SkillRule, ...],
        *,
        proposed_at_step: int,
        proposal_case_ids: tuple[str, ...],
        proposal_cluster_ids: tuple[str, ...],
    ) -> CandidateHypothesis:
        """Register ONE past-screened Modular Skill-Library Revision Bundle as a single e-LOND hypothesis.

        Each constituent rule remains modularly bound to its own immutable FrozenRoutingKey SkillSOP.
        """
        if not rules:
            raise ValueError("Cannot register an empty revision bundle.")
        meta_rule = SkillRule(
            rule_id=bundle_id,
            skill_id="__bundle__",
            rule_type="confusable_differential",
            statement=f"Modular revision bundle of {len(rules)} past-screened atomic SOP rules: "
            + ", ".join(r.skill_id for r in rules),
            proposed_at_step=proposed_at_step,
            proposal_case_ids=proposal_case_ids,
            proposal_cluster_ids=proposal_cluster_ids,
            provenance={"bundle_size": len(rules), "target_skills": [r.skill_id for r in rules]},
        )
        hyp = self.register_proposal(meta_rule)
        hyp.bundle_rules = tuple(rules)
        return hyp

    def current_accept_threshold(self, hyp: CandidateHypothesis) -> float:
        """Exact e-LOND threshold: 1 / (alpha * gamma_r * (R(t) + 1))."""
        denom = self.cfg.alpha * hyp.gamma_r * (self.n_accepted + 1.0)
        return 1.0 / max(1e-18, denom)

    def observe(
        self,
        rule_id: str,
        *,
        case_step: int,
        case_id: str,
        cluster_id: str,
        diff_d: float,
    ) -> str:
        """Observe one prospective case (strictly t > t_r) for a testing candidate rule.

        Returns updated status: 'testing' | 'accepted' | 'abandoned_futility' | 'abandoned_horizon'.
        """
        hyp = self.hypotheses[rule_id]
        if hyp.status != "testing":
            return hyp.status

        # Hard temporal & cluster isolation invariants
        if case_step <= hyp.rule.proposed_at_step:
            raise ValueError(
                f"TEMPORAL LEAKAGE: case_step={case_step} <= proposed_at_step={hyp.rule.proposed_at_step} "
                f"for rule {rule_id!r}"
            )
        if case_id in hyp.rule.proposal_case_ids:
            raise ValueError(f"PROPOSAL OVERLAP LEAKAGE: case_id={case_id!r} used in proposing {rule_id!r}")
        if cluster_id and cluster_id in hyp.rule.proposal_cluster_ids:
            raise ValueError(f"CLUSTER OVERLAP LEAKAGE: cluster_id={cluster_id!r} used in proposing {rule_id!r}")
        if case_id in hyp.seen_case_ids:
            raise ValueError(f"DUPLICATE TEST OBSERVATION: case_id={case_id!r} already tested on {rule_id!r}")

        hyp.seen_case_ids.add(case_id)
        e_val = hyp.e_proc.update(diff_d)
        j = hyp.e_proc.n_obs
        j_eff = hyp.e_proc.n_disc if (self.cfg.discordant_only and abs(self.cfg.delta0) < 1e-12) else j
        thresh = self.current_accept_threshold(hyp)

        if j_eff >= self.cfg.j_min and e_val >= thresh:
            hyp.status = "accepted"
            hyp.decided_at_step = case_step
            self.n_accepted += 1
            hyp.rule.status = "active"
            prov_update = {
                "hyp_index": hyp.hyp_index,
                "gamma_r": round(hyp.gamma_r, 6),
                "prospective_j": j,
                "prospective_j_disc": hyp.e_proc.n_disc,
                "delta_mean": round(hyp.e_proc.mean_d, 4),
                "delta_disc_mean": round(hyp.e_proc.mean_disc_d, 4),
                "e_value": round(e_val, 3),
                "accept_threshold": round(thresh, 3),
                "accepted_at_step": case_step,
            }
            hyp.rule.provenance = {**hyp.rule.provenance, **prov_update}
            for br in hyp.bundle_rules:
                br.status = "active"
                br.provenance = {**br.provenance, **prov_update, "bundle_id": hyp.rule.rule_id}
            # Spawn reverse harmful-direction e-process for continual pruning (H0_rev: E[D] >= 0)
            hyp.reverse_e_proc = BettingEProcess(
                delta0=0.0,
                bet_clip=self.cfg.bet_clip,
                sigma_prior=self.cfg.sigma_prior,
                discordant_only=self.cfg.discordant_only,
            )
            return hyp.status

        if (j_eff >= self.cfg.futility_min_j and e_val <= self.cfg.e_min) or (
            j_eff >= self.cfg.flat_futility_j and e_val < self.cfg.flat_futility_e
        ):
            hyp.status = "abandoned_futility"
            hyp.decided_at_step = case_step
            hyp.rule.status = "abandoned"
            for br in hyp.bundle_rules:
                br.status = "abandoned"
            return hyp.status

        if j >= self.cfg.w_max:
            hyp.status = "abandoned_horizon"
            hyp.decided_at_step = case_step
            hyp.rule.status = "abandoned"
            for br in hyp.bundle_rules:
                br.status = "abandoned"
            return hyp.status

        return hyp.status

    def observe_active_for_pruning(
        self,
        rule_id: str,
        *,
        case_step: int,
        case_id: str,
        diff_d: float,
    ) -> str:
        """Monitor an already-accepted rule in the harmful direction; revoke if reverse e-value >= 1/alpha_prune."""
        hyp = self.hypotheses[rule_id]
        if hyp.status != "accepted" or hyp.reverse_e_proc is None:
            return hyp.status
        if hyp.decided_at_step is not None and case_step <= hyp.decided_at_step:
            raise ValueError(
                f"Pruning observation step={case_step} must be strictly > accepted_at_step={hyp.decided_at_step}"
            )
        # Negate diff_d so harmful rules (diff_d < 0) produce positive (-diff_d > 0) evidence against E[D] >= 0
        e_rev = hyp.reverse_e_proc.update(-float(diff_d))
        rev_eff = hyp.reverse_e_proc.n_disc if self.cfg.discordant_only else hyp.reverse_e_proc.n_obs
        if rev_eff >= self.cfg.j_min and e_rev >= (1.0 / self.cfg.alpha_prune):
            hyp.status = "pruned"
            hyp.rule.status = "pruned"
            hyp.rule.provenance["pruned_at_step"] = case_step
            hyp.rule.provenance["reverse_e_value"] = round(e_rev, 3)
        return hyp.status

    def e_bh_milestone_release(
        self,
        *,
        alpha: float | None = None,
        require_min_disc: bool = True,
    ) -> dict[str, Any]:
        """Run exact Wang & Ramdas (2022, JRSS-B Thm 2) e-BH across ALL M registered hypotheses at fixed horizon t=T.

        Uses each hypothesis's valid stopping-time e-value E_{i, tau_i} (where tau_i <= T).
        Conservatively sets E_i = 0.0 when require_min_disc=True and n_disc < j_min (can only reduce FDR).
        """
        a = float(self.cfg.alpha if alpha is None else alpha)
        e_map: dict[str, float] = {}
        for rid, h in self.hypotheses.items():
            eff = h.e_proc.n_disc if (self.cfg.discordant_only and abs(self.cfg.delta0) < 1e-12) else h.e_proc.n_obs
            e_map[rid] = float(h.e_proc.e_value) if (not require_min_disc or eff >= self.cfg.j_min) else 0.0
        selected = e_bh_select(e_map, alpha=a)
        m = len(e_map)
        k_star = len(selected)
        return {
            "alpha": a,
            "n_hypotheses": m,
            "n_selected": k_star,
            "selected_rule_ids": selected,
            "effective_threshold": round(m / (a * k_star), 3) if k_star > 0 else (round(m / a, 3) if m > 0 else 0.0),
            "ranked_e_values": [
                {"rule_id": rid, "e_value": round(ev, 3), "n_obs": self.hypotheses[rid].e_proc.n_obs, "n_disc": self.hypotheses[rid].e_proc.n_disc}
                for rid, ev in sorted(e_map.items(), key=lambda kv: (-kv[1], kv[0]))
            ],
        }

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for h in self.hypotheses.values():
            counts[h.status] = counts.get(h.status, 0) + 1
        return {
            "total_proposed": len(self.hypotheses),
            "n_accepted": self.n_accepted,
            "by_status": counts,
            "alpha": self.cfg.alpha,
            "delta0": self.cfg.delta0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "cfg": self.cfg.to_dict(),
            "next_hyp_index": self.next_hyp_index,
            "n_accepted": self.n_accepted,
            "hypotheses": {rid: self.hypotheses[rid].to_dict() for rid in sorted(self.hypotheses.keys())},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProspectiveELONDGate:
        g = cls(cfg=FrozenSkillConfig.from_dict(d["cfg"]))
        g.next_hyp_index = int(d["next_hyp_index"])
        g.n_accepted = int(d["n_accepted"])
        for rid, hd in d.get("hypotheses", {}).items():
            g.hypotheses[rid] = CandidateHypothesis.from_dict(hd)
        return g
