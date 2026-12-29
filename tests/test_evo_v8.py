from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tcmskill.evo_v8 import (
    DomainSpec,
    ExecutableGuard,
    FrozenRoutingKey,
    FrozenSkillConfig,
    GoldLeakageError,
    GuardedCaseView,
    HtTRuleLibrary,
    MonolithicACEPlaybook,
    ProspectiveELONDGate,
    SameNCaseRAG,
    SkillEvolutionEngine,
    SkillLibrary,
    SkillRule,
    SkillSOP,
    StreamCase,
    audit_ledgar_lexical_cue,
    balanced_binary_gain,
    chance_corrected_paired_gain,
    check_gepa_environment,
    decode_tcmsd_factors,
    e_bh_select,
    e_lond_gamma,
    evaluate_counterfactual_faithfulness,
    evaluate_expert_hot_edit,
    format_tcmsd_emr_untruncated,
    format_trec_ct_pair_untruncated,
    load_finer139_benchmark,
    load_finer_benchmark,
    load_ledgar_benchmark,
    load_medcalc_benchmark,
    load_tcmsd_benchmark,
    load_trec_ct_benchmark,
)

# =============================================================================
# 1. Mathematical & Statistical Tests: Betting e-Process + e-LOND
# =============================================================================

def test_e_lond_gamma_series_bounded_and_monotone() -> None:
    gammas = [e_lond_gamma(r) for r in range(1, 50_001)]
    assert all(g > 0 for g in gammas)
    assert all(gammas[i] > gammas[i + 1] for i in range(1000))
    # Must strictly satisfy sum_{r>=1} gamma_r <= 1.0
    assert sum(gammas) < 1.0
    with pytest.raises(ValueError):
        e_lond_gamma(0)


def test_betting_e_process_and_elond_empirical_fdr_under_arbitrary_dependence() -> None:
    """Monte Carlo verification (v8.5): online e-LOND AND fixed-milestone e-BH both satisfy FDR <= alpha
    under 100% correlated shared-stream imbalanced nulls; sweet-spot (c=0.80, sigma2=0.05, W=300) achieves
    high recall on sparse +8pp/+10pp rules; flat_futility counts discordant flips j_eff (not total n_obs!)."""
    rng = np.random.default_rng(2025)
    cfg = FrozenSkillConfig(max_concurrent_per_skill=20, max_concurrent_global=20)
    assert (
        cfg.bet_clip == 0.80
        and cfg.sigma_prior == 0.05
        and cfg.delta0 == 0.00
        and cfg.discordant_only
        and cfg.w_max == 500
        and cfg.flat_futility_j == 20
        and cfg.flat_futility_e == 0.80
    )

    # (A) Boundary-null correlated imbalanced suppression stream (p1=0.20, 300 trials x 12 shared hypotheses!)
    from scipy.stats import norm

    n_trials = 300
    n_hyps = 12
    p1 = 0.20
    z_common_all = rng.normal(size=(n_trials, cfg.w_max, 1))
    z_indep_all = rng.normal(size=(n_trials, cfg.w_max, n_hyps))
    flips_all = norm.cdf(0.85 * z_common_all + np.sqrt(1.0 - 0.85**2) * z_indep_all) < 0.15
    y_all = (rng.random((n_trials, cfg.w_max)) < p1).astype(int)

    fdr_elond: list[float] = []
    fdr_ebh: list[float] = []
    for tr in range(n_trials):
        gate = ProspectiveELONDGate(cfg)
        for r in range(1, n_hyps + 1):
            gate.register_proposal(
                SkillRule(
                    rule_id=f"r{r}",
                    skill_id="s_shared",
                    rule_type="exclusion_boundary",
                    statement=f"suppression null rule {r}",
                    proposed_at_step=0,
                )
            )
        past_pos = 0
        past_tot = 0
        for t in range(1, cfg.w_max + 1):
            y_t = int(y_all[tr, t - 1])
            for r in range(1, n_hyps + 1):
                rid = f"r{r}"
                if gate.hypotheses[rid].status != "testing":
                    continue
                cand_pred = 0 if flips_all[tr, t - 1, r - 1] else 1
                d_bal = balanced_binary_gain(1, cand_pred, y_t, past_pos=past_pos, past_total=past_tot)
                gate.observe(rid, case_step=t, case_id=f"c{t}", cluster_id=f"cl{t}", diff_d=d_bal)
            past_tot += 1
            past_pos += y_t
        fdr_elond.append(1.0 if gate.n_accepted > 0 else 0.0)
        fdr_ebh.append(1.0 if gate.e_bh_milestone_release()["n_selected"] > 0 else 0.0)

    assert float(np.mean(fdr_elond)) <= cfg.alpha, f"e-LOND violated FDR: {np.mean(fdr_elond):.4f}"
    assert float(np.mean(fdr_ebh)) <= cfg.alpha, f"e-BH violated FDR: {np.mean(fdr_ebh):.4f}"

    # (B) High power on realistic sparse +10pp AND +8pp rules within W_max=300!
    for p_win, p_loss, min_pow in [(0.12, 0.02, 0.85), (0.11, 0.03, 0.70)]:
        n_pos_trials = 100
        n_pos_accepted = 0
        for _ in range(n_pos_trials):
            gate = ProspectiveELONDGate(cfg)
            gate.register_proposal(
                SkillRule(rule_id="good", skill_id="s1", rule_type="positive_cue", statement="surgical rule", proposed_at_step=0)
            )
            for t in range(1, cfg.w_max + 1):
                u = rng.random()
                d = 1.0 if u < p_win else (-1.0 if u < p_win + p_loss else 0.0)
                st = gate.observe("good", case_step=t, case_id=f"c{t}", cluster_id=f"cl{t}", diff_d=d)
                if st != "testing":
                    break
            if gate.hypotheses["good"].status == "accepted":
                n_pos_accepted += 1
        assert n_pos_accepted / n_pos_trials >= min_pow, (
            f"Low power for ({p_win},{p_loss}): {n_pos_accepted}/{n_pos_trials} < {min_pow}"
        )

    # (C) Verify exact e-BH arithmetic (M=8, 4 true rules at E>=20.0 -> all 4 selected!)
    sel = e_bh_select({"h1": 1.0, "h2": 0.5, "h3": 2.0, "h4": 1.2, "h5": 25.0, "h6": 21.0, "h7": 30.0, "h8": 20.5}, alpha=0.10)
    assert set(sel) == {"h5", "h6", "h7", "h8"}

    # (D) Self-normalized chance-corrected gain has exact ~0 expectation under Y _|_ X AND full O(1) scale even on tiny delta=0.03!
    labels = ["A_major", "B_minor", "C_rare"]
    probs = [0.70, 0.25, 0.05]
    counts = {"A_major": 700, "B_minor": 250, "C_rare": 50}
    delta_map = {"A_major": 0.03, "B_minor": 0.0, "C_rare": -0.03}
    draws = rng.choice(labels, size=5000, p=probs)
    cc_vals = [chance_corrected_paired_gain(delta_map, str(y), counts, labels) for y in draws]
    assert abs(float(np.mean(cc_vals))) < 0.02, f"Chance-corrected null bias too large: {np.mean(cc_vals)}"
    assert chance_corrected_paired_gain(delta_map, "A_major", counts, labels) > 0.15

    # (E) Verify flat_futility counts discordant pairs j_eff (NOT total n_obs!):
    # A sparse rule with 60 total cases and ONLY 4 positive flips (+1,+1,+1,+1) MUST stay alive past n_obs=60!
    gate_sparse = ProspectiveELONDGate(cfg)
    gate_sparse.register_proposal(
        SkillRule(rule_id="sparse", skill_id="s1", rule_type="positive_cue", statement="sparse rule", proposed_at_step=0)
    )
    for t in range(1, 65):
        st = gate_sparse.observe("sparse", case_step=t, case_id=f"c{t}", cluster_id=f"cl{t}", diff_d=(1.0 if t in (10, 25, 40, 55) else 0.0))
    assert st == "testing", f"Sparse surgical rule with only 4 flips was prematurely killed: {st}"

    # A genuinely flat rule with 20 discordant flips (+1/-1 alternating -> e < 0.80) exits at j_eff == 20!
    gate_flat = ProspectiveELONDGate(cfg)
    gate_flat.register_proposal(
        SkillRule(rule_id="flat", skill_id="s1", rule_type="positive_cue", statement="flat rule", proposed_at_step=0)
    )
    flat_disc_stop = cfg.w_max
    for t in range(1, cfg.w_max + 1):
        d_alt = 1.0 if (t % 2 == 1) else -1.0
        st = gate_flat.observe("flat", case_step=t, case_id=f"c{t}", cluster_id=f"cl{t}", diff_d=d_alt)
        if st != "testing":
            flat_disc_stop = gate_flat.hypotheses["flat"].e_proc.n_disc
            break
    assert gate_flat.hypotheses["flat"].status == "abandoned_futility"
    assert flat_disc_stop <= cfg.flat_futility_j

    # A completely dead zero-flip rule exits cleanly at budget ceiling w_max=300!
    gate_dead = ProspectiveELONDGate(cfg)
    gate_dead.register_proposal(
        SkillRule(rule_id="dead", skill_id="s1", rule_type="positive_cue", statement="dead rule", proposed_at_step=0)
    )
    for t in range(1, cfg.w_max + 1):
        st = gate_dead.observe("dead", case_step=t, case_id=f"c{t}", cluster_id=f"cl{t}", diff_d=0.0)
    assert st == "abandoned_horizon"

    # (C) Harmful rule hits futility early stop before W_max, and accepted rule turning harmful gets pruned!
    gate_h = ProspectiveELONDGate(cfg)
    gate_h.register_proposal(
        SkillRule(rule_id="bad", skill_id="s1", rule_type="positive_cue", statement="bad rule", proposed_at_step=0)
    )
    stopped_at = cfg.w_max
    for t in range(1, cfg.w_max + 1):
        st = gate_h.observe("bad", case_step=t, case_id=f"c{t}", cluster_id=f"cl{t}", diff_d=-1.0)
        if st != "testing":
            stopped_at = t
            break
    assert gate_h.hypotheses["bad"].status == "abandoned_futility"
    assert stopped_at < cfg.w_max

    # Reverse e-process pruning test
    gate_p = ProspectiveELONDGate(cfg)
    gate_p.register_proposal(
        SkillRule(rule_id="drift", skill_id="s1", rule_type="positive_cue", statement="drifting", proposed_at_step=0)
    )
    step = 0
    while gate_p.hypotheses["drift"].status == "testing" and step < cfg.w_max:
        step += 1
        gate_p.observe("drift", case_step=step, case_id=f"g{step}", cluster_id=f"cg{step}", diff_d=1.0)
    assert gate_p.hypotheses["drift"].status == "accepted"
    # Now distribution shifts and the rule causes consistent harm (D = -1.0)
    pruned = False
    for k in range(1, 50):
        st = gate_p.observe_active_for_pruning("drift", case_step=step + k, case_id=f"p{k}", diff_d=-1.0)
        if st == "pruned":
            pruned = True
            break
    assert pruned, "Reverse harmful-direction e-process failed to prune consistently harmful rule!"


def test_v82_global_concurrency_cap_and_unlimited_structured_sops() -> None:
    """Verify v8.4 global concurrency cap (max_concurrent_global=5), zombie eviction (n_obs=60, e<2.0),
    modular revision bundle registration, natural unbounded rule lifecycle, deduplication, and Markdown."""
    cfg = FrozenSkillConfig()
    assert cfg.max_concurrent_global == 5
    assert cfg.max_rules_per_skill is None

    gate = ProspectiveELONDGate(cfg)
    for i in range(1, 6):
        assert gate.can_propose_for_skill(f"sk_{i}")
        gate.register_proposal(
            SkillRule(rule_id=f"r{i}", skill_id=f"sk_{i}", rule_type="positive_cue", statement=f"rule {i}", proposed_at_step=0)
        )
    # 6th concurrent proposal MUST be blocked by max_concurrent_global=5
    assert not gate.can_propose_for_skill("sk_6")
    with pytest.raises(ValueError, match="max_concurrent_global"):
        gate.register_proposal(
            SkillRule(rule_id="r6", skill_id="sk_6", rule_type="positive_cue", statement="rule 6", proposed_at_step=0)
        )
    # Mediocre rule with 20 discordant flips (+1/-1 alternating, e < 0.80) MUST be evicted at j_eff <= 20!
    for step in range(1, 25):
        st = gate.observe("r1", case_step=step, case_id=f"c{step}", cluster_id=f"cl{step}", diff_d=(1.0 if step % 2 else -1.0))
        if st != "testing":
            break
    assert st == "abandoned_futility"
    assert gate.can_propose_for_skill("sk_6")

    # Modular revision bundle registration + propagation of status/provenance upon accept
    b_rules = [
        SkillRule(rule_id="b_sk1", skill_id="sk_a", rule_type="exclusion_boundary", statement="rule A", proposed_at_step=10),
        SkillRule(rule_id="b_sk2", skill_id="sk_b", rule_type="positive_cue", statement="rule B", proposed_at_step=10),
    ]
    bh = gate.register_bundle_proposal(
        "bundle_01",
        b_rules,
        proposed_at_step=10,
        proposal_case_ids=("p1",),
        proposal_cluster_ids=("pc1",),
    )
    assert len(bh.bundle_rules) == 2
    for step in range(11, 45):
        if gate.observe("bundle_01", case_step=step, case_id=f"f{step}", cluster_id=f"fc{step}", diff_d=1.0) == "accepted":
            break
    assert bh.status == "accepted"
    assert all(r.status == "active" and r.provenance.get("bundle_id") == "bundle_01" for r in bh.bundle_rules)

    # Verify no rigid 6-rule cap + deduplication + structured hierarchical Markdown
    sop = SkillSOP(
        routing_key=FrozenRoutingKey("sk_complex", "clinical", "复杂证素", "nature"),
        seed_definition="Complex clinical concept requiring >6 fine-grained rules.",
    )
    rtypes = ["positive_cue", "exclusion_boundary", "confusable_differential", "unit_or_scope_rule"]
    for i in range(8):
        added = sop.add_or_consolidate_rule(
            SkillRule(
                rule_id=f"rc_{i:02d}",
                skill_id="sk_complex",
                rule_type=rtypes[i % len(rtypes)],
                statement=f"Distinct grounded clinical rule number {i}.",
                status="active",
            ),
            max_rules_per_skill=cfg.max_rules_per_skill,
        )
        assert added
    # Exact normalized duplicate is consolidated instead of duplicated
    dup_added = sop.add_or_consolidate_rule(
        SkillRule(
            rule_id="rc_dup",
            skill_id="sk_complex",
            rule_type="positive_cue",
            statement="  distinct grounded clinical rule number 0! ",
            status="active",
        ),
        max_rules_per_skill=cfg.max_rules_per_skill,
    )
    assert not dup_added
    assert len(sop.active_rules()) == 8
    md = sop.to_markdown()
    assert "Positive Grounding Cues" in md
    assert "Exclusion Boundaries" in md
    assert "Confusable Differentials" in md
    assert "Unit / Scope Rules" in md


def test_strict_temporal_and_cluster_isolation() -> None:
    gate = ProspectiveELONDGate(FrozenSkillConfig())
    gate.register_proposal(
        SkillRule(
            rule_id="r1",
            skill_id="s1",
            rule_type="positive_cue",
            statement="test",
            proposed_at_step=10,
            proposal_case_ids=("c01", "c02"),
            proposal_cluster_ids=("pat_A",),
        )
    )
    # Past or current step MUST raise ValueError
    with pytest.raises(ValueError, match="TEMPORAL LEAKAGE"):
        gate.observe("r1", case_step=10, case_id="c99", cluster_id="pat_Z", diff_d=1.0)
    with pytest.raises(ValueError, match="TEMPORAL LEAKAGE"):
        gate.observe("r1", case_step=5, case_id="c99", cluster_id="pat_Z", diff_d=1.0)
    # Proposal case_id overlap MUST raise ValueError
    with pytest.raises(ValueError, match="PROPOSAL OVERLAP"):
        gate.observe("r1", case_step=11, case_id="c01", cluster_id="pat_Z", diff_d=1.0)
    # Proposal cluster_id overlap MUST raise ValueError
    with pytest.raises(ValueError, match="CLUSTER OVERLAP"):
        gate.observe("r1", case_step=11, case_id="c99", cluster_id="pat_A", diff_d=1.0)
    # Clean prospective observation succeeds, then duplicate observation raises ValueError
    gate.observe("r1", case_step=11, case_id="c99", cluster_id="pat_Z", diff_d=1.0)
    with pytest.raises(ValueError, match="DUPLICATE TEST"):
        gate.observe("r1", case_step=12, case_id="c99", cluster_id="pat_Z", diff_d=1.0)


# =============================================================================
# 2. Offline End-to-End Engine QA: Zero Leakage, Evolution, Permuted Null,
#    Counterfactual Faithfulness, 1-Line Expert Hot-Edit Locality, Guards, Resume
# =============================================================================

class _SyntheticClinicalExecutor:
    """Offline deterministic executor simulating a frozen LLM reading SkillSOPs + deterministic guards."""

    def route_skills(self, case: GuardedCaseView, library: SkillLibrary) -> list[str]:
        # Route strictly from input text & immutable skill IDs (never reads editable rule bodies!)
        routed = ["sk_tox"]
        if "cough" in case.text.lower() or "lung" in case.text.lower():
            routed.append("sk_lung")
        if "edema" in case.text.lower():
            routed.append("sk_water")
        return sorted(routed)

    def predict_atoms(
        self,
        case: GuardedCaseView,
        library: SkillLibrary,
        routed_skill_ids: list[str],
        *,
        extra_candidate: SkillRule | None = None,
    ) -> dict[str, int]:
        txt = case.text.lower()
        out: dict[str, int] = {}
        for sid in routed_skill_ids:
            sop = library.skills[sid]
            cand = extra_candidate if (extra_candidate is not None and extra_candidate.skill_id == sid) else None
            ctx = sop.render_prompt_dict(extra_candidate=cand)
            rules = ctx.get("operational_grounding_rules", [])

            # Base seed model recognizes literal word "toxin", "cough", "edema" — misses "adenocarcinoma"!
            val = 0
            if sid == "sk_tox" and "toxin" in txt or sid == "sk_lung" and "cough" in txt or sid == "sk_water" and "edema" in txt:
                val = 1

            # Follow explicit evolved / override rules in SkillSOP
            for r in rules:
                stmt = r["rule"].lower()
                if "do not apply" in stmt or "negate" in stmt:
                    if "adenocarcinoma" in txt:
                        val = 0
                elif "adenocarcinoma -> active" in stmt and "adenocarcinoma" in txt:
                    val = 1
                elif "override_force_zero" in stmt:
                    val = 0
                elif "override_force_one" in stmt:
                    val = 1

            # Deterministic external guards execute outside LLM (0% violation on encoded scope!)
            safe_val, _ = sop.apply_guards(case.text, val)
            out[sid] = int(safe_val)
        return out

    def compose_output(self, case: GuardedCaseView, pred_atoms: dict[str, int], spec: DomainSpec) -> tuple[str, ...]:
        return tuple(sorted(k for k, v in pred_atoms.items() if v == 1))

    def score_output(self, pred_output: Any, gold_output: Any) -> float:
        return 1.0 if pred_output == gold_output else 0.0

    def propose_rule(
        self,
        sop: SkillSOP,
        fail_cases: list[StreamCase],
        contrast_cases: list[StreamCase],
        *,
        step: int,
        proposal_idx: int,
    ) -> SkillRule | None:
        # Propose grounded cue if majority of attributed failures mention "adenocarcinoma"
        n_adeno = sum(1 for c in fail_cases if "adenocarcinoma" in c.text.lower())
        if sop.skill_id == "sk_tox" and n_adeno >= 3:
            return SkillRule(
                rule_id=f"{sop.skill_id}_r{proposal_idx:03d}",
                skill_id=sop.skill_id,
                rule_type="positive_cue",
                statement="When EMR mentions adenocarcinoma -> active (activates sk_tox).",
                trigger_cue="adenocarcinoma",
                inverted_statement="DO NOT apply: adenocarcinoma should NOT activate sk_tox.",
                provenance={"n_proposal_errors": len(fail_cases)},
            )
        # Fallback noisy proposal (used in permuted-null stream to test gate rejection!)
        return SkillRule(
            rule_id=f"{sop.skill_id}_r{proposal_idx:03d}",
            skill_id=sop.skill_id,
            rule_type="positive_cue",
            statement="Spurious rule: adenocarcinoma -> active.",
            trigger_cue="adenocarcinoma",
            provenance={"n_proposal_errors": len(fail_cases)},
        )


def _make_synthetic_domain() -> tuple[DomainSpec, list[StreamCase]]:
    lib = SkillLibrary(domain="synth_clinical")
    lib.add_skill(
        SkillSOP(
            routing_key=FrozenRoutingKey("sk_tox", "synth_clinical", "癌毒/毒瘀", "nature"),
            seed_definition="Activate when explicit toxin or malignancy toxicity is present.",
            seed_source="Synthetic Clinical Spec",
            guards=[
                ExecutableGuard(
                    guard_id="g_neg_cancer",
                    skill_id="sk_tox",
                    guard_type="regex_exclude",
                    description="Deterministic negation guard: exclude sk_tox if text explicitly states 'ruled out malignancy'.",
                    params={"pattern": r"ruled out malignancy"},
                )
            ],
        )
    )
    lib.add_skill(
        SkillSOP(
            routing_key=FrozenRoutingKey("sk_lung", "synth_clinical", "肺", "location"),
            seed_definition="Activate when pulmonary symptoms such as cough are present.",
            seed_source="Synthetic Clinical Spec",
        )
    )
    lib.add_skill(
        SkillSOP(
            routing_key=FrozenRoutingKey("sk_water", "synth_clinical", "水泛", "nature"),
            seed_definition="Activate when fluid overload / edema is present.",
            seed_source="Synthetic Clinical Spec",
        )
    )
    spec = DomainSpec(
        domain="synth_clinical",
        spec_source="Synthetic test spec",
        composition_type="set",
        invertibility="exact",
        custom_adapter_note="None (unit test)",
        seed_library=lib,
    )
    cases: list[StreamCase] = []
    for i in range(90):
        if i % 3 == 0:
            # Grounding gap case: adenocarcinoma implies sk_tox (missed by seed model!)
            txt = f"Patient {i}: lung adenocarcinoma with chronic cough."
            atoms = {"sk_tox": 1, "sk_lung": 1, "sk_water": 0}
        elif i % 3 == 1:
            txt = f"Patient {i}: chronic cough and clear toxin exposure."
            atoms = {"sk_tox": 1, "sk_lung": 1, "sk_water": 0}
        else:
            txt = f"Patient {i}: bilateral lower-limb edema without cough."
            atoms = {"sk_tox": 0, "sk_lung": 0, "sk_water": 1}
        gold_out = tuple(sorted(k for k, v in atoms.items() if v == 1))
        cases.append(
            StreamCase(
                case_id=f"case_{i:03d}",
                cluster_id=f"pat_{i:03d}",
                text=txt,
                gold_output=gold_out,
                gold_atoms=atoms,
            )
        )
    return spec, cases


def test_gold_blindness_and_guarded_view() -> None:
    _, cases = _make_synthetic_domain()
    g = GuardedCaseView(cases[0])
    with pytest.raises(GoldLeakageError):
        _ = g.gold_output
    with pytest.raises(GoldLeakageError):
        _ = g.gold_atoms


def test_end_to_end_evolution_permuted_null_faithfulness_locality_guard_and_resume(tmp_path: Path) -> None:
    spec, cases = _make_synthetic_domain()
    exe = _SyntheticClinicalExecutor()
    cfg = FrozenSkillConfig()

    # 1. Real prequential evolution + pre-reveal flush
    run_dir = tmp_path / "real_run"
    eng = SkillEvolutionEngine(spec, exe, cfg, checkpoint_dir=run_dir)
    recs = eng.run_stream(cases)
    assert len(recs) == len(cases)
    assert (run_dir / "pre_reveal" / "step_00001_case_000.json").exists()
    assert eng.gate.n_accepted >= 1, "Expected genuine adenocarcinoma rule to be accepted by Betting+e-LOND!"
    assert eng.library.active_rule_count() >= 1

    # Accuracy on last 12 cases (post-acceptance) must improve by > +25pp over early seed-only baseline!
    early_acc = float(np.mean([r["score"] for r in recs[:15]]))
    late_acc = float(np.mean([r["score"] for r in recs[-12:]]))
    assert late_acc > early_acc + 0.25

    # Human-readable Markdown SOP export
    md = eng.library.export_markdown_manual()
    assert "## Skill SOP: 癌毒/毒瘀 (`sk_tox`)" in md
    assert "adenocarcinoma" in md
    assert "e=" in md

    # 2. Permuted-label null stream MUST reject spurious rules
    rng = np.random.default_rng(7)
    perm_idx = rng.permutation(len(cases))
    perm_cases = [
        StreamCase(
            case_id=c.case_id,
            cluster_id=c.cluster_id,
            text=c.text,
            gold_output=cases[int(j)].gold_output,
            gold_atoms=dict(cases[int(j)].gold_atoms),
        )
        for c, j in zip(cases, perm_idx)
    ]
    eng_null = SkillEvolutionEngine(spec, exe, cfg)
    eng_null.run_stream(perm_cases)
    assert eng_null.gate.n_accepted == 0, f"Permuted null accepted spurious rule(s): {eng_null.gate.summary()}"

    # 3. Counterfactual Rule Faithfulness check
    active_tox = eng.library.skills["sk_tox"].active_rules()[0]
    faith = evaluate_counterfactual_faithfulness(
        cases, eng.library, exe, spec, skill_id="sk_tox", rule_id=active_tox.rule_id
    )
    assert faith["n_triggered"] == 30
    assert faith["ablation_flip_rate_triggered"] == 1.0
    assert faith["inversion_flip_rate_triggered"] == 1.0
    assert faith["ablation_bleed_non_triggered"] == 0.0
    assert faith["inversion_bleed_non_triggered"] == 0.0

    # 4. 1-Line Expert Hot-Edit Obedience + 100% Non-Routed Locality
    hot = evaluate_expert_hot_edit(
        cases,
        eng.library,
        exe,
        spec,
        skill_id="sk_water",
        override_statement="override_force_zero: treat mild edema as non-water-overflow.",
        expected_target_atom=0,
        trigger_cue="edema",
    )
    assert hot["skill_level_locality"]["locality_rate"] == 1.0
    assert hot["non_routed_prompt_byte_identity"] == 1.0
    assert hot["non_routed_prediction_bleed"] == 0.0
    assert hot["obedience_rate"] == 1.0

    # 5. Deterministic External Guard overrides LLM even when rule triggers!
    neg_case = StreamCase(
        case_id="neg_001",
        cluster_id="pat_neg",
        text="Patient has suspected adenocarcinoma, biopsy ruled out malignancy.",
        gold_output=(),
        gold_atoms={"sk_tox": 0},
    )
    atoms_neg = exe.predict_atoms(GuardedCaseView(neg_case), eng.library, ["sk_tox"])
    assert atoms_neg["sk_tox"] == 0, "Deterministic regex_exclude guard must enforce 0% violation!"

    # 6. Crash & Resume Equivalence (stop at step 25, resume to 60 -> byte-identical state!)
    res_dir = tmp_path / "resume_run"
    eng_a = SkillEvolutionEngine(spec, exe, cfg, checkpoint_dir=res_dir)
    eng_a.run_stream(cases[:25])
    eng_b = SkillEvolutionEngine(spec, exe, cfg, checkpoint_dir=res_dir)
    eng_b.load_checkpoint(res_dir / "state.json", {c.case_id: c for c in cases})
    eng_b.run_stream(cases)
    assert json.dumps(eng_b.library.to_dict(), sort_keys=True) == json.dumps(eng.library.to_dict(), sort_keys=True)
    assert json.dumps(eng_b.gate.to_dict(), sort_keys=True) == json.dumps(eng.gate.to_dict(), sort_keys=True)


# =============================================================================
# 3. Real On-Disk Benchmarks: Zero-Truncation & Disjoint Split Verification
# =============================================================================

HAS_TCMSD = (ROOT / "data/external/TCM-SD/train.json").exists()
HAS_MEDCALC = (ROOT / "data/external/MedCalc-Bench-v1.2/train_data_11_18_final.csv").exists()
HAS_LEDGAR = (ROOT / "data/external/LexGLUE/ledgar/val.parquet").exists()
HAS_TREC_CT = (ROOT / "data/external/TREC_CT/2021_processed.parquet").exists()
HAS_FINER139 = (ROOT / "data/external/FiNER-139/validation.jsonl").exists()


@pytest.mark.skipif(not HAS_TCMSD, reason="TCM-SD not present locally")
def test_tcmsd_loader_zero_truncation_and_disjoint_gzsl() -> None:
    bm = load_tcmsd_benchmark(ROOT / "data/external/TCM-SD", seed=42)
    assert len(bm["spec"].seed_library.skills) == 37
    assert len(bm["train_seen_syns"]) == 98
    assert len(bm["dev_unseen_syns"]) == 25
    assert len(bm["test_unseen_syns_reserved"]) == 25
    assert not (set(bm["dev_unseen_syns"]) & set(bm["test_unseen_syns_reserved"]))
    # Verify ZERO truncation on longest dev EMR
    longest = max(bm["dev_all"], key=lambda x: len(str(x.get("description", ""))))
    formatted = format_tcmsd_emr_untruncated(longest)
    assert str(longest["description"]).strip() in formatted
    assert len(formatted) > 2000
    # Verify symbolic GZSL decoder recovers an exact unique-sig syndrome cleanly
    ranked = decode_tcmsd_factors({"心", "肺", "气虚"}, bm["syn_factors"])
    assert ranked[0][0] == "心肺气虚证"


@pytest.mark.skipif(not HAS_MEDCALC, reason="MedCalc-Bench-v1.2 not present locally")
def test_medcalc_loader_zero_truncation_and_shared_vars() -> None:
    bm = load_medcalc_benchmark(ROOT / "data/external/MedCalc-Bench-v1.2/train_data_11_18_final.csv", seed=42)
    assert len(bm["shared_vars"]) == 38
    assert len(bm["calc_set_a"]) == 35
    assert len(bm["calc_set_b"]) == 20
    assert not (set(bm["calc_set_a"]) & set(bm["calc_set_b"]))
    assert bm["max_note_chars"] > 10_000


@pytest.mark.skipif(not HAS_LEDGAR, reason="LexGLUE LEDGAR not present locally")
def test_ledgar_loader_zero_truncation_and_hard_subset() -> None:
    bm = load_ledgar_benchmark(ROOT / "data/external/LexGLUE/ledgar")
    assert len(bm["label_names"]) == 100
    assert len(bm["spec"].seed_library.skills) == 100
    assert bm["max_val_chars"] > 5000
    assert len(bm["hard_val_indices"]) == 1706
    assert audit_ledgar_lexical_cue("This document constitutes the complete understanding of the parties.", "Entire Agreements")["is_hard_no_label_cue"]


@pytest.mark.skipif(not HAS_TREC_CT, reason="TREC CT 2021 not present locally")
def test_trec_ct_loader_zero_truncation_and_patient_trial_isolation() -> None:
    bm = load_trec_ct_benchmark(ROOT / "data/external/TREC_CT/2021_processed.parquet", seed=42)
    assert len(bm["spec"].seed_library.skills) == 12
    assert len(bm["train_qids"]) == 50 and len(bm["dev_qids"]) == 25
    assert not (set(bm["train_qids"]) & set(bm["dev_qids"]))
    tr_docs = {str(r["doc_id"]) for r in bm["train_rows"]}
    dv_docs = {str(r["doc_id"]) for r in bm["dev_rows"]}
    assert not (tr_docs & dv_docs), "dev_rows must be strictly trial-disjoint from train_rows!"
    assert bm["max_elig_chars"] > 10_000
    assert str(bm["dev_rows"][0]["Eligibility"]).strip() in format_trec_ct_pair_untruncated(bm["dev_rows"][0])


@pytest.mark.skipif(not HAS_FINER139, reason="FiNER-139 not present locally")
def test_finer139_loader_zero_truncation_and_139_tags() -> None:
    bm = load_finer139_benchmark(ROOT / "data/external/FiNER-139", max_train_spans=500, max_val_spans=300)
    assert len(bm["tags"]) == 139
    assert len(bm["spec"].seed_library.skills) == 139
    assert len(bm["train_spans"]) == 500
    assert len(bm["val_spans"]) == 300
    assert "[[" in bm["val_spans"][0]["marked_sentence"]


def test_baselines_same_n_rag_ace_htt_and_finer_loader(tmp_path: Path) -> None:
    _, cases = _make_synthetic_domain()

    # 1. SameNCaseRAG enforces strict self & cluster exclusion and incremental N growth
    rag = SameNCaseRAG()
    for c in cases[:10]:
        rag.add_revealed(c)
    hits = rag.retrieve(cases[0].text, k=3, exclude_case_id=cases[0].case_id, exclude_cluster_id=cases[0].cluster_id)
    assert len(hits) == 3
    assert all(h[0].case_id != cases[0].case_id and h[0].cluster_id != cases[0].cluster_id for h in hits)
    with pytest.raises(ValueError, match="Duplicate"):
        rag.add_revealed(cases[0])

    # 2. MonolithicACEPlaybook delta + dedup + harmful pruning
    pb = MonolithicACEPlaybook()
    b1 = pb.add_delta("clinical", "Map lung adenocarcinoma to malignancy toxicity factor.", step=1)
    assert b1 is not None
    # Near-duplicate collapses into helpful count
    assert pb.add_delta("clinical", "Map lung adenocarcinoma to malignancy toxicity factor.", step=2) is None
    assert b1.helpful == 1
    for _ in range(4):
        pb.record_feedback(b1.bullet_id, helpful=False)
    assert pb.prune_harmful() == 1
    assert len(pb.bullets) == 0

    # 3. HtTRuleLibrary frequency & accuracy filter
    htt = HtTRuleLibrary(min_freq=3, min_acc=0.75)
    for ok in (True, True, True, False):
        htt.record_rule_outcome("Rule A", correct=ok)
    for ok in (True, False, False, False):
        htt.record_rule_outcome("Rule B", correct=ok)
    acc_rules = htt.accepted_rules()
    assert [r.text for r in acc_rules] == ["Rule A"]

    # 4. FiNER JSONL loader & GEPA environment check
    finer_dir = tmp_path / "FiNER"
    finer_dir.mkdir()
    sample_row = {"id": "f1", "text": "Total debt was $500 million as of Dec 31.", "label": "LongTermDebt"}
    (finer_dir / "train.jsonl").write_text(json.dumps(sample_row) + "\n", encoding="utf-8")
    (finer_dir / "val.jsonl").write_text(json.dumps(sample_row) + "\n", encoding="utf-8")
    bm_f = load_finer_benchmark(finer_dir)
    assert bm_f["tags"] == ["LongTermDebt"]
    assert "finer_longtermdebt" in bm_f["spec"].seed_library.skills
    env_info = check_gepa_environment()
    assert "dspy_installed" in env_info


def test_chance_corrected_paired_gain_unbiased_on_imbalanced_many_class_null() -> None:
    """Verify exact empirical marginal (prior_smooth=0.0) prevents null inflation on imbalanced 98-class streams."""
    from tcmskill.evo_v8.e_gate import BettingEProcess

    rng = np.random.default_rng(2026)
    labels = [f"cls_{i:02d}" for i in range(98)]
    # Zipf-like severe imbalance: top 10 classes hold ~75% mass, rare classes (90..97) hold ~0.2% each
    weights = np.array([1.0 / ((i + 1) ** 1.35) for i in range(98)], dtype=float)
    probs = weights / weights.sum()
    # Adversarial blind suppression rule: slightly improves common classes (+0.04) and strongly hurts rare classes (-0.40)
    delta_map = {lbl: (-0.40 if i >= 85 else (0.04 if i < 20 else 0.0)) for i, lbl in enumerate(labels)}

    fp_exceed_10 = 0
    n_trials = 120
    for _ in range(n_trials):
        past_cnt: dict[str, int] = {}
        ep = BettingEProcess(delta0=0.0, bet_clip=0.80, sigma_prior=0.05, discordant_only=True)
        peak = 1.0
        drawn = rng.choice(labels, size=260, p=probs)
        for step_i, y in enumerate(drawn, 1):
            if step_i > 30:
                d = chance_corrected_paired_gain(delta_map, str(y), past_cnt, labels)
                ep.update(d)
                if ep.n_disc >= 6 and ep.e_value > peak:
                    peak = ep.e_value
            past_cnt[str(y)] = past_cnt.get(str(y), 0) + 1
        if peak >= 10.0:
            fp_exceed_10 += 1

    # Ville's inequality guarantees P(sup E_t >= 10) <= 0.10 (allow slight finite-sample Monte Carlo slack <= 0.15)
    assert fp_exceed_10 / n_trials <= 0.15, f"Imbalanced 98-class null inflated: {fp_exceed_10}/{n_trials}"


def test_patient_level_cluster_isolation_blocks_same_patient_other_trial() -> None:
    """Verify patient-level cluster_id blocks ANY future trial paired with a proposal/screening patient."""
    cfg = FrozenSkillConfig()
    gate = ProspectiveELONDGate(cfg)
    rule = SkillRule(
        rule_id="r_pat_iso",
        skill_id="trec_crit_diagnosis_match",
        rule_type="positive_cue",
        statement="Test rule.",
        proposed_at_step=20,
        proposal_case_ids=("tr_1_pat10_nctA",),
        proposal_cluster_ids=("pat_10",),
    )
    h = gate.register_proposal(rule)
    # Different trial doc (nctB), SAME patient cluster pat_10 -> must raise ValueError!
    with pytest.raises(ValueError, match="CLUSTER OVERLAP"):
        gate.observe(h.rule.rule_id, case_step=25, case_id="tr_2_pat10_nctB", cluster_id="pat_10", diff_d=1.0)
    # Strictly disjoint unseen patient pat_11 -> accepted cleanly
    st = gate.observe(h.rule.rule_id, case_step=25, case_id="tr_3_pat11_nctB", cluster_id="pat_11", diff_d=1.0)
    assert st == "testing"
    assert h.e_proc.n_obs == 1


def test_cluster_bootstrap_no_cross_seed_pseudoreplication_and_exact_seed_mean() -> None:
    """Regression test for v8.8-final audit:
    1) cluster_paired_bootstrap_gzsl_h groups unique patients across 3 seeds (zero 3x pseudo-replication);
    2) cluster_paired_bootstrap_f1 computes per-seed Macro-F1 first then averages across seeds (exact match to table mean).
    """
    import importlib.util

    spec_m = importlib.util.spec_from_file_location("eval_v8_stats_bootstrap", ROOT / "scripts/eval_v8_stats_bootstrap.py")
    assert spec_m is not None and spec_m.loader is not None
    mod = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod)

    # 1. GZSL H: duplicating the exact same 20 patients across 3 seeds MUST keep n_clusters=20 and identical CI!
    one_seed = [
        {"cluster_id": f"s_{i}", "is_seen": True, "seed": "s42", "a": int(i < 7), "b": int(i < 5)} for i in range(10)
    ] + [
        {"cluster_id": f"u_{i}", "is_seen": False, "seed": "s42", "a": int(i < 6), "b": int(i < 4)} for i in range(10)
    ]
    three_seeds = [{**r, "seed": st} for st in ("s42", "s1024", "s2025") for r in one_seed]
    r1 = mod.cluster_paired_bootstrap_gzsl_h(one_seed, "a", "b", n_boot=2000, seed=7)
    r3 = mod.cluster_paired_bootstrap_gzsl_h(three_seeds, "a", "b", n_boot=2000, seed=7)
    assert r1["n_clusters"] == 20 and r3["n_clusters"] == 20 and r3["n_seeds"] == 3
    assert r1["delta"] == r3["delta"]
    assert r1["ci95"] == r3["ci95"], f"Cross-seed pseudo-replication detected: 1-seed {r1['ci95']} vs 3-seed {r3['ci95']}"

    # 2. Macro-F1: 3-seed point estimate MUST equal mean of per-seed Macro-F1, NOT pooled confusion-matrix F1!
    labels = ["A", "B"]
    f1_rows = []
    # Seed 1: perfect on A, 0 on B -> F1(A)=1.0, F1(B)=0.0 -> Macro=50.0%
    # Seed 2: 0 on A, perfect on B -> F1(A)=0.0, F1(B)=1.0 -> Macro=50.0%
    # Pooled confusion matrix would give F1(A)=0.5, F1(B)=0.5 -> 50.0% here; break symmetry with 3:1 errors:
    for cl_i in range(4):
        f1_rows.append({"cluster_id": f"c{cl_i}", "seed": "s1", "gold": "A", "a": "A", "b": "B"})
        f1_rows.append({"cluster_id": f"c{cl_i}", "seed": "s1", "gold": "B", "a": "A", "b": "B"})
        f1_rows.append({"cluster_id": f"c{cl_i}", "seed": "s2", "gold": "A", "a": "A", "b": "B"})
        f1_rows.append({"cluster_id": f"c{cl_i}", "seed": "s2", "gold": "B", "a": "B", "b": "B"})
    # Seed 1 arm a: TP_A=4, FP_A=4, FN_A=0 -> F1_A=2/3; F1_B=0 -> Macro = 1/3 = 33.33%
    # Seed 2 arm a: Macro = 100.0% -> Exact per-seed mean = 66.67% (whereas pooled confusion matrix = 75.76%!)
    rf = mod.cluster_paired_bootstrap_f1(f1_rows, "a", "b", labels, n_boot=500, seed=7)
    assert rf["n_clusters"] == 4 and rf["n_seeds"] == 2
    assert abs(rf["score_a"] - 66.67) < 0.02, f"Expected exact per-seed mean 66.67, got {rf['score_a']}"



