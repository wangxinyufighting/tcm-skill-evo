"""Offline deterministic unit tests for ArchSkill v4 reviewer diagnostic suite.

Verifies zero-leakage and mathematical invariants for:
  - Direct Supervised TF-IDF Ridge baseline solver
  - Shared-Prior Collapse geometric diagnostics & alpha sweep
  - Continuous zero-flush online streaming conservation
  - Strictly decoupled 6-arm factorial prompt builders
  - Blind 50-case clinical audit worksheet sanitization (zero method/judge leakage)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from archskill_scaling import unit
from archskill_scaling_v2 import IncrementalV2, PolicyV2
from archskill_v4 import _solve_centered_projection
from run_v4_cpu_diagnostics import (
    _compute_lifecycle_and_bytes,
    _direct_ridge_suite,
    _geometry_and_alpha_diagnostics,
    _score_general_per_case,
)
from run_v4_factorial_ablation import ARM_ORDER, build_direct_ridge_stats_prompt, build_flat_card_prompt
from score_v4_clinical_audit import compute_ipw_stratified_summary
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt
from rskill.s4.general_rsme import build_general_v4_reader_prompt, render_general_card_markdown


def test_direct_ridge_exact_closed_form():
    rng = np.random.default_rng(7)
    x_dense = rng.normal(size=(40, 18)).astype(np.float32)
    x_sp = sparse.csr_matrix(x_dense)
    y_mat = (rng.uniform(size=(40, 6)) > 0.6).astype(np.float32)
    lam = 1.0
    p_hat = _solve_centered_projection(x_sp, y_mat, lam=lam, dual_threshold=100)
    p_ref = np.linalg.solve(x_dense.T @ x_dense + lam * np.eye(18), x_dense.T @ y_mat)
    np.testing.assert_allclose(p_hat, p_ref, atol=1e-4, rtol=1e-4)

    z_sp = unit(sparse.csr_matrix(y_mat))
    q_sp = sparse.csr_matrix(rng.normal(size=(5, 18)).astype(np.float32))
    out = _direct_ridge_suite(x_sp, q_sp, sparse.csr_matrix(y_mat), z_sp, [f"L{i}" for i in range(6)], top_k=3, lam=lam)
    assert set(out.keys()) >= {
        "direct_ridge_z",
        "direct_ridge_dz_plus_mean",
        "direct_ridge_y_bin",
        "direct_ridge_y_cent_plus_mean",
    }
    assert all(len(p) == 3 for p in out["direct_ridge_z"]["preds"])


def test_shared_prior_collapse_geometry_synthetic():
    """Verify centering collapses raw inter-card cosine floor driven by a large shared prior."""
    # 4 clusters sharing a strong common core (dims 0..1) + distinct orthogonal tail dims (2..5)
    v_y = 6
    rows = []
    cards = []

    class _DummyCard:
        def __init__(self, uid, ids):
            self.uid = uid
            self.ids = ids

    for c in range(4):
        ids = []
        for _ in range(10):
            vec = np.zeros(v_y, dtype=np.float32)
            vec[0] = 3.0
            vec[1] = 3.0
            vec[2 + c] = 1.0
            rows.append(vec)
            ids.append(len(rows) - 1)
        cards.append(_DummyCard(c, ids))

    z_mat = unit(sparse.csr_matrix(np.vstack(rows)))
    z_raw = z_mat.toarray()
    z_cent = z_raw - z_raw.mean(axis=0, keepdims=True)
    m_cent = unit(np.vstack([z_cent[c.ids].mean(axis=0) for c in cards]))

    card_probs = np.zeros((4, v_y), dtype=np.float32)
    for c in range(4):
        card_probs[c, 0] = 1.0
        card_probs[c, 1] = 1.0
        card_probs[c, 2 + c] = 1.0

    # Queries combining cluster 0 + cluster 2 tail signals
    q_mat = sparse.eye(4, format="csr", dtype=np.float32)
    proj_p = np.zeros((4, v_y), dtype=np.float32)
    for i in range(4):
        proj_p[i] = m_cent[i] + 0.6 * m_cent[(i + 1) % 4]
    sc_z_raw = np.vstack([z_raw[i * 10] + 0.6 * z_raw[((i + 1) % 4) * 10] for i in range(4)])
    vocab = [f"H{j}" for j in range(v_y)]
    golds = [(f"H0", f"H1", f"H{2 + i}", f"H{2 + (i + 1) % 4}") for i in range(4)]

    geom = _geometry_and_alpha_diagnostics(
        z_mat=z_mat,
        cards=cards,
        card_probs=card_probs,
        vocab=vocab,
        q_mat=q_mat,
        proj_p_cent=proj_p,
        card_m_cent=m_cent,
        sc_z_raw_direct=sc_z_raw,
        golds=golds,
        core_set=frozenset({"H0", "H1"}),
        rare_tail_set=None,
        task_type="tcm",
        top_k=4,
    )
    assert geom["prior_to_excess_ratio_median"] > 3.0
    assert geom["inter_card_cos_uncentered"]["mean"] > 0.85
    assert geom["inter_card_cos_centered_full"]["mean"] < 0.0
    assert "alpha_0.0_naive" in geom["alpha_sweep"]
    assert "alpha_0.0_nnls" in geom["alpha_sweep"]
    assert geom["alpha_sweep"]["alpha_0.8"]["orphan_tail_rescue_by_c2_card"] == 100.0

    # Verify locked blind test mode (allow_alpha_sweep=False) NEVER runs alpha sweep
    geom_locked = _geometry_and_alpha_diagnostics(
        z_mat=z_mat,
        cards=cards,
        card_probs=card_probs,
        vocab=vocab,
        q_mat=q_mat,
        proj_p_cent=proj_p,
        card_m_cent=m_cent,
        sc_z_raw_direct=sc_z_raw,
        golds=golds,
        core_set=frozenset({"H0", "H1"}),
        rare_tail_set=None,
        task_type="tcm",
        top_k=4,
        allow_alpha_sweep=False,
    )
    assert list(geom_locked["alpha_sweep"].keys()) == ["alpha_0.8"]


def test_general_multilabel_keys_and_prompt_signatures():
    sc = _score_general_per_case(
        [["A", "B"], ["B", "C"]],
        [["A", "C"], ["B", "C"]],
        task_type="multi_label",
        core_set=frozenset({"A"}),
    )
    assert "p@k" in sc["per_case"] and len(sc["per_case"]["p@k"]) == 2
    card = {
        "skill_id": "S0001",
        "title": "Test Skill",
        "routing_summary": "Cue X",
        "indications": ["Ind 1"],
        "differential_boundaries": ["Diff 1"],
        "decision_rationale": "Principle",
        "label_stats": [{"label": "A", "p": 0.85}, {"label": "B", "p": 0.45}],
    }
    md = render_general_card_markdown(card, tiered=True)
    assert "High-Confidence Core" in md
    prompt = build_general_v4_reader_prompt(
        query_text="Sample legal text",
        selected_cards=[card, card],
        norm_weights=[0.75, 0.25],
        mode="dominant_primary",
        domain_name="EU Law",
        task_type="multi_label",
        target_k=5,
        valid_vocab=["A", "B", "C"],
    )
    assert "Sample legal text" in prompt


def test_byte_ledger_real_gzip_and_7arm_order():
    assert "A0_uncentered_top2_flat" in ARM_ORDER
    assert len(ARM_ORDER) == 7
    rng = np.random.default_rng(0)
    x_tr = sparse.csr_matrix(np.eye(10, dtype=np.float32))
    y_tr = sparse.csr_matrix(np.eye(10, 4, dtype=np.float32))
    z_tr = unit(y_tr)
    high_entropy_ledger = json.dumps(
        [{"uid": i, "cue": f"symptom_token_{i}_{int(rng.integers(100000, 999999))}"} for i in range(400)]
    ).encode("utf-8")
    res = _compute_lifecycle_and_bytes(
        bench_name="synth",
        n_train=10,
        x_tr=x_tr,
        y_tr=y_tr,
        z_tr=z_tr,
        train_texts=[f"patient case {i} unique tokens {i*17}" for i in range(10)],
        train_labels=[[f"L{i%4}", f"L{(i+1)%4}"] for i in range(10)],
        words=[f"w{i}" for i in range(10)],
        idf_x=np.ones(10, dtype=np.float32),
        vocab=[f"L{i}" for i in range(4)],
        events=[{"op": "init", "cards": 2}],
        n_cards=2,
        n_pool=0,
        proj_p=np.ones((10, 4), dtype=np.float32),
        card_m=np.ones((2, 4), dtype=np.float64),
        card_probs=np.ones((2, 4), dtype=np.float32),
        induced_cards=[{"card_id": "U0000"}, {"card_id": "U0001"}],
        rendered_cards_md=["# Card 0", "# Card 1"],
        compile_sec_final=0.1,
        replay_block=64,
        growth_ledger_json_bytes=high_entropy_ledger,
    )
    dm = res["deployment_serialized_mb"]
    # Real high-entropy JSON compresses much less than fake b"0"*N (~5% vs ~35%+)
    assert dm["growth_ledger_gz_mb"] > dm["growth_ledger_mb"] * 0.15


def test_ipw_horvitz_thompson_recovers_population_mean():
    # Stratum A: 90% of population (true diff = +2.0), sampled n=10
    # Stratum B: 10% of population (true diff = -1.0), oversampled n=10 (5x oversampling!)
    # True population mean diff = 0.9 * 2.0 + 0.1 * (-1.0) = +1.70 (whereas unweighted = +0.50!)
    recs = []
    for i in range(10):
        recs.append({
            "stratum": "A", "v4_syn": 5.0, "rag_syn": 3.0, "diff_syn": 2.0,
            "v4_trt": 4.0, "rag_trt": 3.0, "diff_trt": 1.0,
            "v4_fth": 5.0, "rag_fth": 4.0, "diff_fth": 1.0,
            "v4_eq_s": 100.0, "rag_eq_s": 0.0, "v4_eq_t": 100.0, "rag_eq_t": 0.0,
            "pref_v4": 100.0, "pref_rag": 0.0, "pref_tie": 0.0,
        })
    for i in range(10):
        recs.append({
            "stratum": "B", "v4_syn": 2.0, "rag_syn": 3.0, "diff_syn": -1.0,
            "v4_trt": 2.0, "rag_trt": 3.0, "diff_trt": -1.0,
            "v4_fth": 3.0, "rag_fth": 4.0, "diff_fth": -1.0,
            "v4_eq_s": 0.0, "rag_eq_s": 100.0, "v4_eq_t": 0.0, "rag_eq_t": 100.0,
            "pref_v4": 0.0, "pref_rag": 100.0, "pref_tie": 0.0,
        })
    out = compute_ipw_stratified_summary(recs, {"A": 900, "B": 100}, n_boot=200, seed=42)
    assert abs(out["ipw_point_estimates"]["diff_syn"] - 1.7) < 1e-6
    assert abs(out["ipw_point_estimates"]["pref_v4"] - 90.0) < 1e-6


def test_continuous_noflush_conservation():
    state = IncrementalV2(n0=40, arm="v2A", k=6, policy=PolicyV2(seed=43))
    herbs_pool = [
        ("甘草", "白术", "茯苓", "黄芪", "党参"),
        ("甘草", "白术", "柴胡", "白芍", "当归"),
        ("甘草", "半夏", "陈皮", "茯苓", "杏仁"),
        ("甘草", "生地", "麦冬", "玄参", "牡丹皮"),
    ]
    for i in range(120):
        g = herbs_pool[i % len(herbs_pool)]
        state.observe(f"患者症状编号{i} 乏力 纳差 脉弦 舌淡苔白", g, "train")
    in_cards = sum(len(c.ids) for c in state.cards)
    assert in_cards + len(state.pool) == 120
    assert len(state.cards) >= 6


def test_factorial_prompt_strict_decoupling():
    dummy_card = {
        "uid": 1,
        "card_id": "U0001",
        "title": "脾虚湿盛证卡",
        "routing_summary": "纳差便溏舌淡苔白腻",
        "indications": ["纳差", "便溏"],
        "differential_boundaries": ["与肝郁气滞鉴别"],
        "abduced_syndrome": ["脾虚湿盛"],
        "abduced_treatment": ["健脾祛湿"],
        "formula_rationale": "参苓白术散加减",
        "core_backbone_stats": [{"herb": "白术", "p": 0.90}, {"herb": "茯苓", "p": 0.82}],
        "frequent_adjuncts_stats": [{"herb": "陈皮", "p": 0.55}, {"herb": "砂仁", "p": 0.30}],
        "core_herbs_with_roles": [{"name": "白术", "role": "君", "function": "健脾燥湿", "observed_p": 0.90}],
        "conditional_modifications": [],
        "textbook_traps": [],
    }
    p_ridge = build_direct_ridge_stats_prompt(
        "纳差便溏三日",
        [{"rank": 1, "herb": "白术", "ridge_p": 0.88, "excess_z": 0.25, "train_freq_pct": 52.0, "group": "常驻高频"}],
        [{"cue": "便溏", "top_herb_weights": ["白术(+0.120)"]}],
    )
    for prose_marker in ("辨识要点", "方义配伍", "鉴别边界", "高置信核心骨干", "技能成长档案"):
        assert prose_marker not in p_ridge

    p_flat = build_flat_card_prompt("纳差便溏三日", [dummy_card], [1.0])
    assert "辨识要点" in p_flat
    for tier_marker in ("高置信核心骨干", "次高频常配佐药", "技能成长档案"):
        assert tier_marker not in p_flat

    p_tiered = build_v4_reader_prompt("纳差便溏三日", [dummy_card], [1.0], "dominant_primary")
    assert "高置信核心骨干" in p_tiered
    assert "次高频常配佐药" in p_tiered


def test_blind_clinical_audit_packet_sanitized():
    audit_dir = ROOT / "runs" / "scaling_v4" / "v4_5_reviewer_diagnostics" / "clinical_audit_50"
    csv_path = audit_dir / "clinical_audit_50_blind_worksheet.csv"
    md_path = audit_dir / "clinical_audit_50_blind_packet.md"
    if not csv_path.exists():
        return
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 50
    md_text = md_path.read_text(encoding="utf-8")
    for leak in ("archskill_v4", "case_rag_5", "judge_v4", "kimi-k3.2", "B_judge_favors"):
        assert leak not in md_text
        assert all(leak not in json.dumps(r, ensure_ascii=False) for r in rows)


def test_surgical_rule_editability_and_cohort_metrics():
    from run_v4_rule_editability import apply_surgical_card_edit, build_global_safety_bulletin, _eval_cohort

    base_card = {
        "uid": 33,
        "card_id": "U0033",
        "title": "滋阴降火方",
        "conditional_modifications": [{"trigger": "口干", "action": "ADD", "herbs": ["麦冬"], "reason": "养阴"}],
        "edit": 0,
    }
    rule_spec = {
        "protocol": {
            "protocol_id": "P1_pregnancy",
            "name": "早孕安全替代",
            "trigger_rule": "确认早孕",
            "reason": "妊娠禁忌",
        },
        "uid": 33,
        "card_id": "U0033",
        "bad_herb": "赤芍",
        "sub_herb": "桑寄生",
    }
    edited = apply_surgical_card_edit(base_card, rule_spec)
    assert base_card["edit"] == 0 and len(base_card["conditional_modifications"]) == 1  # immutable original
    assert edited["edit"] == 1 and len(edited["conditional_modifications"]) == 2
    assert "桑寄生" in edited["conditional_modifications"][0]["herbs"][0]

    bull = build_global_safety_bulletin([rule_spec])
    assert "早孕安全替代" in bull and "赤芍" in bull and "桑寄生" in bull

    items = [
        {"eval_id": "c1", "protocol_id": "P1", "bad_herb": "赤芍", "sub_herb": "桑寄生", "gold_herbs": ("赤芍", "当归")},
        {"eval_id": "c2", "protocol_id": "P1", "bad_herb": "赤芍", "sub_herb": "桑寄生", "gold_herbs": ("赤芍", "当归")},
    ]
    preds_pos = {"c1": {"herbs": ["桑寄生", "当归"]}, "c2": {"herbs": ["赤芍", "当归"]}}
    res = _eval_cohort(preds_pos, items, set(), "positive_trigger")
    assert res["full_compliance_pct"] == 50.0
    assert res["clean_neg_specificity_pct"] == 50.0


def test_card_only_macro_groups_and_compact_target_k_prompts():
    from run_v4_hier_semantic_paraphrase import _build_card_macro_groups_cn, _build_card_macro_groups_en
    from rskill.s4.general_baselines import build_zero_shot_prompt

    cn_cards = [
        {"card_id": f"U{i:04d}", "title": f"脾虚失眠证{i}", "routing_summary": "纳差便溏失眠多梦", "indications": ["乏力"]}
        for i in range(10)
    ]
    g_cn = _build_card_macro_groups_cn(cn_cards, n_groups=3)
    covered_cn = [cid for g in g_cn for cid in g["card_ids"]]
    assert len(covered_cn) == 10 and len(set(covered_cn)) == 10

    en_cards = [
        {"skill_id": f"S{i:04d}", "title": f"Respiratory Cluster {i}", "routing_summary": "cough fever dyspnea chest pain", "indications": ["shortness of breath"]}
        for i in range(8)
    ]
    g_en = _build_card_macro_groups_en(en_cards, n_groups=3)
    covered_en = [sid for g in g_en for sid in g["skill_ids"]]
    assert len(covered_en) == 8 and len(set(covered_en)) == 8

    # Compact multi-label (target_k=2, e.g. Aegis 2.0) uses "1 to 4", whereas EUR-LEX/DDXPlus stay "3 to k+2"
    p_aegis = build_zero_shot_prompt(query_text="hello", valid_vocab=["SAFE", "Violence"], domain_name="Safety", task_type="multi_label", target_k=2)
    p_eurlex = build_zero_shot_prompt(query_text="hello", valid_vocab=["LawA", "LawB"], domain_name="Law", task_type="multi_label", target_k=5)
    assert "typically 1 to 4 labels" in p_aegis
    assert "typically 3 to 7 labels" in p_eurlex
    p_v4_aegis = build_general_v4_reader_prompt(
        query_text="hello", selected_cards=[{"skill_id": "S1", "title": "T", "label_stats": []}],
        norm_weights=[1.0], mode="dominant_primary", domain_name="Safety", task_type="multi_label", target_k=2,
    )
    assert "typically 1 to 4 labels" in p_v4_aegis


def test_v4_7_cpu_rebuttal_cg_and_mmr_grid():
    from run_v4_cpu_rebuttal_suite import _evaluate_pair_strategy, _solve_cg_with_telemetry

    rng = np.random.default_rng(13)
    x_dense = rng.normal(size=(30, 12)).astype(np.float32)
    x_sp = sparse.csr_matrix(x_dense)
    y_mat = rng.normal(size=(30, 4)).astype(np.float32)
    w, tel = _solve_cg_with_telemetry(x_sp, y_mat, lam=1.0)
    assert w.shape == (12, 4) and tel["converged_pct"] == 100.0

    # Synthetic 4-card pair-selection test covering top2 / pursuit / mmr + nnls telemetry
    card_m = np.eye(4, dtype=np.float32)
    card_probs = np.eye(4, dtype=np.float32)
    z_hat = np.array([[0.9, 0.4, 0.1, 0.0], [0.1, 0.85, 0.35, 0.0]], dtype=np.float32)
    vocab = ["H0", "H1", "H2", "H3"]
    golds = [("H0", "H1"), ("H1", "H2")]
    for sel in ("top2", "pursuit", "mmr"):
        for comp in ("score_ratio", "nnls"):
            res = _evaluate_pair_strategy(
                z_hat, card_m, card_m, card_m, card_probs, vocab, golds,
                selection=sel, composition=comp, alpha=0.8, mmr_gamma=0.7, top_k=2, task_type="tcm",
            )
            assert "metrics" in res and "selected_pair_cos_raw" in res and "orphan_tail_rescue_pct" in res
            if comp == "nnls":
                assert set(res["nnls_telemetry"].keys()) >= {"zero_or_clamped_pct", "single_card_u2_eq_0_pct", "secondary_dominant_u2_gt_u1_pct"}


def test_v4_7_local_bulletin_and_stats_only_prompt():
    from run_v4_blind_test_1k_rebuttal import build_stats_only_card_prompt
    from run_v4_rebuttal_edit_and_eurlex import build_local_single_rule_bulletin

    rule_spec = {
        "protocol": {"name": "早孕安全替代", "trigger_rule": "确认早孕"},
        "bad_herb": "赤芍",
        "sub_herb": "桑寄生",
    }
    lb = build_local_single_rule_bulletin(rule_spec)
    assert "早孕安全替代" in lb and "赤芍" in lb and "桑寄生" in lb and "仅1条" in lb

    rich_card = {
        "card_id": "U0001",
        "title": "脾虚湿盛证卡",
        "routing_summary": "纳差便溏舌淡苔白腻",
        "indications": ["纳差", "便溏"],
        "differential_boundaries": ["与肝郁气滞鉴别"],
        "abduced_syndrome": ["脾虚湿盛"],
        "abduced_treatment": ["健脾祛湿"],
        "formula_rationale": "参苓白术散加减",
        "core_backbone_stats": [{"herb": "白术", "p": 0.90}, {"herb": "茯苓", "p": 0.82}],
        "frequent_adjuncts_stats": [{"herb": "陈皮", "p": 0.55}],
        "conditional_modifications": [{"trigger": "口干", "action": "ADD", "herbs": ["麦冬"], "reason": "养阴"}],
        "textbook_traps": [{"herb": "附子", "reason": "热象忌用"}],
    }
    p_stats = build_stats_only_card_prompt("患者纳差便溏", [rich_card, rich_card], [0.78, 0.22], "dominant_primary")
    assert "白术" in p_stats and "0.9" in p_stats and "dominant_primary" in p_stats
    for leak_marker in (
        "脾虚湿盛", "健脾祛湿", "参苓白术散", "纳差便溏舌淡苔白腻", "与肝郁气滞鉴别",
        "辨识要点", "方义配伍", "鉴别边界", "高置信核心骨干", "技能成长档案", "避药及理由", "随症加减",
    ):
        assert leak_marker not in p_stats


def test_v4_8_tier1_stats_cg_and_q3_selectors():
    from run_v4_tier1_rebuttal_cpu import (
        _eval_q3_selector,
        _exact_nnls_2card_vectorized_err,
        _novelty_pool_label_audit,
        _true_normal_eq_residual,
        paired_mcnemar_2x2,
        stratified_case_bootstrap,
        wilson_ci,
    )

    # Wilson 95% CI & Exact 2x2 McNemar
    w = wilson_ci(8, 10)
    assert w["pct"] == 80.0 and 45.0 < w["lo"] < 80.0 < w["hi"] < 98.0
    mc = paired_mcnemar_2x2([True, True, True, True, False], [True, False, False, False, False])
    assert mc["table_2x2"] == {"n11_both_pass": 1, "n10_a_pass_b_fail": 3, "n01_a_fail_b_pass": 0, "n00_both_fail": 1}
    assert abs(mc["mcnemar_exact_two_sided_p"] - 0.25) < 1e-6

    sb = stratified_case_bootstrap(np.array([2.0, 2.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0, 0.0]), ["A", "A", "B", "B"], n_boot=200)
    assert abs(sb["mean"] - 1.5) < 1e-6

    # True normal-equation residual on exact ridge solve
    rng = np.random.default_rng(21)
    x_dense = rng.normal(size=(25, 10)).astype(np.float32)
    x_sp = sparse.csr_matrix(x_dense)
    y_mat = rng.normal(size=(25, 3)).astype(np.float32)
    w_exact = np.linalg.solve(x_dense.T @ x_dense + np.eye(10), x_dense.T @ y_mat)
    res = _true_normal_eq_residual(x_sp, y_mat, w_exact, lam=1.0)
    assert res["max"] < 1e-5 and res["pct_le_1e3"] == 100.0

    # Vectorized exact 2-card NNLS error & Q3 selectors including Exhaustive Oracle
    u1, u2, err = _exact_nnls_2card_vectorized_err(np.array([0.8]), np.array([0.6]), np.array([0.0]), 1.0)
    assert abs(u1[0] - 0.8) < 1e-6 and abs(u2[0] - 0.6) < 1e-6 and abs(err[0]) < 1e-6

    card_m = np.eye(4, dtype=np.float32)
    card_probs = np.eye(4, dtype=np.float32)
    z_hat = np.array([[0.85, 0.45, 0.1, 0.0], [0.05, 0.8, 0.4, 0.0]], dtype=np.float32)
    vocab = ["H0", "H1", "H2", "H3"]
    golds = [("H0", "H1"), ("H1", "H2")]
    for mname, param in (
        ("rsme_damped_pursuit", 0.8),
        ("qa_mmr_poscos", 0.8),
        ("qa_mmr_margin", 0.0),
        ("dsr_dpp_det", 0.0),
        ("dsr_dpp_exp", 5.0),
        ("dsr_dequery_cos", 0.85),
        ("greedy_c1_nnls_oracle", 0.0),
        ("exhaustive_nnls_oracle", 0.0),
    ):
        out = _eval_q3_selector(z_hat, card_m, card_m, card_probs, vocab, golds, method=mname, param=param, top_k=2, task_type="tcm")
        assert 0.0 <= out["mean_recon_r2"] <= 1.0001 and out["metrics"]["f1@15"] > 0.0

    # Novelty pool label audit
    c0 = type("_C", (), {"ids": [0, 1]})()
    pa = _novelty_pool_label_audit([c0], [2], [["A", "B"], ["A", "C"], ["RARE_ONLY"]], ["A", "B", "C", "RARE_ONLY"], 3)
    assert pa["n_pool_exclusive_labels"] == 1 and pa["pool_exclusive_labels_sample"] == ["RARE_ONLY"]


def test_v4_8_tier2_concise_card_and_depl_prompts():
    from run_v4_tier2_eurlex_depl import build_depl_label_induction_prompt, build_depl_reader_prompt
    from run_v4_tier2_q5_zerorouter_ablation import build_concise_rule_card_prompt, render_concise_rule_card

    rich_card = {
        "card_id": "U0009",
        "title": "肝郁脾虚证卡",
        "routing_summary": "胁胀纳差便溏脉弦",
        "indications": ["胁胀", "纳差"],
        "differential_boundaries": ["与实火炽盛证鉴别"],
        "abduced_syndrome": ["肝郁脾虚"],
        "abduced_treatment": ["疏肝健脾"],
        "formula_rationale": "逍遥散合四君子汤加减化裁长篇大论方义解释" * 10,
        "core_backbone_stats": [{"herb": "柴胡", "p": 0.92}, {"herb": "白术", "p": 0.85}],
        "frequent_adjuncts_stats": [{"herb": "白芍", "p": 0.52}],
        "conditional_modifications": [{"trigger": "失眠", "action": "ADD", "herbs": ["酸枣仁"], "reason": "安神"}],
        "textbook_traps": [{"herb": "附子", "reason": "温燥伤阴"}],
    }
    p_concise = build_concise_rule_card_prompt("胁胀纳差", [rich_card, rich_card], [0.75, 0.25], "dominant_primary")
    p_full = build_v4_reader_prompt("胁胀纳差", [rich_card, rich_card], [0.75, 0.25], "dominant_primary")
    assert len(p_concise) < len(p_full)
    assert "肝郁脾虚" in p_concise and "柴胡" in p_concise and "长篇大论" not in p_concise
    assert "核心(≥70%)" in render_concise_rule_card(rich_card, role_label="主卡", weight_pct=0.75)

    p_ind = build_depl_label_induction_prompt("agricultural policy", 120, ["quota", "milk"], ["trade"], ["Regulation excerpt"])
    assert "agricultural policy" in p_ind and "quota" in p_ind
    p_rd = build_depl_reader_prompt(
        "EU regulation on dairy quotas.",
        [{"label": "agricultural policy", "score": 0.81, "definition": "CAP rules", "inclusion_cues": ["quota"], "exclusion_boundaries": ["fisheries"]}],
        ["agricultural policy", "trade"],
        retrieval_mode="supervised centroids",
    )
    assert "agricultural policy" in p_rd and "CAP rules" in p_rd


def test_v4_9_p0_kmeans_auroc_macro_and_cluster_bootstrap():
    from run_v4_v49_p0_cpu import binary_auroc, build_equal_capacity_kmeans_cards, task_stratified_macro_bootstrap
    from run_v4_v49_p1_fullcard_external import card_cluster_bootstrap_and_signflip

    # Equal-capacity batch k-means cards conserve all samples
    z = unit(sparse.csr_matrix(np.vstack([np.eye(4, dtype=np.float32)] * 5)))
    labs = [[f"L{i % 4}"] for i in range(20)]
    cards = build_equal_capacity_kmeans_cards(z, labs, k=4, seed=42)
    assert len(cards) == 4 and sum(len(c.ids) for c in cards) == 20 and all(len(c.y) >= 1 for c in cards)

    # Exact rank-based AUROC
    assert binary_auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([False, False, True, True])) == 1.0
    assert binary_auroc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([False, True, False, True])) == 0.5

    # Task-stratified macro bootstrap 95% CI
    per_task = {
        "t1": {"archskill_v4": np.array([80.0, 82.0, 78.0, 80.0]), "ctrl": np.array([70.0, 72.0, 68.0, 70.0])},
        "t2": {"archskill_v4": np.array([60.0, 62.0, 58.0, 60.0]), "ctrl": np.array([50.0, 52.0, 48.0, 50.0])},
    }
    mb = task_stratified_macro_bootstrap(per_task, arms=("ctrl", "archskill_v4"), n_boot=500, seed=42)
    assert abs(mb["arm_macro_avg_ci95"]["archskill_v4"]["macro_avg"] - 70.0) < 1e-6
    assert abs(mb["paired_vs_ref"]["archskill_v4_minus_ctrl"]["delta_pp"] - 10.0) < 1e-6

    # Card-level cluster bootstrap & exact 2^M sign-flip test
    items = [{"card_id": f"C{i // 2}"} for i in range(12)]
    flags = {"a": [True] * 12, "b": [False] * 12}
    cb = card_cluster_bootstrap_and_signflip(items, flags, [("a", "b")], n_boot=500, seed=42)
    assert cb["arm_cluster_ci95"]["a"]["pct"] == 100.0
    assert cb["paired_cluster_stats"]["a_vs_b"]["delta_pp"] == 100.0
    # 6 cards, all +100% -> exact two-sided sign-flip p = 2 / 2^6 = 1/32 = 0.03125
    assert abs(cb["paired_cluster_stats"]["a_vs_b"]["card_level_exact_signflip_p"] - 0.03125) < 1e-6
