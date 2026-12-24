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
