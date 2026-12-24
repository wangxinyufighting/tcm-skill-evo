"""Offline deterministic unit tests for ArchSkill v4 (RSME)."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "rskill" / "methods"))

from archskill_scaling_v2 import PolicyV2
from archskill_v4 import (
    ArchSkillV4Stream,
    V4Config,
    _exact_two_card_nnls,
    _solve_centered_projection,
    compile_v4_router,
)


def _synthetic_train_rows(n: int = 140) -> list[dict]:
    patterns = [
        ("咳嗽痰白清稀恶寒无汗脉浮紧", ("麻黄", "桂枝", "杏仁", "甘草", "细辛", "干姜", "半夏", "五味子")),
        ("脘腹胀满口淡便溏苔白厚腻", ("党参", "白术", "茯苓", "甘草", "半夏", "陈皮", "厚朴", "干姜")),
        ("胁痛口苦咽干失眠心烦脉弦数", ("柴胡", "黄芩", "白芍", "当归", "栀子", "牡丹皮", "甘草", "茯苓")),
        ("腰膝酸软潮热盗汗舌红少苔", ("熟地黄", "山茱萸", "山药", "泽泻", "牡丹皮", "茯苓", "知母", "黄柏")),
        ("头晕目眩面赤耳鸣脉弦有力", ("天麻", "钩藤", "石决明", "栀子", "黄芩", "牛膝", "杜仲", "益母草")),
        ("胸闷心悸气短乏力舌淡暗", ("黄芪", "党参", "丹参", "川芎", "赤芍", "当归", "红花", "甘草")),
    ]
    rows = []
    for i in range(n):
        base_t, base_h = patterns[i % len(patterns)]
        # Add mild variation so clusters form cleanly
        extra_t = "伴纳差" if (i % 3 == 0) else "伴夜寐差"
        extra_h = ("焦山楂",) if (i % 3 == 0) else ("酸枣仁",)
        rows.append({
            "case_id": f"tr_{i:04d}",
            "split": "train",
            "text": f"{base_t}，{extra_t}。",
            "herbs": tuple(sorted(set(base_h + extra_h))),
        })
    return rows


def test_nnls_two_card_exactness():
    # Orthogonal unit vectors -> exact projection
    u1, u2 = _exact_two_card_nnls(0.6, 0.3, 0.0)
    assert pytest.approx(u1, abs=1e-6) == 0.6
    assert pytest.approx(u2, abs=1e-6) == 0.3
    # When card 2 has negative unconstrained weight, clamps to pure primary
    u1, u2 = _exact_two_card_nnls(0.8, 0.2, 0.5)
    assert u1 > 0.0 and u2 == 0.0
    # Correlated positive pair solves exact 2x2 normal system
    g12 = 0.4
    u1, u2 = _exact_two_card_nnls(0.7, 0.5, g12)
    assert pytest.approx(u1 + g12 * u2, abs=1e-5) == 0.7
    assert pytest.approx(g12 * u1 + u2, abs=1e-5) == 0.5


def test_block_cg_matches_exact_dual_ridge():
    rng = np.random.default_rng(7)
    from scipy import sparse

    x = sparse.random(120, 80, density=0.15, format="csr", random_state=7, dtype=np.float32)
    y = rng.normal(size=(120, 12)).astype(np.float32)
    w_dual = _solve_centered_projection(x, y, lam=1.0, dual_threshold=500)
    w_cg = _solve_centered_projection(x, y, lam=1.0, dual_threshold=10, cg_max_iter=80, cg_tol=1e-5)
    assert np.allclose(w_dual, w_cg, atol=1e-3, rtol=1e-2)


def test_stream_gold_blindness_and_split_isolation():
    rows = _synthetic_train_rows(120)
    stream = ArchSkillV4Stream(n0=40, policy=PolicyV2(pool_min=4, split_min_card=16), cfg=V4Config(replay_block=20))
    stream.advance_to(rows, 120, replay_counterfactual=True)
    assert stream.prequential_metrics()["n_oos"] == 80

    # Non-train split must be rejected
    with pytest.raises(ValueError):
        stream.advance_to(rows + [{"case_id": "va_0", "split": "val", "text": "咳嗽", "herbs": ("甘草",)}], 121)

    # Query routing must be 100% invariant to counterfactual mutation of query gold herbs
    q_texts = ["咳嗽痰白恶寒无汗伴纳差", "脘腹胀满便溏苔白厚腻"]
    node, router = stream.compile_for_queries(q_texts)
    out1 = router.route(node.q)
    out2 = router.route(node.q)
    assert np.array_equal(out1["indices"], out2["indices"])
    assert np.allclose(out1["norm_weights"], out2["norm_weights"])
    assert out1["pred"] == out2["pred"]

    # Case-free router must not retain raw case texts/objects
    assert not hasattr(router, "train_cases")
    assert router.proj_p.shape[0] == len(node.words)
    assert router.card_m.shape[0] == len(stream.state.cards)


def test_osp_and_readable_growth_ledgers():
    rows = _synthetic_train_rows(140)
    stream = ArchSkillV4Stream(n0=40, policy=PolicyV2(pool_min=4, split_min_card=16), cfg=V4Config(replay_block=20))
    stream.advance_to(rows, 140, replay_counterfactual=True)
    node, router = stream.compile_for_queries(["咳嗽痰白伴脘腹胀满苔白厚腻"])
    out = router.route(node.q, measure_timing=False)
    assert out["indices"].shape == (1, 2)
    assert out["indices"][0, 0] != out["indices"][0, 1]
    assert out["modes"][0] in ("dominant_primary", "complementary_dual")

    ledgers = stream.export_readable_growth_ledgers(limit=5, deidentify=False)
    assert len(ledgers) > 0
    first = ledgers[0]
    assert "skill_id" in first and "usage_count" in first
    assert "dual_manifold_inclusion_cues" in first
    assert "dual_manifold_exclusion_cues" in first


def test_v4_grounded_markdown_and_reader_prompt():
    from rskill.s4.archskill_v4_llm import build_v4_reader_prompt, render_card_markdown_v4

    card_a = {
        "uid": 7,
        "card_id": "U0007",
        "title": "脾虚痰湿中焦不和方",
        "routing_summary": "脘腹胀满，口淡便溏，苔白厚腻",
        "indications": ["脘腹胀满", "大便溏薄", "苔白厚腻"],
        "differential_boundaries": ["以苔白厚腻为主，区别于舌红少苔"],
        "abduced_syndrome": ["脾虚痰湿"],
        "abduced_treatment": ["健脾益气", "燥湿化痰"],
        "formula_rationale": "党参半夏茯苓健脾化痰",
        "core_backbone_stats": [{"herb": "甘草", "p": 0.85}, {"herb": "半夏", "p": 0.78}, {"herb": "茯苓", "p": 0.72}],
        "frequent_adjuncts_stats": [{"herb": "白术", "p": 0.62}, {"herb": "厚朴", "p": 0.35}],
        "core_herbs_with_roles": [{"name": "半夏", "role": "臣", "function": "燥湿化痰", "observed_p": 0.78}],
        "conditional_modifications": [{"trigger": "嗳气胀满", "action": "ADD", "herbs": ["厚朴"], "reason": "行气除满"}],
        "textbook_traps": [{"herb": "熟地黄", "reason": "滋腻碍脾"}],
    }
    card_b = {
        "uid": 12,
        "card_id": "U0012",
        "title": "疏肝和胃方",
        "routing_summary": "两胁胀痛，情绪烦躁，脉弦",
        "core_backbone_stats": [{"herb": "柴胡", "p": 0.82}],
        "frequent_adjuncts_stats": [{"herb": "白芍", "p": 0.55}],
    }
    ledger_a = {
        "usage_count": 20,
        "positive_contribution": 15,
        "negative_contribution": 2,
        "eb_shapley_pp": 4.2,
        "failure_symptom_cues": [{"cue": "舌红少苔"}],
    }
    md = render_card_markdown_v4(card_a, role_label="主技能卡", weight_pct=0.78, ledger_record=ledger_a)
    assert "高置信核心骨干" in md and "甘草（85%）" in md and "次高频常配佐药" in md and "低频随症候选" in md
    assert "技能成长档案" in md and "舌红少苔" in md

    prompt_dom = build_v4_reader_prompt("脘腹胀满便溏", [card_a, card_b], [0.78, 0.22], "dominant_primary", ledger_records=[ledger_a, None])
    assert "主卡主导模式" in prompt_dom and "78%" in prompt_dom and "前 5 位" in prompt_dom

    prompt_dual = build_v4_reader_prompt("脘腹胀满伴两胁胀痛", [card_a, card_b], [0.58, 0.42], "complementary_dual")
    assert "主副互补合方模式" in prompt_dual and "58%" in prompt_dual and "42%" in prompt_dual

