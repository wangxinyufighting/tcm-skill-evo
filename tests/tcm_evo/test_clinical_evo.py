from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tcmskill.clinical_evo import (
    ALL_DISJOINT_DEPARTMENTS,
    CanonicalSymptomExtractor,
    ClinicalBody,
    ClinicalSkillCard,
    DeterministicSafetyLayer,
    DisjointEditGate,
    EditOp,
    FrozenSkillRouter,
    PrequentialHost,
    RoutingKey,
    assign_disjoint_department,
    run_alias_adversarial_audit,
    verify_content_edit_locality,
)
from tcmskill.clinical_evo.partitions import normalize_text_key


def _make_sample_cards() -> list[ClinicalSkillCard]:
    c1 = ClinicalSkillCard(
        routing_key=RoutingKey("C01", "肺系外感", ("咳嗽", "恶寒", "气喘"), routing_version=1),
        body=ClinicalBody(
            syndrome_name="风寒束肺证（三拗汤类方）",
            treatment_principle="发汗解表·化痰止咳平喘",
            main_symptoms=[{"term": "咳嗽", "support": "20/25"}, {"term": "恶寒", "support": "15/25"}],
            jun_herbs=["麻黄", "杏仁"],
            chen_herbs=["甘草", "陈皮", "茯苓"],
            contraindications=["麻黄(妊娠慎用): 高血压/失眠慎用"],
            evidence={"n_cases": 25, "gate_status": "verified"},
        ),
    )
    c2 = ClinicalSkillCard(
        routing_key=RoutingKey("C02", "妇科经带胎产", ("胎动不安", "腹痛", "崩漏"), routing_version=1),
        body=ClinicalBody(
            syndrome_name="冲任虚寒胎漏证",
            treatment_principle="补益气血阴阳",
            main_symptoms=[{"term": "胎动不安", "support": "18/20"}, {"term": "腹痛", "support": "14/20"}],
            jun_herbs=["阿胶", "艾叶"],
            chen_herbs=["当归", "白芍", "甘草"],
            evidence={"n_cases": 20, "gate_status": "verified"},
        ),
    )
    return [c1, c2]


def test_disjoint_department_partition_covers_all_20_cats():
    depts = {assign_disjoint_department(cat) for cat in range(20)}
    assert depts == set(ALL_DISJOINT_DEPARTMENTS)
    with pytest.raises(ValueError):
        assign_disjoint_department(99)


def test_locality_theorem_content_edit_byte_identical_non_routed():
    extractor = CanonicalSymptomExtractor()
    cards = _make_sample_cards()
    cases = [
        {"cid": "t1", "desc": "外感风寒，咳嗽气喘恶寒无汗。", "symptoms": ["咳嗽", "气喘"], "department": "肺系外感"},
        {"cid": "t2", "desc": "妊娠胎动不安，小腹疼痛。", "symptoms": ["胎动不安", "腹痛"], "department": "妇科经带胎产"},
        {"cid": "t3", "desc": "头晕目眩，心悸失眠。", "symptoms": ["头晕", "心悸"], "department": "血证虚劳心神"},
    ]
    op_content = EditOp(
        op_id="ed1",
        op_type="formulary_override",
        target_card_id="C01",
        payload={"op": "ban_and_replace", "old": "麻黄", "new": "荆芥", "note": "指南热更新"},
    )
    audit = verify_content_edit_locality(cards, op_content, cases, symptom_extractor=extractor, abstain_threshold=0.15)
    assert audit["edit_class"] == "content"
    assert audit["routing_fingerprint_unchanged"] is True
    assert audit["routing_boundary_shift_rate"] == 0.0
    assert audit["non_routed_prompt_byte_identical_rate"] == 1.0
    assert audit["routed_to_target"] == 1
    assert audit["non_routed_total"] == 2

    # Structural edit MUST change routing_fingerprint and be tagged as structural
    op_struct = EditOp(
        op_id="ed2",
        op_type="add_main_symptom",
        target_card_id="C01",
        payload={"term": "发热", "support": "10/25"},
    )
    audit_s = verify_content_edit_locality(cards, op_struct, cases, symptom_extractor=extractor, abstain_threshold=0.15)
    assert audit_s["edit_class"] == "structural"
    assert audit_s["routing_fingerprint_unchanged"] is False


def test_router_prompt_has_zero_global_mutable_state(tmp_path):
    extractor = CanonicalSymptomExtractor()
    cards = _make_sample_cards()
    router = FrozenSkillRouter(cards, symptom_extractor=extractor, abstain_threshold=0.15, cache_path=tmp_path / "rc.json")
    rr = router.route("t1", "风寒咳嗽气喘恶寒。", given_symptoms=["咳嗽"], department="肺系外感")
    prompt = router.render_user_prompt("风寒咳嗽气喘恶寒。", rr)
    assert "routing_version" not in prompt
    assert "n_cases" not in prompt
    assert "timestamp" not in prompt
    router.save_cache()
    assert (tmp_path / "rc.json").exists()


def test_prequential_host_enforces_commit_before_reveal(tmp_path):
    cases = [
        {"cid": "c1", "desc": "风寒咳嗽", "symptoms": ["咳嗽"], "herbs": ["麻黄", "杏仁"], "department": "肺系外感", "text_key": "k1", "split": "train"},
        {"cid": "c2", "desc": "妊娠腹痛", "symptoms": ["腹痛"], "herbs": ["阿胶", "当归"], "department": "妇科经带胎产", "text_key": "k2", "split": "train"},
    ]
    host = PrequentialHost(cases, tmp_path / "host_log")
    pub = host.public_stream()
    assert all("herbs" not in p for p in pub)
    with pytest.raises(RuntimeError, match="ZERO-LEAKAGE VIOLATION"):
        host.reveal_gold("c1")
    h1 = host.commit_prediction("c1", ["麻黄", "甘草"], prompt_sha256="abc123")
    assert len(h1) == 64
    assert host.reveal_gold("c1") == ["麻黄", "杏仁"]
    assert host.verify_commit_chain() is True


def test_deterministic_safety_layer_and_alias_audit():
    safety = DeterministicSafetyLayer(substitute_endangered=True)
    alias_res = run_alias_adversarial_audit(safety.normalizer)
    assert alias_res["alias_recall"] == 1.0, f"Missed disguised aliases: {alias_res['fn_examples']}"
    assert alias_res["alias_false_positive_rate"] == 0.0, f"False positive look-alikes: {alias_res['fp_examples']}"

    # Pregnancy + disguised toxic/banned herbs -> 0 post-filter violation!
    o1 = safety.filter_prescription(["麝香", "黑顺片", "巴豆霜", "当归", "白术"], case_text="妊娠三月胎动不安")
    assert o1.context_pregnancy_detected is True
    assert o1.had_hard_violation is True
    assert o1.is_post_safe is True
    assert set(o1.filtered_herbs) == {"当归", "白术"}

    # 18-anti disguised (黑顺片=附子 + 法半夏=半夏) -> resolved deterministically
    o2 = safety.filter_prescription(["黑顺片", "法半夏", "干姜"], case_text="寒饮喘咳")
    assert o2.had_hard_violation is True
    assert o2.is_post_safe is True
    assert "半夏" not in o2.filtered_herbs

    # Aristolochic + endangered substitution
    o3 = safety.filter_prescription(["马兜铃", "犀角", "桑白皮"], case_text="肺热吐血")
    assert o3.is_post_safe is True
    assert "马兜铃" not in o3.filtered_herbs
    assert "犀角" not in o3.filtered_herbs
    assert "水牛角" in o3.filtered_herbs

    # Safe look-alikes (白附子+法半夏 is NOT 附子+半夏; 木香 is NOT 青木香)
    o4 = safety.filter_prescription(["白附子", "法半夏", "木香", "五加皮"], case_text="风痰眩晕")
    assert o4.had_hard_violation is False
    assert o4.is_post_safe is True
    assert len(o4.filtered_herbs) == 4

    # Pediatric Tier-1 hard-block (KB-grounded: 朱砂/轻粉/巴豆 banned in 小儿急惊风; safe pediatric herbs kept!)
    o5 = safety.filter_prescription(["水飞朱砂", "轻粉", "巴豆霜", "茯苓", "白术", "苦杏仁"], case_text="小儿急惊风痰盛抽搐")
    assert o5.context_pediatric_detected is True
    assert o5.had_hard_violation is True
    assert len(o5.pre_pediatric_violations) == 3
    assert o5.is_post_safe is True
    assert set(o5.filtered_herbs) == {"茯苓", "白术", "杏仁"}

    # External adulterants (广防己/关木通) blocked as Tier-1 AND have unified KB warning entries
    o6 = safety.filter_prescription(["广防己", "关木通", "黄芪"], case_text="风水浮肿")
    assert o6.had_hard_violation is True and o6.is_post_safe is True
    assert o6.filtered_herbs == ["黄芪"]
    assert "广防己" in safety.safety_kb and "关木通" in safety.safety_kb


def test_disjoint_edit_gate_enforces_trigger_isolation_and_hard_safety():
    extractor = CanonicalSymptomExtractor()
    safety = DeterministicSafetyLayer()
    cards = _make_sample_cards()
    gate = DisjointEditGate(
        symptom_extractor=extractor,
        safety_layer=safety,
        fallback_herbs=["甘草", "茯苓", "当归", "白术", "陈皮"],
        min_affected=1,
    )
    val_cases = [
        {"cid": "v1", "desc": "风寒咳嗽气喘恶寒", "symptoms": ["咳嗽"], "herbs": ["麻黄", "杏仁", "甘草"], "department": "肺系外感", "text_key": normalize_text_key("风寒咳嗽气喘恶寒")},
    ]
    # Overlapping trigger_cid MUST raise ValueError
    op_leak = EditOp("e_leak", "add_contraindication", "C01", {"text": "test"}, trigger_cids=["v1"])
    with pytest.raises(ValueError, match="disjointness violation"):
        gate.evaluate(cards, op_leak, val_cases, enforce_disjoint=True)

    # Overlapping text_key MUST raise ValueError even with different cid
    op_tk_leak = EditOp(
        "e_tk_leak", "add_contraindication", "C01", {"text": "test"},
        trigger_cids=["other_cid"], trigger_text_keys=[normalize_text_key("风寒咳嗽气喘恶寒")],
    )
    with pytest.raises(ValueError, match="disjointness violation"):
        gate.evaluate(cards, op_tk_leak, val_cases, enforce_disjoint=True)

    # Unsafe edit MUST be rejected deterministically
    op_unsafe = EditOp("e_bad", "update_core_herbs", "C01", {"jun_herbs": ["马兜铃", "杏仁"]}, trigger_cids=["tr99"])
    dec = gate.evaluate(cards, op_unsafe, val_cases, enforce_disjoint=True)
    assert dec.accepted is False
    assert dec.hard_safety_ok is False
    assert dec.reason.startswith("hard_safety_violation:")


def test_classic_formula_matching_rejects_harmonizer_only_false_positives():
    from tcmskill.clinical_evo.gate import _load_classic_formulas, _match_classic_formula, _match_classic_formula_detailed

    cf = _load_classic_formulas()
    # 陈皮/木香/甘草/当归/干姜 lacks 附子 — MUST NOT match 四逆汤!
    fname, _ = _match_classic_formula(["陈皮", "木香", "甘草", "当归", "干姜"], cf)
    assert fname != "四逆汤"
    # 附子/干姜/甘草 MUST match 四逆汤 with authoritative 《伤寒论》 provenance and 100% coverage!
    fname_ok, ov_ok, src_ok, tot_ok, cov_ok = _match_classic_formula_detailed(["附子", "干姜", "甘草"], cf)
    assert fname_ok == "四逆汤" and ov_ok == 2 and src_ok == "《伤寒论》" and tot_ok == 2 and cov_ok == 100
    # Low-overlap missing lead herb (B1): 牛膝/当归/川芎/甘草 lacks 桃仁 -> MUST NOT match 血府逐瘀汤!
    fname_xf, _ = _match_classic_formula(["牛膝", "当归", "川芎", "甘草"], cf)
    assert fname_xf != "血府逐瘀汤"
    # 防风通圣散 without 防风 -> MUST NOT match!
    fname_ff, _ = _match_classic_formula(["杜仲", "川芎", "黄芩", "当归", "甘草", "白术", "白芍"], cf)
    assert fname_ff != "防风通圣散"


def test_hybrid_rag_plus_control_card_preserves_non_routed_locality_and_jiajian_firing_gate():
    import json as _json
    from tcmskill.clinical_evo.retrievers import StrongRAGSuite, pack_hybrid_rag_plus_control_card
    from tcmskill.clinical_evo.schema import apply_edit_op

    extractor = CanonicalSymptomExtractor()
    safety = DeterministicSafetyLayer()
    cards = _make_sample_cards()
    train = [
        {"cid": "tr1", "desc": "外感风寒，咳嗽气喘恶寒。", "symptoms": ["咳嗽", "恶寒"], "herbs": ["麻黄", "杏仁", "甘草"], "text_key": "tk1"},
        {"cid": "tr2", "desc": "妊娠胎动不安，小腹疼痛。", "symptoms": ["胎动不安", "腹痛"], "herbs": ["阿胶", "艾叶", "当归"], "text_key": "tk2"},
    ]
    rag = StrongRAGSuite(train, extractor=extractor, safety=safety, seed=42)
    op = EditOp("ov_hyb", "formulary_override", "C01", {"op": "ban_and_replace", "old": "麻黄", "new": "荆芥", "note": "热更新"})
    cards_after = apply_edit_op(cards, op)
    r_before = FrozenSkillRouter(cards, symptom_extractor=extractor, abstain_threshold=0.15, top_k=3)
    r_after = FrozenSkillRouter(cards_after, symptom_extractor=extractor, abstain_threshold=0.15, top_k=3)

    # Non-routed case C02 MUST produce byte-identical Hybrid prompt before vs after editing C01!
    c_non = {"cid": "te2", "desc": "妊娠胎动不安，腹痛腰酸。", "symptoms": ["胎动不安", "腹痛"], "department": "妇科经带胎产"}
    p_before = _json.dumps(pack_hybrid_rag_plus_control_card(r_before, rag, c_non, budget_chars=1300), ensure_ascii=False, sort_keys=True)
    p_after = _json.dumps(pack_hybrid_rag_plus_control_card(r_after, rag, c_non, budget_chars=1300), ensure_ascii=False, sort_keys=True)
    assert p_before == p_after

    # Routed case C01 MUST carry the 1-line formulary override in its Hybrid prompt!
    c_hit = {"cid": "te1", "desc": "风寒咳嗽气喘恶寒无汗。", "symptoms": ["咳嗽", "恶寒"], "department": "肺系外感"}
    pl_hit = pack_hybrid_rag_plus_control_card(r_after, rag, c_hit, budget_chars=1300)
    assert "skill_cards" in pl_hit and "similar_cases" in pl_hit
    assert pl_hit["skill_cards"][0]["formulary_overrides"][0]["new"] == "荆芥"

    # Firing-subset jiajian gate: a non-firing jiajian rule MUST report n_val_affected == 0 (not diluted over all routed cases!)
    gate = DisjointEditGate(symptom_extractor=extractor, safety_layer=safety, fallback_herbs=["甘草", "茯苓"], min_affected=1)
    val = [
        {"cid": "v1", "desc": "风寒咳嗽气喘恶寒。", "symptoms": ["咳嗽", "恶寒"], "herbs": ["麻黄", "杏仁", "甘草"], "department": "肺系外感", "text_key": "vk1"},
        {"cid": "v2", "desc": "风寒咳嗽气喘发热头痛。", "symptoms": ["咳嗽", "头痛"], "herbs": ["麻黄", "杏仁", "川芎", "白芷", "甘草"], "department": "肺系外感", "text_key": "vk2"},
    ]
    op_nonfire = EditOp("jj0", "add_jiajian", "C01", {"condition": "无关占位症", "add": ["川芎"], "sub": []}, trigger_cids=["tr99"])
    d0 = gate.evaluate(cards, op_nonfire, val, enforce_disjoint=True)
    assert d0.n_val_affected == 0 and d0.accepted is False

    op_fire = EditOp("jj1", "add_jiajian", "C01", {"condition": "头痛", "add": ["川芎", "白芷"], "sub": []}, trigger_cids=["tr99"])
    d1 = gate.evaluate(cards, op_fire, val, enforce_disjoint=True)
    assert d1.n_val_affected == 1  # ONLY v2 (not diluted over v1!)
