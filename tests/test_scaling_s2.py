"""Offline deterministic unit & leakage-guard tests for S2 ArchSkill v2 and baselines."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.error

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rskill.llm import CostLedger, MockRSkillLLM
from rskill.s2.archskill_v2 import ArchSkillV2Runner, TIER1_POLICY
from rskill.s2.combined_judge import CombinedRationaleJudge, calibration_stats
from rskill.s2.engine import AdaptiveTrafficController, to_case_input
from rskill.s2.faithful_ace import FaithfulBoundedACEAgent
from rskill.schema import CaseGold, MemoryState


def _synth_rows(n: int = 80, split: str = "train"):
    topics = [
        ("咳嗽 气喘 痰黄 咽痛 发热", ["麻黄", "杏仁", "石膏", "甘草", "黄芩", "桑白皮", "桔梗", "前胡"]),
        ("胃痛 痞满 纳差 便溏 乏力", ["党参", "白术", "茯苓", "甘草", "陈皮", "半夏", "木香", "砂仁"]),
        ("眩晕 头痛 耳鸣 烦躁 脉弦", ["天麻", "钩藤", "石决明", "栀子", "黄芩", "牛膝", "杜仲", "茯神"]),
        ("失眠 多梦 心悸 健忘 盗汗", ["酸枣仁", "柏子仁", "茯神", "远志", "当归", "生地黄", "麦冬", "五味子"]),
    ]
    out = []
    for i in range(n):
        sym, herbs = topics[i % len(topics)]
        out.append({
            "case_id": f"{split}_{i:04d}",
            "text_key": f"tk_{split}_{i:04d}",
            "doctor_id": "doc_test",
            "split": split,
            "text": f"患者主诉 {sym} 病程{i%5+1}天",
            "herbs": tuple(herbs),
        })
    return out


def _make_mock():
    def h(messages, task, sid):
        if "induce" in task:
            return {
                "card_id": "U0000",
                "title": "模拟技能卡测试一",
                "routing_summary": "患者咳嗽气喘痰黄，舌红苔黄，脉滑数。",
                "indications": ["咳嗽气喘", "痰黄粘稠", "咽痛发热"],
                "differential_boundaries": ["与胃脘痞满相鉴别", "与失眠心悸相鉴别"],
                "abduced_syndrome": ["痰热壅肺证"],
                "abduced_treatment": ["清肺化痰", "止咳平喘"],
                "formula_rationale": "清肺化痰止咳平喘。",
                "core_herbs_with_roles": [],
                "conditional_modifications": [],
                "textbook_traps": [],
            }
        if "combined_judge" in task:
            return {
                "syndrome": {"equivalent": True, "score": 0.9, "matched_gold_count": 1, "reason": "一致"},
                "treatment": {"equivalent": False, "score": 0.4, "matched_gold_count": 0, "reason": "部分偏差"},
            }
        return {
            "syndrome": ["痰热壅肺证"],
            "treatment": ["清肺化痰"],
            "formula": ["麻杏石甘汤"],
            "herbs": ["麻黄", "杏仁", "石膏", "甘草", "黄芩", "桑白皮", "桔梗", "前胡", "陈皮", "半夏", "茯苓", "白术", "党参", "当归", "川芎"],
            "reasoning": "模拟处方",
        }
    return MockRSkillLLM(h, ledger=CostLedger(), max_live_calls=100000, endpoint_id="mock")


def test_archskill_v2_incremental_cache_and_gold_blindness(tmp_path):
    llm = _make_mock()
    tr = _synth_rows(70, "train")
    va = _synth_rows(8, "val")
    pol = TIER1_POLICY
    runner = ArchSkillV2Runner("unit", llm, n0=40, policy=pol, cache_dir=tmp_path, workers=1)

    # First checkpoint N=40: induces 4 initial cards (k=4 overridden for tiny test)
    runner.state.k = 4
    runner.advance_to(tr, 40)
    cards1, _, meta1 = runner.ensure_cards_induced()
    assert len(cards1) == 4
    assert meta1["newly_induced"] == 4
    calls_after_1 = len(llm.calls)

    # Calling ensure_cards_induced again at same state MUST incur 0 new inductions!
    cards1b, _, meta1b = runner.ensure_cards_induced()
    assert meta1b["newly_induced"] == 0
    assert meta1b["cards_ok"] == 4 and meta1b["cards_failed"] == 0
    assert len(llm.calls) == calls_after_1

    # Marking a cached card ok=False MUST trigger re-induction on next ensure_cards_induced()
    first_key = next(iter(runner.induced_cards))
    runner.induced_cards[first_key]["ok"] = False
    _, _, meta1c = runner.ensure_cards_induced()
    assert meta1c["newly_induced"] == 1
    assert meta1c["cards_ok"] == 4 and meta1c["cards_failed"] == 0

    # Gold-label blindness counterfactual on val predictions
    preds_a = runner.predict_val(va, cards1, router="eb_damr_4", step_tag=40)
    va_mut = [dict(r, herbs=("附子", "干姜", "肉桂")) for r in va]
    preds_b = runner.predict_val(va_mut, cards1, router="eb_damr_4", step_tag=40)
    assert [p["herbs"] for p in preds_a] == [p["herbs"] for p in preds_b]
    assert [p["route_card_ids"] for p in preds_a] == [p["route_card_ids"] for p in preds_b]

    # Centroid routing ablation works on identical cards without extra induction
    preds_c = runner.predict_val(va, cards1, router="centroid", step_tag=40)
    assert len(preds_c) == len(va)

    # Reject non-train rows in advance_to
    with pytest.raises(ValueError):
        runner.advance_to(va, 1)


def test_faithful_bounded_ace_semantic_dedup_and_pruning():
    llm = _make_mock()
    ace = FaithfulBoundedACEAgent(llm, max_bullets=5, semantic_dedup_cosine=0.55)
    # Feed near-duplicate Chinese clinical rules -> must trigger semantic DEDUP_SKIP!
    ace._apply_delta_ops([{"op": "ADD", "section": "核心用药与高频配伍", "content": "脾胃虚弱患者优先选用党参白术茯苓健脾益气"}], [])
    ace._apply_delta_ops([{"op": "ADD", "section": "核心用药与高频配伍", "content": "脾胃虚弱患者应优先选用党参白术茯苓以健脾益气"}], [])
    assert len(ace.bullets) == 1
    assert ace._op_counts["DEDUP_SKIP"] == 1
    assert ace.bullets[0]["helpful_count"] == 1

    # Exceed max_bullets=5 with genuinely distinct clinical rules -> must prune to 5
    distinct_rules = [
        "风寒束肺咳嗽无汗恶寒宜麻黄桂枝杏仁发汗解表",
        "肝阳上亢头晕耳鸣目赤急躁用天麻钩藤石决明平肝潜阳",
        "心肾不交夜寐难安五心烦热选黄连阿胶鸡子黄交通心肾",
        "湿热下注小便短赤灼痛尿频配车前子滑石木通清热利湿",
        "寒凝血瘀经行腹痛得温痛减投当归吴茱萸艾叶温经散寒",
        "肺阴亏虚干咳少痰咽干潮热予沙参麦冬玉竹养阴润肺",
        "食积停滞脘腹胀满嗳腐吞酸加山楂神曲莱菔子消食导滞",
        "痰浊阻窍胸闷如窒苔腻脉滑用瓜蒌薤白半夏宽胸豁痰",
    ]
    for idx, rule in enumerate(distinct_rules):
        ace.steps_seen = idx + 1
        ace._apply_delta_ops([{"op": "ADD", "section": "辨证与病机线索", "content": rule}], [])
    assert len(ace.bullets) == 5
    assert ace._op_counts["PRUNE"] > 0


def test_combined_judge_shortcuts_and_calibration_stats():
    llm = _make_mock()
    judge = CombinedRationaleJudge(llm)
    # Exact match triggers 0 LLM calls
    r_exact = judge.judge_pair("c1", ["肺脾气虚证"], ["肺脾气虚"], ["益气健脾"], ["益气健脾"])
    assert r_exact["syndrome"]["shortcut"] is True
    assert r_exact["treatment"]["shortcut"] is True
    assert len(llm.calls) == 0

    # Non-exact triggers exactly 1 combined call (not 2!)
    r_llm = judge.judge_pair("c2", ["痰热证"], ["风热证"], ["清热"], ["疏风"])
    assert len(llm.calls) == 1
    assert r_llm["syndrome"]["score"] == 0.9
    assert r_llm["treatment"]["score"] == 0.4

    # Calibration stats
    a = {
        f"c{i}": {
            "syndrome": {"equivalent": i % 2 == 0, "score": 0.9 if i % 2 == 0 else 0.2, "ok": True},
            "treatment": {"equivalent": i % 3 == 0, "score": 0.8 if i % 3 == 0 else 0.3, "ok": True},
        }
        for i in range(20)
    }
    st = calibration_stats(a, a)
    assert st["overall_pass"] is True
    assert st["syndrome"]["kappa"] == 1.0
    assert st["treatment"]["pearson_r"] == 1.0


def test_adaptive_traffic_controller_step_down():
    ctrl = AdaptiveTrafficController(
        endpoint_id="magpie_workbuddy",
        initial_limit=24,
        min_limit=8,
        step_ladder=(8, 12, 16, 24),
        cooldown_429=0.01,
    )
    assert ctrl.limit == 24
    # Simulate 2 consecutive 429s via internal state transition
    with ctrl._cond:
        ctrl._streak_429 = 2
        ctrl._step_down_locked("429", 0.01)
    assert ctrl.limit == 16
    assert ctrl.snapshot()["step_downs"] == 1
