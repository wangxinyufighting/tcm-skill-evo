from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "tcm_evo"))

from test_evo_engine import BAD, GOOD, setup  # noqa: E402
from verify_skill_contribution import run_verification  # noqa: E402
from tcm_evo.config import load_config  # noqa: E402
from tcm_evo.data.dataset import text_key  # noqa: E402
from tcm_evo.skill.evidence_gate import apply_evidence_gate  # noqa: E402
from tcm_evo.skill.graph import SkillGraph  # noqa: E402
from tcm_evo.types import Case, SkillCard  # noqa: E402


def _make_card(
    kind: str,
    trigger: list[str],
    evidence: list[str],
    avoid_herbs: list[str],
    *,
    pitfalls: list[str] | None = None,
    status: str = "active",
) -> SkillCard:
    return SkillCard(
        sid="",
        kind=kind,
        trigger=list(trigger),
        syndrome="风寒束肺证" if kind == "syndrome" else "总纲" if kind == "doctrine" else "药症",
        principle="温肺散寒",
        formula="麻黄汤",
        reasoning="测试卡片。",
        core_herbs=list(GOOD),
        core_roles={h: "核心" for h in GOOD},
        avoid_herbs=list(avoid_herbs),
        modifications=[],
        pitfalls=list(pitfalls or ["勿用黄连"]),
        evidence=list(evidence),
        status=status,
    )


def _train_cases() -> list[Case]:
    # c1 and c2 share IDENTICAL clinical text (same text_key), c3 and c4 are distinct.
    t_dup = "外感风寒，咳嗽恶寒，无汗喘促"
    t_b = "咳嗽痰白，胸闷气逆，怕冷"
    t_c = "久咳气喘，痰稀白，恶寒"
    return [
        Case("c1", t_dup, list(GOOD), split="train", text_key=text_key(t_dup)),
        Case("c2", t_dup, list(GOOD), split="train", text_key=text_key(t_dup)),
        Case("c3", t_b, list(GOOD), split="train", text_key=text_key(t_b)),
        Case("c4", t_c, list(BAD), split="train", text_key=text_key(t_c)),
    ]


def test_evidence_gate_syndrome_only_support_dedup_and_no_herb_rule_gating():
    _, kb, _ = setup()
    train = _train_cases()
    graph = SkillGraph()

    # herb_rule with only 1 distinct text_key MUST remain active (no herb_rule evidence gating!).
    # Its evidence (c1, c2, c3, c4) MUST NOT contribute to avoid_herbs support!
    hr1 = graph.add(_make_card("herb_rule", ["恶寒"], ["c1", "c2"], ["黄连", "石膏"]))
    hr2 = graph.add(_make_card("herb_rule", ["胸闷"], ["c1", "c3", "c4"], ["黄柏", "栀子"]))

    # doctrine with 3 distinct text_keys: its evidence MUST NOT contribute to avoid_herbs support!
    doc = graph.add(_make_card("doctrine", ["全局古方总纲"], ["c1", "c3", "c4"], ["生地", "麻黄"]))

    # syndrome 1: 2 CIDs sharing 1 text_key (c1, c2) -> distinct text_key support = 1.
    syn1 = graph.add(_make_card("syndrome", ["恶寒", "无汗"], ["c1", "c2"], ["黄连", "石膏", "麻黄", "栀子"]))
    # syndrome 2: distinct text_key c3 -> union with syn1 for 石膏 = {tk(c1), tk(c3)} = 2; for 栀子 = 2 (non-top20).
    syn2 = graph.add(_make_card("syndrome", ["胸闷", "气逆"], ["c3"], ["石膏", "栀子"]))
    # suspended syndrome card with c4 listing 麻黄 -> inactive cards MUST NOT contribute!
    susp = graph.add(_make_card("syndrome", ["久咳"], ["c4"], ["麻黄"]))
    graph.cards[susp.sid].status = "suspended"

    before_snapshot = graph.to_dict()
    gated, stats = apply_evidence_gate(
        graph, train, avoid_min_support=2, clear_syndrome_avoid=False, top_k_herbs=20
    )

    # Pure function: original graph must be completely unmodified.
    assert graph.to_dict() == before_snapshot
    assert stats["enabled"] is True
    assert stats["herb_rule_gated"] is False

    # herb_rule cards are NEVER deactivated regardless of evidence count.
    assert gated.cards[hr1.sid].status == "active"
    assert gated.cards[hr2.sid].status == "active"
    hr_hits = gated.retrieve_herb_rules("外感风寒，咳嗽恶寒，胸闷", kb, limit=5)
    assert {c.sid for c in hr_hits} == {hr1.sid, hr2.sid}

    # avoid_herbs support computed ONLY from active syndrome cards:
    # - 石膏: syn1{tk(c1)} U syn2{tk(c3)} -> 2 >= 2 (kept on all cards incl. hr1)
    # - 栀子: syn1{tk(c1)} U syn2{tk(c3)} -> 2 >= 2 (kept on all cards incl. hr2, non-top20)
    # - 黄连: syn1{tk(c1)} only (c1/c2 dedup to 1; hr1 ignored) -> 1 < 2 (removed everywhere)
    # - 黄柏: hr2 only (herb_rule ignored) -> 0 < 2 (removed everywhere)
    # - 生地: doc only (doctrine ignored) -> 0 < 2 (removed everywhere)
    # - 麻黄: syn1{tk(c1)} only (doc & suspended card ignored!) -> 1 < 2 (removed everywhere)
    assert gated.cards[syn1.sid].avoid_herbs == ["石膏", "栀子"]
    assert gated.cards[syn2.sid].avoid_herbs == ["石膏", "栀子"]
    assert gated.cards[hr1.sid].avoid_herbs == ["石膏"]
    assert gated.cards[hr2.sid].avoid_herbs == ["栀子"]
    assert gated.cards[doc.sid].avoid_herbs == []
    assert gated.cards[susp.sid].avoid_herbs == []

    # Pitfalls free text is intentionally untouched.
    assert gated.cards[syn1.sid].pitfalls == ["勿用黄连"]

    # Check before/after stats.
    assert stats["before"]["herb_rule_active"] == 2
    assert stats["after"]["herb_rule_active"] == 2
    assert stats["before"]["avoid_total"] == 12  # hr1(2)+hr2(2)+doc(2)+syn1(4)+syn2(2)
    assert stats["after"]["avoid_total"] == 6    # hr1(1)+hr2(1)+syn1(2)+syn2(2)
    assert stats["after"]["avoid_top20_total"] == 3  # 石膏 on hr1, syn1, syn2 (栀子 is not in train top20)


def test_clear_syndrome_avoid_clears_only_syndrome_cards():
    train = _train_cases()
    graph = SkillGraph()
    hr = graph.add(_make_card("herb_rule", ["恶寒"], ["c1", "c3"], ["黄连"]))
    doc = graph.add(_make_card("doctrine", ["全局古方总纲"], ["c1", "c3"], ["桂枝"]))
    syn = graph.add(_make_card("syndrome", ["恶寒", "无汗"], ["c1", "c3"], ["石膏", "麻黄"]))

    gated, stats = apply_evidence_gate(
        graph, train, avoid_min_support=0, clear_syndrome_avoid=True
    )
    assert stats["enabled"] is True
    assert stats["clear_syndrome_avoid"] is True
    assert gated.cards[syn.sid].avoid_herbs == []
    assert gated.cards[doc.sid].avoid_herbs == ["桂枝"]
    assert gated.cards[hr.sid].avoid_herbs == ["黄连"]
    assert stats["before"]["avoid_total"] == 4
    assert stats["after"]["avoid_total"] == 2
    assert stats["after"]["by_kind"]["syndrome"]["avoid_total"] == 0


def test_evidence_gate_rejects_non_train_cases_and_evidence():
    train = _train_cases()
    val_case = Case("v1", "咳嗽发热口渴", list(BAD), split="val", text_key=text_key("咳嗽发热口渴"))
    graph = SkillGraph()
    graph.add(_make_card("syndrome", ["恶寒"], ["c1", "c3"], ["黄连"]))

    # 1. Passing non-train case in train_cases must fail loudly.
    with pytest.raises(ValueError, match="train split"):
        apply_evidence_gate(graph, train + [val_case], avoid_min_support=2)

    # 2. Active syndrome card citing a val/unknown cid must fail loudly.
    bad_graph = SkillGraph()
    bad_graph.add(_make_card("syndrome", ["恶寒"], ["c1", "v1"], ["黄连"]))
    with pytest.raises(ValueError, match="non-train or unknown evidence cid"):
        apply_evidence_gate(bad_graph, train, avoid_min_support=2)


def test_default_zero_thresholds_leave_graph_and_prompts_byte_identical(tmp_path):
    cfg = load_config("configs/pure_skill.yaml", ["llm.provider=mock"])
    _, kb, llm = setup()
    train = _train_cases()
    val = [
        Case("v1", "外感风寒，咳嗽恶寒无汗", list(GOOD), split="val", text_key=text_key("外感风寒，咳嗽恶寒无汗")),
        Case("v2", "咳嗽胸闷气逆", list(BAD), split="val", text_key=text_key("咳嗽胸闷气逆")),
    ]
    graph = SkillGraph()
    graph.add(_make_card("doctrine", ["全局古方总纲"], ["c1"], ["黄连"]))
    graph.add(_make_card("herb_rule", ["恶寒"], ["c1"], ["黄柏"]))
    graph.add(_make_card("syndrome", ["恶寒", "无汗"], ["c1", "c2"], ["知母"]))

    # Default thresholds (0, False) return exact deep copy without modifying any card.
    gated, stats = apply_evidence_gate(graph, train, avoid_min_support=0, clear_syndrome_avoid=False)
    assert stats["enabled"] is False
    assert gated.to_dict() == graph.to_dict()

    # End-to-end verification: default args produce byte-for-byte identical prompts & rollouts.
    out_orig = tmp_path / "orig"
    out_def = tmp_path / "default_gate"
    arms = ["M0_S0", "M2_Skill_only", "M5_KG_FullSkill"]
    s_orig = run_verification(
        cfg, kb, llm, graph, val, out_orig, arms=arms, include_links=False, bootstrap_samples=200
    )
    s_def = run_verification(
        cfg, kb, llm, graph, val, out_def, arms=arms, include_links=False, bootstrap_samples=200,
        train_cases=train, avoid_min_support=0, clear_syndrome_avoid=False,
    )
    assert "evidence_gate" not in s_orig
    assert "evidence_gate" not in s_def
    for c in val:
        p_orig = json.loads((out_orig / "rollouts" / f"{c.cid}.json").read_text(encoding="utf-8"))
        p_def = json.loads((out_def / "rollouts" / f"{c.cid}.json").read_text(encoding="utf-8"))
        assert p_orig["prompts"] == p_def["prompts"]
        assert p_orig["arms"] == p_def["arms"]
