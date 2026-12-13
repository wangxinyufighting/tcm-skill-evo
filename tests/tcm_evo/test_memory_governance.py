from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_evo_engine import BAD, GOOD, setup  # noqa: E402
from tcm_evo.config import component_manifest, load_config  # noqa: E402
from tcm_evo.engine.evaluator import Evaluator  # noqa: E402
from tcm_evo.engine.evolver import Evolver  # noqa: E402
from tcm_evo.engine.explorer import Explorer  # noqa: E402
from tcm_evo.kb.store import TCMKnowledgeBase  # noqa: E402
from tcm_evo.skill.graph import SkillGraph  # noqa: E402
from tcm_evo.types import Case, Prescription, SkillCard  # noqa: E402


def _card(
    herbs: list[str],
    trigger: list[str],
    *,
    syndrome: str = "风寒束肺证",
    principle: str = "温肺散寒",
    evidence: list[str] | None = None,
) -> SkillCard:
    return SkillCard(
        sid="",
        kind="syndrome",
        trigger=list(trigger),
        syndrome=syndrome,
        principle=principle,
        formula="麻黄汤",
        reasoning="辨证施治核心卡。",
        core_herbs=list(herbs),
        core_roles={h: "核心药" for h in herbs},
        avoid_herbs=[],
        modifications=[],
        pitfalls=["勿误用寒凉"],
        evidence=list(evidence or ["c0", "c1"]),
    )


def test_link_threshold_integrity_blocks_zero_score_linked_cards():
    _, kb, _ = setup()
    graph = SkillGraph()
    c_cold = graph.add(_card(GOOD, ["恶寒", "无汗"], syndrome="风寒束肺证"))
    c_heat = graph.add(_card(BAD, ["口渴", "壮热"], syndrome="痰热壅肺证", principle="清肺化痰"))
    graph.link(c_cold.sid, c_heat.sid, "differential", ["c1"], "恶寒或口渴")

    # With min_score > 0, zero-score linked differential card MUST NOT bypass retrieval threshold.
    hits = graph.retrieve_with_scores("咳嗽恶寒无汗", kb, limit=3, include_links=True, min_score=0.20, min_evidence=2)
    sids = [c.sid for _, c in hits]
    assert c_cold.sid in sids
    assert c_heat.sid not in sids

    # When case genuinely touches both branches above threshold, linked card may enter.
    both = graph.retrieve_with_scores("咳嗽恶寒无汗兼口渴壮热", kb, limit=3, include_links=True, min_score=0.20, min_evidence=2)
    assert {c.sid for _, c in both} == {c_cold.sid, c_heat.sid}


def test_trigger_anchoring_prevents_revision_amnesia():
    cfg, kb, llm = setup()
    graph = SkillGraph()
    graph.ledger.n_cases = 50
    graph.ledger.sym_cases["咳嗽"] = 40
    graph.ledger.sym_cases["恶寒"] = 5
    graph.ledger.sym_cases["无汗"] = 4
    graph.ledger.sym_cases["鼻塞"] = 5
    graph.ledger.sym_cases["头痛"] = 6
    evolver = Evolver(cfg, kb, llm)

    # Prior triggers ["恶寒", "无汗"] must stay anchored even if new case only mentions ["鼻塞", "头痛", "身痛", "清涕", "气急"].
    revised = evolver._ground_triggers(
        ["鼻塞", "头痛", "身痛", "清涕", "气急"],
        ["咳嗽鼻塞头痛身痛流清涕气急"],
        graph,
        prior_triggers=["恶寒", "无汗"],
        max_triggers=5,
    )
    assert "恶寒" in revised
    assert "无汗" in revised
    assert revised[:2] == ["恶寒", "无汗"]
    assert "鼻塞" in revised or "头痛" in revised


def test_matching_existing_cards_requires_observable_cue_alignment():
    cfg, kb, llm = setup()
    graph = SkillGraph()
    graph.ledger.n_cases = 60
    graph.ledger.sym_cases["咳嗽"] = 48  # generic (>28%)
    graph.ledger.sym_cases["浮肿"] = 4
    graph.ledger.sym_cases["经水不利"] = 3
    graph.ledger.sym_cases["骨蒸"] = 4
    graph.ledger.sym_cases["盗汗"] = 4

    # Existing card for edema; new case shares identical herbs GOOD ONLY with generic "咳嗽" and disjoint cues ("骨蒸", "盗汗").
    old = graph.add(_card(GOOD, ["浮肿", "经水不利"], syndrome="水湿泛溢证", principle="利水消肿", evidence=["c0", "c1"]))
    evolver = Evolver(cfg, kb, llm)
    matched = evolver._matching_existing_cards(graph, "咳嗽骨蒸盗汗", GOOD, protected=set())
    assert matched == []

    # Fast evolution MUST NOT fuse unrelated case into old card via auto_consolidate.
    evaluator = Evaluator(cfg, kb)
    c_new = Case("c2", "咳嗽骨蒸盗汗", GOOD, split="train")
    preds = [Prescription("S0", BAD), Prescription("D1", GOOD)]
    buckets = evaluator.bucket(preds, c_new.text, GOOD)
    llm._h_evolve = lambda data, key: {
        "updates": [{
            "action": "create",
            "source_slots": ["D1"],
            "card": _card(GOOD, ["骨蒸", "盗汗"], syndrome="阴虚骨蒸证", principle="滋阴降火", evidence=["c2"]).body(),
        }]
    }
    res = evolver.fast(c_new, GOOD, preds, buckets, graph, {"c0", "c1"})
    assert res["updates"][0]["action"] == "create"
    assert res["updates"][0]["sid"] != old.sid
    assert graph.cards[old.sid].trigger == ["浮肿", "经水不利"]

    # Case that DOES share non-generic observable cue "浮肿" still matches cleanly.
    matched_ok = evolver._matching_existing_cards(graph, "咳嗽浮肿喘促", GOOD, protected=set())
    assert [c.sid for c in matched_ok] == [old.sid]


def test_cumulative_stop_loss_catches_version_reset_immunity_and_top5_drift():
    graph = SkillGraph()
    c1 = graph.add(_card(GOOD, ["恶寒", "无汗"], evidence=["c0", "c1"]))
    # v1 was healthy (+0.10 over 5 uses)
    for _ in range(5):
        graph.record(c1.sid, 1, 0.50, 0.40, p5=0.40, r5=0.40, base_p5=0.30, base_r5=0.30)

    # Card mutates repeatedly (v2 -> v3 -> v4) with <5 uses on each single version, so naive stop_loss missed it!
    graph.revise(c1.sid, _card(GOOD, ["恶寒", "痰多"], evidence=["c0", "c1", "c2"]))  # v2
    for _ in range(2):
        graph.record(c1.sid, 2, 0.25, 0.40, p5=0.20, r5=0.20, base_p5=0.40, base_r5=0.40)
    graph.revise(c1.sid, _card(GOOD, ["痰多", "胸闷"], evidence=["c0", "c1", "c2", "c3"]))  # v3
    for _ in range(2):
        graph.record(c1.sid, 3, 0.25, 0.40, p5=0.20, r5=0.20, base_p5=0.40, base_r5=0.40)
    graph.revise(c1.sid, _card(GOOD, ["胸闷", "腹胀"], evidence=["c0", "c1", "c2", "c3", "c4"]))  # v4
    graph.record(c1.sid, 4, 0.20, 0.40, p5=0.20, r5=0.20, base_p5=0.40, base_r5=0.40)

    events = graph.stop_loss(min_uses=5, delta=-0.02)
    assert len(events) == 1
    assert events[0]["sid"] == c1.sid
    assert events[0]["failed_version"] == 4
    # Must roll past failing v3 & v2 directly back to healthy v1!
    assert events[0]["restored_version"] == 1
    assert graph.cards[c1.sid].version == 1
    assert graph.cards[c1.sid].status == "active"
    assert graph.cards[c1.sid].trigger == ["恶寒", "无汗"]

    # Case B: Chronically bad Top-5 across versions (even when full-set F1 delta == 0) must suspend!
    c2 = graph.add(_card(BAD, ["口渴", "咽痛"], syndrome="肺热证", principle="清肺", evidence=["c0", "c1"]))
    for _ in range(2):
        graph.record(c2.sid, 1, 0.40, 0.40, p5=0.20, r5=0.20, base_p5=0.40, base_r5=0.40)
    graph.revise(c2.sid, _card(BAD, ["口渴", "心烦"], syndrome="肺热证", principle="清肺", evidence=["c0", "c1", "c2"]))
    for _ in range(3):
        graph.record(c2.sid, 2, 0.40, 0.40, p5=0.20, r5=0.20, base_p5=0.40, base_r5=0.40)
    events2 = graph.stop_loss(min_uses=5, delta=-0.02)
    assert any(e["sid"] == c2.sid and e["status"] == "suspended" for e in events2)


def test_strict_lift_herb_rules_and_stale_rule_pruning():
    cfg = load_config(ROOT / "configs/pure_skill.yaml", ["llm.provider=mock"])
    _, kb, llm = setup()
    graph = SkillGraph()
    # 50 cases: "咳嗽" is generic (40/50 = 80%), "恶寒" is specific (10/50 = 20%).
    # "甘草" appears in 45/50 (90% base rate -> lift <= 1.11); "麻黄" & "杏仁" appear ONLY in the 10 "恶寒" cases (lift = 5.0!).
    for _ in range(10):
        graph.ledger.update("咳嗽恶寒", ["麻黄", "杏仁", "甘草"], [["麻黄", "杏仁", "甘草"]], [BAD], kb, split="train")
    for _ in range(30):
        graph.ledger.update("咳嗽", ["甘草", "石膏", "知母"], [["甘草", "石膏"]], [BAD], kb, split="train")
    for _ in range(10):
        graph.ledger.update("口渴", ["石膏", "知母"], [["石膏", "知母"]], [GOOD], kb, split="train")

    cands = graph.ledger.symptom_contrast_candidates(
        kb, min_cases=5, min_support=3, max_cue_rate=0.25, min_prec=0.45, min_lift=1.70, strict_lift=True
    )
    keys = {"+".join(c["triggers"]) for c in cands}
    assert "恶寒" in keys
    # Generic cue "咳嗽" must NOT form a 2-cue pair "咳嗽+恶寒"!
    assert "咳嗽+恶寒" not in keys
    # Ubiquitous "甘草" (lift ~ 1.11) must NOT sneak into "恶寒" recommendations under strict_lift!
    cold_cand = next(c for c in cands if c["triggers"] == ["恶寒"])
    assert "甘草" not in {r["herb"] for r in cold_cand["recommended"]}
    assert {"麻黄", "杏仁"} <= {r["herb"] for r in cold_cand["recommended"]}

    # Stale early herb_rule (for "口渴", whose herbs no longer meet strict_lift) must be suspended!
    stale = graph.add(SkillCard(
        sid="", kind="herb_rule", trigger=["口渴"], syndrome="旧规则", principle="清热",
        reasoning="旧", core_herbs=["甘草", "麻黄"], core_roles={"甘草": "佐", "麻黄": "君"},
        modifications=[], pitfalls=["慎"], evidence=["c0"],
    ))
    evolver = Evolver(cfg, kb, llm)
    evolver._distill_herb_rules(graph, {f"c{i}" for i in range(50)}, 50)
    assert graph.cards[stale.sid].status == "suspended"


def test_pure_skill_inject_kg_context_false_strips_regex_metadata_keeps_cautions():
    cfg = load_config(ROOT / "configs/pure_skill.yaml", ["llm.provider=mock"])
    assert cfg.explorer.inject_kg_context is False
    assert component_manifest(cfg)["inject_kg_context"] is False

    _, kb, llm = setup()
    kb_preg = TCMKnowledgeBase(kb.lexicon, kb.safety, herb_caution={"麻黄": {"孕妇慎用"}})
    exp = Explorer(cfg, kb_preg, llm)
    # Normal case -> empty knowledge dict (true M2_Skill_only: zero regex matched_cues/style!)
    assert exp._knowledge("咳嗽恶寒喘促") == {}
    # Pregnancy case -> retains ONLY safety cautions!
    preg_k = exp._knowledge("妊娠咳嗽恶寒")
    assert set(preg_k.keys()) == {"cautions"}
    assert any("麻黄" in c for c in preg_k["cautions"])
