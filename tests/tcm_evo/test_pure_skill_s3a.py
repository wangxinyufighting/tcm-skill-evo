from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_evo_engine import BAD, GOOD, cases, setup  # noqa: E402
from tcm_evo.config import load_config  # noqa: E402
from tcm_evo.engine.evaluator import Evaluator  # noqa: E402
from tcm_evo.engine.evolver import Evolver  # noqa: E402
from tcm_evo.engine.runner import StreamRunner  # noqa: E402
from tcm_evo.skill.graph import SkillGraph  # noqa: E402
from tcm_evo.types import Case, Prescription, SkillCard  # noqa: E402


def _make_card(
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
        reasoning="寒邪束肺，宣肺散寒。",
        core_herbs=list(herbs),
        core_roles={h: "核心药" for h in herbs},
        avoid_herbs=[],
        modifications=[],
        pitfalls=["勿误用寒凉"],
        evidence=list(evidence or ["c0"]),
    )


def test_ground_triggers_strips_abstract_syndrome_and_generic_cues():
    cfg, kb, llm = setup()
    graph = SkillGraph()
    # Simulate KECHUAN stream where 咳嗽 appears in 80% of cases (generic) while 恶寒/鼻塞 are discriminating.
    graph.ledger.n_cases = 50
    graph.ledger.sym_cases["咳嗽"] = 40
    graph.ledger.sym_cases["恶寒"] = 6
    graph.ledger.sym_cases["鼻塞"] = 5
    evolver = Evolver(cfg, kb, llm)

    grounded = evolver._ground_triggers(
        ["咳嗽", "风寒袭肺", "肺失宣降"],
        ["外感风寒，咳嗽恶寒，鼻塞流涕"],
        graph,
        max_triggers=5,
    )
    assert "风寒袭肺" not in grounded
    assert "肺失宣降" not in grounded
    assert "恶寒" in grounded
    assert grounded[0] != "咳嗽"


def test_fast_auto_consolidates_near_duplicate_and_respects_polarity():
    cfg, kb, llm = setup()
    graph = SkillGraph()
    c2 = Case("c2", "咳嗽恶寒，鼻塞怕冷", GOOD, split="train")
    c_heat = Case("c3", "咳嗽身热，咽痛口渴", GOOD, split="train")
    old = graph.add(_make_card(GOOD, ["恶寒", "无汗"], evidence=["c1"]))
    evaluator, evolver = Evaluator(cfg, kb), Evolver(cfg, kb, llm)

    # Same polarity + identical core herbs -> create is auto-consolidated into revise on old (ev=1 -> 2).
    preds = [Prescription("S0", BAD), Prescription("D1", GOOD)]
    buckets = evaluator.bucket(preds, c2.text, GOOD)
    llm._h_evolve = lambda data, key: {
        "updates": [{
            "action": "create",
            "source_slots": ["D1"],
            "card": _make_card(GOOD, ["咳嗽", "风寒袭肺"], evidence=["c2"]).body(),
        }]
    }
    res = evolver.fast(c2, GOOD, preds, buckets, graph, {"c1"})
    assert res["updates"][0]["action"] == "revise"
    assert res["updates"][0]["downgrade"] == "auto_consolidate"
    assert res["updates"][0]["sid"] == old.sid
    assert graph.cards[old.sid].evidence == ["c1", "c2"]
    assert "风寒袭肺" not in graph.cards[old.sid].trigger

    # Opposite polarity (heat case vs cold card) -> MUST NOT merge into cold card!
    buckets_h = evaluator.bucket(preds, c_heat.text, GOOD)
    llm._h_evolve = lambda data, key: {
        "updates": [{
            "action": "create",
            "source_slots": ["D1"],
            "card": _make_card(GOOD, ["身热", "咽痛"], syndrome="肺热证", principle="清肺泄热", evidence=["c3"]).body(),
        }]
    }
    res_h = evolver.fast(c_heat, GOOD, preds, buckets_h, graph, {"c1", "c2"})
    assert res_h["updates"][0]["action"] == "create"
    assert res_h["updates"][0]["sid"] != old.sid


def test_slow_cross_window_upgrades_ev1_card_to_ev2():
    cfg, kb, llm = setup()
    graph = SkillGraph()
    # Window 1 left an ev=1 card for c0
    old = graph.add(_make_card(GOOD, ["恶寒", "无汗"], evidence=["c0"]))
    assert len(graph.cards[old.sid].evidence) == 1

    # Window 2 brings a single compatible case c1 that didn't retrieve old during rollout (skill_ids=[])
    rows = [{
        "cid": "c1",
        "text": "咳嗽恶寒，鼻塞无汗",
        "gold": GOOD,
        "good": [Prescription("S_explore", GOOD, principle="温肺散寒").to_dict()],
        "bad": [Prescription("S0", BAD).to_dict()],
        "alternative": [],
        "skill_ids": [],
        "protected": [],
    }]
    llm._h_consolidate = lambda payload, key: {
        "updates": [{
            "action": "revise",
            "target_id": old.sid,
            "evidence_cids": ["c1"],
            "card": _make_card(GOOD, ["恶寒", "无汗", "鼻塞"], evidence=["c1"]).body(),
        }]
    }
    res = Evolver(cfg, kb, llm).slow(graph, rows, {"c0", "c1"}, 50)
    assert res["updates"][0]["action"] == "revise"
    assert res["updates"][0]["sid"] == old.sid
    assert graph.cards[old.sid].evidence == ["c0", "c1"]
    assert graph.cards[old.sid].version == 2


def test_retrieval_precision_guards_generic_and_specialty():
    cfg, kb, _ = setup()
    graph = SkillGraph()
    graph.ledger.n_cases = 50
    graph.ledger.sym_cases["咳嗽"] = 42  # generic block-wide term (df=0.84)
    graph.ledger.sym_cases["恶寒"] = 5
    graph.ledger.sym_cases["无汗"] = 4
    graph.ledger.sym_cases["吐脓"] = 2

    generic_card = graph.add(_make_card(GOOD, ["咳嗽"], syndrome="一般咳嗽证", evidence=["c1", "c2"]))
    cold_card = graph.add(_make_card(GOOD, ["恶寒", "无汗"], syndrome="风寒束肺证", evidence=["c1", "c2"]))
    abscess_card = graph.add(_make_card(BAD, ["吐脓", "脓血"], syndrome="肺痈成脓证", principle="清肺排脓", evidence=["c1", "c2"]))

    # Plain cough case with no cold and no abscess cues:
    # - generic_card gets discounted below 0.20 (no discriminating symptom match)
    # - abscess_card gets penalized by reverse specialty guard
    plain_hits = graph.retrieve_with_scores("咳嗽气促，胸闷", kb, limit=3, min_score=0.20, min_evidence=2)
    hit_sids = {c.sid for _, c in plain_hits}
    assert generic_card.sid not in hit_sids
    assert abscess_card.sid not in hit_sids

    # Matching cold cough case hits cold_card strongly:
    cold_hits = graph.retrieve_with_scores("咳嗽恶寒无汗，鼻塞", kb, limit=3, min_score=0.20, min_evidence=2)
    assert cold_hits and cold_hits[0][1].sid == cold_card.sid

    # Heat cough case rejects cold_card:
    heat_hits = graph.retrieve_with_scores("咳嗽身热口渴，痰黄咽痛", kb, limit=3, min_score=0.20, min_evidence=2)
    assert all(c.sid != cold_card.sid for _, c in heat_hits)


def test_pure_skill_lean_stream_runs_cleanly_without_forbidden_text(tmp_path):
    cfg = load_config("configs/pure_skill.yaml", [
        "llm.provider=mock",
        "evolver.consolidate_every=2",
        "evolver.stream_batch_size=2",
        "evolver.max_fast_per_batch=2",
    ])
    _, kb, llm = setup()
    stream = cases(4)
    runner = StreamRunner(cfg, kb, llm, stream, tmp_path / "run_pure_lean")
    out = runner.run()
    assert out["completed"] == 4
    for ro_path in sorted((tmp_path / "run_pure_lean" / "rollouts").glob("*.json")):
        txt = ro_path.read_text(encoding="utf-8")
        for forbidden in (
            "外部权威古今方库",
            "国标GB/T 16751",
            "traceable_skill_evidence",
            "corpus_skill_hints",
            "kg_supported_herbs",
            "top_monograph_herbs",
        ):
            assert forbidden not in txt


def test_modern_style_guard_blocks_classical_card_on_modern_entry():
    cfg, kb, _ = setup()
    graph = SkillGraph()
    graph.ledger.n_cases = 50
    graph.ledger.sym_cases["咳嗽"] = 40
    graph.ledger.sym_cases["气喘"] = 18
    graph.ledger.sym_cases["恶寒"] = 5

    classical = graph.add(_make_card(GOOD, ["恶寒", "无汗"], syndrome="风寒束肺证", evidence=["c1", "c2"]))
    # Classical case matches:
    hits_classic = graph.retrieve_with_scores("咳嗽恶寒无汗，鼻塞", kb, limit=3, min_score=0.20, min_evidence=2)
    assert hits_classic and hits_classic[0][1].sid == classical.sid
    # Modern pharmacopoeia entry with same cues gets style-mismatch penalty:
    hits_modern = graph.retrieve_with_scores("用于急慢性支气管炎，咳嗽恶寒无汗", kb, limit=3, min_score=0.35, min_evidence=2)
    assert all(c.sid != classical.sid for _, c in hits_modern)
