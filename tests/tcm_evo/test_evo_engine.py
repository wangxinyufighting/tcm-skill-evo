from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers import BAD, GOOD, card, cases, setup  # noqa: E402
from tcm_evo.data.dataset import RevealedHistory  # noqa: E402
from tcm_evo.engine.evaluator import Evaluator  # noqa: E402
from tcm_evo.engine.evolver import Evolver  # noqa: E402
from tcm_evo.engine.explorer import Explorer  # noqa: E402
from tcm_evo.eval.baselines import BaselineMemory, METHODS  # noqa: E402
from tcm_evo.io import canonical_json  # noqa: E402
from tcm_evo.skill.graph import SkillGraph  # noqa: E402
from tcm_evo.types import BucketResult, EvalResult, Prescription  # noqa: E402


def test_utility_exact_formula_missing_kb_and_new_safety():
    cfg, kb, _ = setup()
    evaluator = Evaluator(cfg, kb)
    good = evaluator.score(Prescription("A", GOOD), "咳嗽恶寒", GOOD)
    assert good.utility == pytest.approx(1) and good.kb_norm == 1
    no_kb = evaluator.score(Prescription("A", GOOD), "未知症状", GOOD)
    assert no_kb.kb_weight == 0 and no_kb.utility == 1
    bad = evaluator.score(Prescription("B", BAD), "咳嗽恶寒", GOOD)
    assert bad.utility == 0
    safety = evaluator.score(Prescription("C", ["甘草", "甘遂"]), "未知", GOOD)
    assert safety.new_risk == 1 and safety.penalty == pytest.approx(0.15)
    normalized = evaluator.score(Prescription("D", ["麻黄"]), "咳嗽恶寒", BAD)
    assert normalized.kb_norm == 1
    invalid = evaluator.score(Prescription("I", GOOD, ok=False), "咳嗽", GOOD)
    assert not invalid.ok and invalid.utility == invalid.f1 == 0


def test_three_buckets_shield_noise_and_safety_precedence():
    cfg, kb, _ = setup(["evaluator.kb_weight=0", "evaluator.gold_weights=[1,0,0,0]"])
    evaluator = Evaluator(cfg, kb)
    prescriptions = [Prescription("G", GOOD), Prescription("N", GOOD + ["人参"]),
                     Prescription("B", BAD), Prescription("S", ["甘草", "甘遂"]),
                     Prescription("I", GOOD, ok=False)]
    buckets = evaluator.bucket(prescriptions, "咳嗽恶寒", GOOD, [BAD, ["甘草", "甘遂"]])
    assert buckets.good == ["G"] and buckets.noise == ["N"]
    assert buckets.alternative == ["B"] and buckets.bad == ["S", "I"]
    assert buckets.scores["S"].failure_type == buckets.scores["I"].failure_type == "Type-S"
    assert buckets.contrastive
    assert BucketResult.from_dict(buckets.to_dict()).to_dict() == buckets.to_dict()
    cfg.evaluator.multiref_shield = False
    assert "B" in evaluator.bucket(prescriptions, "咳嗽", GOOD, [BAD]).bad
    cfg.evaluator.noise_max_diff = 0
    assert "N" in evaluator.bucket(prescriptions, "咳嗽", GOOD, []).bad


def test_bucket_margin_and_gap_boundaries():
    cfg, kb, _ = setup()
    evaluator = Evaluator(cfg, kb)
    values = {"G": 1.0, "E": 0.96, "N": 0.941, "B": 0.94}
    evaluator.score = lambda p, text, gold, evidence: EvalResult(p.slot_id, f1=0.5, cat_f1=0.8,
                                                                ndcg5=0.5, utility=values[p.slot_id])
    prescriptions = [Prescription(key, [herb]) for key, herb in zip(values, ["麻黄", "杏仁", "石膏", "知母"])]
    buckets = evaluator.bucket(prescriptions, "咳嗽", GOOD)
    assert buckets.good == ["G", "E"] and buckets.noise == ["N"] and buckets.bad == ["B"]


def test_explorer_counterfactual_pure_skill_and_slots():
    cfg, kb, llm = setup()
    first = cases(1)[0]
    history = RevealedHistory()
    history.add(cases(2)[1], BAD, revealed=True)
    graph = SkillGraph()
    a = graph.add(card())
    b = graph.add(card(BAD))
    graph.link(a.sid, b.sid, "parallel", ["prior"])
    original = Explorer(cfg, kb, llm).explore(first, graph, history)
    changed = copy.deepcopy(first)
    changed.herbs = ["甘草", "甘遂"]
    counterfactual = Explorer(cfg, kb, llm).explore(changed, graph, history)
    assert canonical_json(original) == canonical_json(counterfactual)
    assert len(original["candidates"]) == cfg.explorer.n_paths
    assert {a.sid, b.sid} <= {p["slot_id"] for p in original["candidates"]}
    assert original["plan"]["neighbor_ids"] == []
    for call in llm.calls:
        if call["task"] in {"plan", "prescribe", "select"}:
            assert '"cases":' not in canonical_json(call["messages"])
    s0 = original["prompts"]["S0"][-1]["content"]
    assert '"knowledge"' not in s0 and '"skills"' not in s0 and '"cases"' not in s0
    cfg.explorer.use_case_rag = True
    hybrid = Explorer(cfg, kb, llm).explore(first, graph, history)
    assert hybrid["plan"]["neighbor_ids"] == ["train_1"]
    assert hybrid["prompts"]["S0"] == original["prompts"]["S0"]


def test_invalid_drafts_replaced_by_separate_high_temperature_slots():
    cfg, kb, llm = setup(["explorer.n_paths=8"])
    llm._h_plan = lambda p, key: {"drafts": [
        {"axis": "寒热", "syndrome": "证", "principle": "法", "reasoning": "照抄相似医案"},
        {"axis": "寒热", "syndrome": "证", "principle": "法", "reasoning": "辨证"},
        {"axis": "寒热", "syndrome": "证2", "principle": "法2", "reasoning": "辨证"}]}
    rollout = Explorer(cfg, kb, llm).explore(cases(1)[0], SkillGraph(), RevealedHistory())
    slots = rollout["plan"]["slots"]
    assert sum(s["kind"] == "draft" for s in slots) == 1
    assert sum(s["kind"] == "resample" for s in slots) == 6
    calls = [c for c in llm.calls if c["task"] == "prescribe"]
    assert len({c["sample_key"] for c in calls}) == 8
    assert sum(c["temperature"] == 0.7 for c in calls) == 6


def test_invalid_prescription_schema_is_not_silently_cleaned():
    cfg, kb, llm = setup()
    llm._h_prescribe = lambda payload, key: {"herbs": ["麻黄", "未知药"], "principle": "", "reasoning": ""}
    rollout = Explorer(cfg, kb, llm).explore(cases(1)[0], SkillGraph(), RevealedHistory())
    assert all(not p["ok"] and p["error"] == "unknown_herbs" for p in rollout["candidates"])
    assert rollout["selected"] == ["S0"]


def test_unstructured_ablation_keeps_skill_competition():
    cfg, kb, llm = setup(["explorer.structured=false"])
    graph = SkillGraph()
    old = graph.add(card())
    rollout = Explorer(cfg, kb, llm).explore(cases(1)[0], graph, RevealedHistory())
    assert old.sid in {p["slot_id"] for p in rollout["candidates"]}
    assert not any(s["kind"] == "draft" for s in rollout["plan"]["slots"])
    assert not any(call["task"] == "plan" for call in llm.calls)


def test_fast_skip_and_identity_guard_downgrades_revision():
    cfg, kb, llm = setup()
    graph, one = SkillGraph(), cases(1)[0]
    old = graph.add(card(BAD, ["口渴"]))
    predictions = [Prescription("S0", BAD), Prescription(old.sid, BAD, skill_id=old.sid, skill_version=1),
                   Prescription("D1", GOOD)]
    evaluator, evolver = Evaluator(cfg, kb), Evolver(cfg, kb, llm)
    llm._h_evolve = lambda data, key: {"updates": [{"action": "revise", "target_id": old.sid,
        "source_slots": ["D1"], "card": card().body()}]}
    no_contrast = evaluator.bucket([Prescription("S0", GOOD)], one.text, GOOD)
    assert evolver.fast(one, GOOD, [Prescription("S0", GOOD)], no_contrast, graph, set())["status"] == "not_contrastive"
    assert not any(c["task"] == "evolve" for c in llm.calls)
    buckets = evaluator.bucket(predictions, one.text, GOOD)
    result = evolver.fast(one, GOOD, predictions, buckets, graph, {"prior"})
    assert result["updates"][0]["downgrade"] == "identity_protection"
    assert graph.cards[old.sid].version == 1 and graph.cards[old.sid].core_herbs == BAD
    assert graph.cards[old.sid].links[0].kind == "differential"


def test_alternative_shield_protects_body_and_stop_loss_stats():
    cfg, kb, llm = setup(["evaluator.kb_weight=0", "evaluator.gold_weights=[1,0,0,0]"])
    graph, one = SkillGraph(), cases(1)[0]
    old = graph.add(card(BAD))
    original_body = old.body()
    predictions = [Prescription("S0", ["人参"]),
                   Prescription(old.sid, BAD, skill_id=old.sid, skill_version=1), Prescription("D1", GOOD)]
    buckets = Evaluator(cfg, kb).bucket(predictions, one.text, GOOD, [BAD])
    llm._h_evolve = lambda data, key: {"updates": [{"action": "revise", "target_id": old.sid,
                                                  "source_slots": ["D1"], "card": card().body()}]}
    result = Evolver(cfg, kb, llm).fast(one, GOOD, predictions, buckets, graph, {"prior"})
    assert result["updates"][0]["downgrade"] == "parallel_protection"
    assert graph.cards[old.sid].body() == original_body
    assert graph.cards[old.sid].stats["1"]["uses"] == 0
    assert graph.cards[old.sid].stats["1"]["protected"] == 1
    assert all(edge.kind == "parallel" for edge in graph.cards[old.sid].links)


def test_slow_consolidation_requires_replicated_evidence():
    cfg, kb, llm = setup()
    graph = SkillGraph()
    old = graph.add(card())
    rows = [{"cid": f"c{i}", "text": "咳嗽恶寒", "gold": GOOD,
             "good": [Prescription("D1", GOOD, principle="温肺散寒").to_dict()],
             "bad": [Prescription("S0", BAD).to_dict()], "alternative": [],
             "skill_ids": [old.sid], "protected": []} for i in range(2)]
    llm._h_consolidate = lambda payload, key: {"updates": [{"action": "revise", "target_id": old.sid,
                                                          "evidence_cids": ["c0", "c1"], "card": card().body()}]}
    result = Evolver(cfg, kb, llm).slow(graph, rows, {"c0", "c1"}, 40)
    assert result["updates"][0]["action"] == "revise" and graph.cards[old.sid].version == 2
    rows[1]["good"][0]["herbs"] = BAD
    result = Evolver(cfg, kb, llm).slow(graph, rows, {"c0", "c1"}, 80)
    assert result["updates"][0]["action"] == "rejected"
    assert graph.cards[old.sid].version == 2


@pytest.mark.parametrize("method", sorted(METHODS))
def test_baseline_prediction_interface_and_no_gold(method):
    cfg, kb, llm = setup([f"method={method}"])
    history, one = RevealedHistory(), cases(1)[0]
    history.add(cases(2)[1], GOOD, revealed=True)
    baseline = BaselineMemory([{"cid": "prior", "text": "咳嗽恶寒", "rule": "辨别寒热"}])
    rollout = Explorer(cfg, kb, llm).explore(one, SkillGraph(), history, baseline)
    assert rollout["candidates"] and rollout["selected"]
    changed = copy.deepcopy(one)
    changed.herbs = BAD
    assert Explorer(cfg, kb, llm).explore(changed, SkillGraph(), history, baseline) == rollout
    if method != "kd_cse":
        assert not any(call["task"] == "plan" for call in llm.calls)


def test_eval_mode_one_pass_compute_matched_and_graceful_oov():
    cfg, kb, llm = setup(["explorer.eval_n_paths=1"])
    graph = SkillGraph()
    skill = graph.add(card())
    rollout = Explorer(cfg, kb, llm).explore(cases(1)[0], graph, RevealedHistory(), eval_mode=True)
    assert len(rollout["candidates"]) == 1
    assert rollout["candidates"][0]["slot_id"] == skill.sid
    assert not any(c["task"] in {"plan", "select"} for c in llm.calls)
    # 1 OOV herb out of 4 herbs (3 valid + 1 unknown) stays valid and records oov.
    llm._h_prescribe = lambda payload, key: {"herbs": ["麻黄", "杏仁", "甘草", "罕见别名"], "principle": "温肺", "reasoning": "ok"}
    r2 = Explorer(cfg, kb, llm).explore(cases(1)[0], graph, RevealedHistory(), eval_mode=True)
    assert r2["candidates"][0]["ok"] and r2["candidates"][0]["oov"] == ["罕见别名"]


def test_fast_revise_allows_retained_old_core_herbs():
    cfg, kb, llm = setup()
    graph, one = SkillGraph(), cases(1)[0]
    old = graph.add(card(["麻黄", "杏仁", "甘草", "桂枝"]))
    # Current good prescription has 3 of 4 old core herbs (omits 桂枝)
    predictions = [Prescription("S0", BAD), Prescription(old.sid, GOOD, skill_id=old.sid, skill_version=1)]
    buckets = Evaluator(cfg, kb).bucket(predictions, one.text, GOOD)
    revised = card(["麻黄", "杏仁", "甘草", "桂枝"]).body()
    llm._h_evolve = lambda data, key: {"updates": [{"action": "revise", "target_id": old.sid,
                                                    "source_slots": [old.sid], "card": revised}]}
    res = Evolver(cfg, kb, llm).fast(one, GOOD, predictions, buckets, graph, {"prior"})
    assert res["updates"][0]["action"] == "revise" and graph.cards[old.sid].version == 2
