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


def test_fast_skips_zero_f1_good_and_allows_gold_core_herbs():
    cfg, kb, llm = setup()
    graph, one = SkillGraph(), cases(1)[0]
    zero_buckets = Evaluator(cfg, kb).bucket([Prescription("S0", BAD), Prescription("D1", ["干姜"])], one.text, GOOD)
    zero_buckets.good = ["D1"]
    zero_buckets.bad = ["S0"]
    res0 = Evolver(cfg, kb, llm).fast(one, GOOD, [Prescription("S0", BAD), Prescription("D1", ["干姜"])], zero_buckets, graph, set())
    assert res0["status"] == "low_gold_alignment" and not graph.cards
    preds = [Prescription("S0", BAD), Prescription("D1", ["麻黄", "半夏"])]
    buckets = Evaluator(cfg, kb).bucket(preds, one.text, GOOD)
    llm._h_evolve = lambda data, key: {"updates": [{"action": "create", "source_slots": ["D1"], "card": card(GOOD).body()}]}
    res1 = Evolver(cfg, kb, llm).fast(one, GOOD, preds, buckets, graph, set())
    assert res1["updates"][0]["action"] == "create" and graph.cards["K00001"].core_herbs == GOOD


def test_select_demotes_proven_negative_skill_behind_s0():
    cfg, kb, llm = setup()
    graph, one = SkillGraph(), cases(1)[0]
    bad_skill = graph.add(card())
    graph.record(bad_skill.sid, 1, 0.1, 0.3)
    llm._h_select = lambda data, key: {"slot_ids": [bad_skill.sid, "S0"]}
    rollout = Explorer(cfg, kb, llm).explore(one, graph, RevealedHistory())
    assert rollout["selected"][0] == "S0" and bad_skill.sid in rollout["selected"]


def test_top5_metrics_consensus_synthesis_and_3tier_distillation():
    from tcm_evo.eval.metrics import f1_at_k, precision_at_k, recall_at_k

    assert precision_at_k(GOOD + ["人参", "白术"], GOOD, 5) == pytest.approx(0.6)
    assert recall_at_k(GOOD + ["人参", "白术"], GOOD, 5) == pytest.approx(1.0)
    assert f1_at_k(GOOD + ["人参", "白术"], GOOD, 5) == pytest.approx(0.75)

    cfg, kb, llm = setup([
        "evaluator.top5_weight=0.55",
        "explorer.consensus_synthesis=true",
        "evolver.distill_doctrine=true",
        "evolver.distill_herb_rules=true",
    ])
    graph = SkillGraph()
    for i in range(6):
        graph.ledger.update("咳嗽恶寒", GOOD, [GOOD], [BAD], kb, split="train")
    for i in range(6):
        graph.ledger.update("口渴烦热", BAD, [BAD], [["石膏", "人参"]], kb, split="train")
    assert graph.ledger.n_cases == 12
    summary = graph.ledger.global_contrast_summary(kb)
    assert summary["top_gold_herbs"] and summary["top_bad_top5_false_positives"]
    cands = graph.ledger.symptom_contrast_candidates(kb, min_cases=3, min_support=2)
    assert any("咳嗽" in c["triggers"] for c in cands)
    ev = Evolver(cfg, kb, llm)
    slow = ev.slow(graph, [], {f"c{i}" for i in range(10)}, 20)
    assert any(u["action"] == "create_doctrine" for u in slow["updates"])
    assert any(u["action"] == "create_herb_rule" for u in slow["updates"])
    assert graph.retrieve_doctrine() and graph.retrieve_herb_rules("咳嗽恶寒", kb)

    # Consensus synthesis should be label-blind, safety-filtered, and produce SYN first.
    one = cases(1)[0]
    changed = copy.deepcopy(one)
    changed.herbs = BAD
    r1 = Explorer(cfg, kb, llm).explore(one, graph, RevealedHistory(), eval_mode=True)
    r2 = Explorer(cfg, kb, llm).explore(changed, graph, RevealedHistory(), eval_mode=True)
    assert canonical_json(r1) == canonical_json(r2)
    assert r1["selected"][0] == "SYN"
    syn = next(p for p in r1["candidates"] if p["slot_id"] == "SYN")
    assert syn["ok"] and not kb.safety.violations(syn["herbs"])


def test_corpus_skill_prior_isolation_and_inference(tmp_path):
    import json
    from tcm_evo.data.dataset import text_key
    from tcm_evo.skill.prior import CorpusSkillPrior
    from tcm_evo.types import Case

    cfg, kb, llm = setup(["explorer.consensus_synthesis=true", "explorer.use_corpus_prior=true"])
    train_data = [
        Case(f"t{i}", f"咳嗽恶寒喘促第{i}例", GOOD, "train", text_key(f"咳嗽恶寒喘促第{i}例"))
        if i % 2 == 0 else
        Case(f"t{i}", f"痰湿胸闷呕恶第{i}例", BAD, "train", text_key(f"痰湿胸闷呕恶第{i}例"))
        for i in range(24)
    ]
    bad_split = list(train_data) + [Case("v0", "咳嗽恶寒测试", GOOD, "val", text_key("咳嗽恶寒测试"))]
    with pytest.raises(ValueError, match="only train cases"):
        CorpusSkillPrior().fit(bad_split, kb)

    prior = CorpusSkillPrior().fit(train_data, kb)
    assert prior.fitted
    val_case = Case("v1", "咳嗽恶寒喘促新病案", GOOD, "val", text_key("咳嗽恶寒喘促新病案"))
    prior.assert_disjoint([val_case])
    leak_case = Case("v2", train_data[0].text, GOOD, "val", text_key(train_data[0].text))
    with pytest.raises(ValueError, match="leaks evaluation case"):
        prior.assert_disjoint([leak_case])

    scores = prior.predict_herbs(val_case.text, kb, exclude_cid=val_case.cid, exclude_key=val_case.text_key)
    assert scores and set(list(scores)[:3]) & set(GOOD)

    save_path = tmp_path / "prior.pkl"
    prior.save(save_path)
    loaded = CorpusSkillPrior.load(save_path)
    assert loaded.signature == prior.signature
    assert loaded.predict_herbs(val_case.text, kb) == scores

    # Verify S0 and orthogonal S_classic never receive corpus_skill_hints while S_master does.
    graph = SkillGraph()
    rollout = Explorer(cfg, kb, llm, prior=loaded).explore(val_case, graph, RevealedHistory(), eval_mode=True)
    s0_user = json.loads(rollout["prompts"]["S0"][1]["content"])
    assert "corpus_skill_hints" not in s0_user
    classic_user = json.loads(rollout["prompts"]["S_classic"][1]["content"])
    assert "corpus_skill_hints" not in classic_user
    master_user = json.loads(rollout["prompts"]["S_master"][1]["content"])
    assert "corpus_skill_hints" in master_user
    assert all("r5_spec" in h and "p5_prob" in h for h in master_user["corpus_skill_hints"])
    detail = loaded.predict_detail(val_case.text, kb)
    assert detail["scores"] and detail["r5_specs"] and loaded.herb_inv is not None


def test_semantic_skill_retrieval_and_bayesian_gated_fusion():
    import numpy as np
    from tcm_evo.data.dataset import text_key
    from tcm_evo.types import Case, SkillCard

    cfg, kb, llm = setup([
        "explorer.consensus_synthesis=true",
        "explorer.w_prior=2.5",
        "explorer.prior_gamma=0.75",
        "explorer.prior_gate_c0=0.20",
    ])
    graph = SkillGraph()
    c1 = graph.add(SkillCard(
        sid="K00001", trigger=["骨蒸潮热"], reasoning="虚火上炎", syndrome="阴虚火旺",
        principle="滋阴降火", core_herbs=["知母", "黄柏"], evidence=["t1"], formula="知柏地黄",
    ))
    c2 = graph.add(SkillCard(
        sid="K00002", trigger=["风寒束表"], reasoning="寒邪束表", syndrome="风寒表实",
        principle="发汗解表", core_herbs=["麻黄", "桂枝"], evidence=["t2"], formula="麻黄汤",
    ))
    # Semantic encoder maps classical paraphrase "皮寒骨热" close to c1 even with low lexical overlap.
    calls = {"n": 0}

    def fake_encoder(texts):
        calls["n"] += 1
        vecs = []
        for t in texts:
            if "骨蒸" in t or "皮寒骨热" in t:
                vecs.append(np.array([1.0, 0.0], dtype=np.float32))
            else:
                vecs.append(np.array([0.0, 1.0], dtype=np.float32))
        return np.vstack(vecs)

    ranked = graph.retrieve_with_scores("皮寒骨热", kb, limit=2, min_score=0.20, encoder=fake_encoder)
    assert ranked and ranked[0][1].sid == c1.sid and c2.sid != ranked[0][1].sid
    calls_before = calls["n"]
    # Second query should reuse cached card embeddings (only encoding query text).
    ranked2 = graph.retrieve_with_scores("皮寒骨热", kb, limit=2, min_score=0.20, encoder=fake_encoder)
    assert ranked2 and ranked2[0][1].sid == c1.sid and calls["n"] == calls_before + 1

    # Bayesian power+gated fusion should suppress zero-prior hallucinations while promoting supported skill herbs.
    ex = Explorer(cfg, kb, llm)
    one = Case("v_syn", "咳嗽恶寒", GOOD, "val", text_key("咳嗽恶寒"))
    cands = [
        Prescription("S0", ["白芍", "麻黄", "苦杏仁", "甘草", "半夏"]),
        Prescription("S_classic", ["白芍", "麻黄", "苦杏仁", "干姜", "甘草"]),
        Prescription("S_master", ["麻黄", "苦杏仁", "干姜", "甘草", "茯苓"]),
    ]
    prior_scores = {"麻黄": 1.0, "苦杏仁": 0.72, "甘草": 0.55, "干姜": 0.45, "茯苓": 0.36}  # 白芍 has 0.0 prior!
    syn = ex._synthesize_consensus(one, cands, "S_master", graph, [], [], [], eval_mode=True, prior_scores=prior_scores)
    assert syn is not None and "白芍" not in syn.herbs[:5]
    assert set(["麻黄", "苦杏仁", "干姜", "甘草", "茯苓"]) == set(syn.herbs[:5])


def test_multi_syndrome_branching_on_ambiguous_case():
    import json
    from tcm_evo.data.dataset import text_key
    from tcm_evo.types import Case

    cfg, kb, llm = setup(["explorer.consensus_synthesis=true", "explorer.eval_n_paths=4"])
    graph = SkillGraph()
    ambig = Case("v_short", "咳嗽痰多。", GOOD, "val", text_key("咳嗽痰多。"))
    clear = Case("v_long", "产后一二日，血块痛虽未止，气血虚脱，汗多厥逆，烦渴气喘急，恶露不尽。", GOOD, "val",
                 text_key("产后一二日，血块痛虽未止，气血虚脱，汗多厥逆，烦渴气喘急，恶露不尽。"))

    def custom_prescribe(data, key):
        res = {"syndrome": "痰湿壅肺", "principle": "燥湿化痰", "formula": "二陈汤",
               "herbs": list(GOOD), "reasoning": "症理法方药。"}
        if data.get("multi_syndrome"):
            res["alt_syndromes"] = [
                {"syndrome": "风寒犯肺", "principle": "宣肺散寒", "formula": "三拗汤", "herbs": list(BAD)},
            ]
        return res

    llm._h_prescribe = custom_prescribe
    r_ambig = Explorer(cfg, kb, llm).explore(ambig, graph, RevealedHistory(), eval_mode=True)
    r_clear = Explorer(cfg, kb, llm).explore(clear, graph, RevealedHistory(), eval_mode=True)
    assert any("_alt" in c["slot_id"] for c in r_ambig["candidates"])
    assert not any("_alt" in c["slot_id"] for c in r_clear["candidates"])
    # S0 never enables multi_syndrome branching.
    assert "multi_syndrome" not in json.loads(r_ambig["prompts"]["S0"][1]["content"])


def test_csls_prior_disjoint_background_transfer_and_alt_zero_weight():
    from tcm_evo.data.dataset import text_key
    from tcm_evo.skill.prior import CorpusSkillPrior
    from tcm_evo.types import Case

    cfg, kb, llm = setup(["explorer.consensus_synthesis=true", "explorer.w_prior=0.0"])
    tr = []
    for i in range(24):
        txt = f"咳嗽恶寒气喘痰白第{i}例" if i % 2 == 0 else f"咳嗽痰黄口渴咽痛第{i}例"
        herbs = ["麻黄", "苦杏仁", "甘草", "干姜", "半夏"] if i % 2 == 0 else ["石膏", "知母", "黄芩", "甘草", "苦杏仁"]
        tr.append(Case(f"tr_{i}", txt, herbs, "train", text_key(txt)))
    bg = []
    for i in range(12):
        txt = f"发热恶风胸闷烦躁第{i}例" if i % 2 == 0 else f"头痛身热口干舌燥第{i}例"
        herbs = ["麻黄", "甘草", "石膏", "知母", "黄芩"] if i % 2 == 0 else ["知母", "黄芩", "甘草", "苦杏仁", "半夏"]
        bg.append(Case(f"bg_{i}", txt, herbs, "train", text_key(txt)))

    prior = CorpusSkillPrior().fit(tr, kb, use_neural=False, background_cases=bg)
    assert prior.fitted and prior.has_bg_transfer and prior.hub_x is not None
    assert len(prior.hub_x) == len(tr)
    det = prior.predict_detail("咳嗽恶寒气喘", kb, limit=10)
    assert det["scores"] and "麻黄" in det["scores"]
    # Strictly disjoint check rejects BOTH train and background cid/text_key leakage!
    val_clean = Case("val_ok", "咳嗽新症无重复", GOOD, "val", text_key("咳嗽新症无重复"))
    prior.assert_disjoint([val_clean])
    with pytest.raises(ValueError, match="leaks"):
        prior.assert_disjoint([Case("bg_0", "不同文本", GOOD, "val", text_key("不同文本"))])
    with pytest.raises(ValueError, match="leaks"):
        prior.assert_disjoint([Case("val_dup_bg", bg[0].text, GOOD, "val", text_key(bg[0].text))])

    # _alt branches stay in candidates for Set-F1@3 but do not dilute primary SYN Top-5 consensus.
    ex = Explorer(cfg, kb, llm)
    ambig = Case("v_amb", "咳嗽痰多", GOOD, "val", text_key("咳嗽痰多"))
    cands = [
        Prescription("S0", ["麻黄", "苦杏仁", "甘草", "干姜", "半夏"]),
        Prescription("S_master", ["麻黄", "苦杏仁", "甘草", "干姜", "半夏"]),
        Prescription("S_master_alt1", ["人参", "熟地黄", "当归", "白芍", "川芎"]),
        Prescription("S_master_alt2", ["人参", "熟地黄", "当归", "白芍", "川芎"]),
    ]
    syn = ex._synthesize_consensus(ambig, cands, "S_master", SkillGraph(), [], [], [], eval_mode=True)
    assert syn is not None and set(syn.herbs[:5]) == {"麻黄", "苦杏仁", "甘草", "干姜", "半夏"}


def test_route_a_pure_rulebook_disjoint_doctor_editable_and_slots(tmp_path):
    import json
    from tcm_evo.data.dataset import text_key
    from tcm_evo.skill.rulebook import TCMRuleBook
    from tcm_evo.types import Case

    cfg, kb, llm = setup([
        "explorer.consensus_synthesis=true",
        "explorer.eval_n_paths=4",
        "explorer.use_rulebook=true",
        "explorer.w_rulebook=0.35",
        "explorer.use_panel=true",
        "explorer.w_panel=2.8",
        "explorer.use_corpus_prior=false",
        "explorer.w_prior=0.0",
    ])
    tr = []
    for i in range(24):
        txt = f"产后咳嗽恶寒气喘第{i}例" if i % 2 == 0 else f"咳嗽痰黄口渴咽痛第{i}例"
        herbs = ["麻黄", "苦杏仁", "甘草", "干姜", "半夏"] if i % 2 == 0 else ["石膏", "知母", "黄芩", "甘草", "苦杏仁"]
        tr.append(Case(f"tr_{i}", txt, herbs, "train", text_key(txt)))

    rb = TCMRuleBook().fit(tr, kb)
    assert rb.fitted and rb.rules and rb.pair_rules and rb.archetypes
    rb_path = tmp_path / "rulebook.json"
    rb.save(rb_path)
    # Human-readable UTF-8 JSON round-trip & doctor editability
    raw = json.loads(rb_path.read_text(encoding="utf-8"))
    assert "rules" in raw and "pair_rules" in raw and "archetypes" in raw
    rb2 = TCMRuleBook.load(rb_path)
    assert rb2._bm25_arch is not None
    val_case = Case("v_new", "产后咳嗽恶寒气喘新病案", GOOD, "val", text_key("产后咳嗽恶寒气喘新病案"))
    rb2.assert_disjoint([val_case])
    with pytest.raises(ValueError, match="leaks"):
        rb2.assert_disjoint([Case("tr_0", "不同文", GOOD, "val", text_key("不同文"))])
    with pytest.raises(ValueError, match="leaks"):
        rb2.assert_disjoint([Case("v_dup", tr[0].text, GOOD, "val", text_key(tr[0].text))])

    ex = Explorer(cfg, kb, llm, rulebook=rb2)
    rollout = ex.explore(val_case, SkillGraph(), RevealedHistory(), eval_mode=True)
    # Verify Stage-2 S_panel is strictly label-blind via counterfactual gold mutation!
    val_mut = copy.deepcopy(val_case)
    val_mut.herbs = BAD
    rollout_mut = ex.explore(val_mut, SkillGraph(), RevealedHistory(), eval_mode=True)
    assert canonical_json(rollout) == canonical_json(rollout_mut)
    slot_ids = {c["slot_id"] for c in rollout["candidates"]}
    assert {"S0", "S_rule", "S_archetype", "S_classic", "S_panel", "SYN"} <= slot_ids
    assert "S_panel" in rollout["prompts"]
    p_s0 = json.loads(rollout["prompts"]["S0"][1]["content"])
    p_rule = json.loads(rollout["prompts"]["S_rule"][1]["content"])
    p_arch = json.loads(rollout["prompts"]["S_archetype"][1]["content"])
    p_classic = json.loads(rollout["prompts"]["S_classic"][1]["content"])
    assert "symptom_herb_skills" not in p_s0 and "corpus_skill_hints" not in p_s0 and "formula_archetypes" not in p_s0
    assert "symptom_herb_skills" in p_rule and "corpus_skill_hints" not in p_rule
    assert "formula_archetypes" in p_arch and "corpus_skill_hints" not in p_arch
    assert "symptom_herb_skills" not in p_classic and "formula_archetypes" not in p_classic and "corpus_skill_hints" not in p_classic

    # Verify external KG context & pregnancy contraindication guard
    from tcm_evo.kb.store import TCMKnowledgeBase
    kb_preg = TCMKnowledgeBase(kb.lexicon, kb.safety, herb_caution={"麻黄": {"孕妇慎用"}})
    ctx = kb_preg.kg_context("妊娠咳嗽气喘")
    assert ctx["cautions"] and "麻黄" in ctx["cautions"][0]
