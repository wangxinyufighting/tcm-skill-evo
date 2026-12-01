from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers import BAD, GOOD, card, cases, setup  # noqa: E402
from tcm_evo.config import load_config, protocol_signature  # noqa: E402
from tcm_evo.data.dataset import RevealedHistory, assert_isolated, clean_text, load_cases, split_cases, text_key  # noqa: E402
from tcm_evo.data.lexicon import HerbLexicon  # noqa: E402
from tcm_evo.eval.metrics import category_f1, f1, ndcg, paired_bootstrap, soft_f1  # noqa: E402
from tcm_evo.kb.store import KG_FILES, TCMKnowledgeBase, read_kg_file  # noqa: E402
from tcm_evo.kb.verifier import KnowledgeVerifier  # noqa: E402
from tcm_evo.llm.client import LLMClient, LLMTransportError, strict_json  # noqa: E402
from tcm_evo.skill.graph import SkillGraph  # noqa: E402
from tcm_evo.skill.validator import validate_card  # noqa: E402
from tcm_evo.types import Case  # noqa: E402


def test_config_defaults_overrides_and_hash(tmp_path):
    cfg = load_config(overrides=["explorer.n_paths=8", "data.block_terms=[咳嗽, 喘]"])
    assert cfg.explorer.n_paths == 8 and cfg.get_path("data.block_terms") == ["咳嗽", "喘"]
    original = protocol_signature(cfg)
    cfg.explorer.n_paths = 6
    assert protocol_signature(cfg)["signature"] != original["signature"]
    with pytest.raises(ValueError):
        load_config(overrides=["explorer.typo=4"])
    for override in ["evaluator.gold_weights=[1,1,0,0]", "evaluator.kb_tau=0", "llm.workers=0",
                     "data.test_fraction=0.9", "explorer.k_output=99", "explorer.max_drafts=4"]:
        with pytest.raises(ValueError):
            load_config(overrides=[override])


def test_fmm_aliases_no_substring_artifacts():
    lex = HerbLexicon(["白附子", "附子", "甘草", "炙甘草"], {"processed": {"甘草": ["炙甘草"]}})
    assert lex.tokenize("白附子10g 甘草（附子炮制注释）3g") == ["白附子", "甘草"]
    assert lex.normalize("炙甘草3g") == ["甘草"]
    assert lex.normalize("未知甘草伪药") == []
    assert lex.normalize_list(["炙甘草", "甘草", "不明药"] ) == (["甘草"], ["不明药"])
    keep = HerbLexicon(["甘草", "炙甘草"], {"processed": {"甘草": ["炙甘草"]}}, False)
    assert keep.normalize("炙甘草") == ["炙甘草"]


def test_text_group_splits_and_strata():
    cfg, _, _ = setup(["data.n_train=0", "data.n_val=0", "data.n_test=0"])
    rows = cases(60)
    rows += [Case("duplicate", rows[0].text, list(BAD))]
    partitions = split_cases(rows, cfg)
    assert_isolated(partitions)
    assert sum(map(len, partitions.values())) == len(rows)
    locations = {c.cid: split for split, members in partitions.items() for c in members}
    assert locations["duplicate"] == locations["train_0"]
    assert split_cases(rows, cfg) == partitions
    assert all("test_unseen" in case.strata for case in partitions["test"])
    assert text_key("①《医方》：咳嗽，恶寒。") == text_key("咳嗽恶寒")
    assert "医方" not in clean_text("①《医方》：咳嗽。")
    leaked = cases(1, "val")[0]
    with pytest.raises(ValueError, match="leakage"):
        assert_isolated({"train": cases(1), "val": [leaked]})


def test_load_cases_retokenizes_original(tmp_path):
    _, kb, _ = setup()
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"cid": "c0", "desc": "咳嗽", "herbs": ["附子"], "herb_text": "白附子3g"}, ensure_ascii=False))
    assert load_cases(path, kb.lexicon)[0].herbs == ["白附子"]
    path.write_text(json.dumps({"cid": "c1", "desc": "咳嗽", "herbs": ["麻黄"], "herb_text": "未知药（麻黄汁）"}, ensure_ascii=False))
    audit = []
    assert load_cases(path, kb.lexicon, audit=audit) == []
    assert audit[0]["reason"] == "no_canonical_herbs_outside_notes"
    with pytest.raises(ValueError, match="empty"):
        load_cases(path, kb.lexicon)


def test_history_reveal_train_only_excludes_self():
    history = RevealedHistory()
    one, two = cases(2)
    two.text = one.text
    with pytest.raises(ValueError):
        history.add(one, GOOD, revealed=False)
    with pytest.raises(ValueError):
        history.add(cases(1, "val")[0], GOOD, revealed=True)
    history.add(one, GOOD, revealed=True)
    assert history.retrieve(one) == [] and history.references(one) == []
    assert history.references(two) == [GOOD]
    assert history.retrieve(two)[0]["cid"] == one.cid
    with pytest.raises(ValueError):
        RevealedHistory([{**history.to_list()[0], "split": "test"}])


def test_knowledge_missing_channels_negation_and_calibration():
    _, kb, _ = setup()
    verifier = KnowledgeVerifier(kb)
    assert kb.match_symptoms("咳嗽，无口渴，否认恶寒。") == ["咳嗽"]
    assert verifier.score(GOOD, "咳嗽恶寒")["raw"] == 1.0
    assert verifier.score(BAD, "咳嗽恶寒")["raw"] == 0.0
    assert not verifier.score(GOOD, "无相关症状")["available"]
    direct_only = TCMKnowledgeBase(kb.lexicon, herb_symptoms={"麻黄": ["咳嗽"]})
    score = KnowledgeVerifier(direct_only).score(["麻黄"], "咳嗽")
    assert score["raw"] == score["k_sym"] == 1
    with pytest.raises(TypeError):
        kb.categories["麻黄"] = {"伪造"}


def test_kb_whitelist_actual_load_and_forbidden_files(tmp_path):
    _, kb, _ = setup()
    ptm, kg = tmp_path / "ptm", tmp_path / "kg"
    ptm.mkdir()
    kg.mkdir()
    (ptm / "herb_symptom_knowledge.txt").write_text("麻黄\t咳嗽 恶寒\n", encoding="utf-8")
    (ptm / "symptom_herb_tcm_mesh.txt").write_text("咳嗽\t杏仁\n", encoding="utf-8")
    (ptm / "symptom_herb_tcm_mesh_cooccur.txt").write_text("口渴\t甘遂\n", encoding="utf-8")
    (ptm / "symptom_category.txt").write_text("咳嗽\t风寒束肺\n", encoding="utf-8")
    category = ptm / "herb_category" / "解表药"
    category.mkdir(parents=True)
    (category / "麻黄.txt").write_text("主治咳嗽恶寒", encoding="utf-8")
    (kg / KG_FILES[0]).write_text("咳嗽\t0\n风寒束肺\t1\n麻黄\t2\n温肺\t3\n", encoding="utf-8")
    (kg / KG_FILES[1]).write_text("证候\t0\n中药\t1\n治法\t2\n", encoding="utf-8")
    (kg / KG_FILES[2]).write_text("0 0 1\n1 1 2\n1 2 3\n", encoding="utf-8")
    loaded = TCMKnowledgeBase.load(ptm, kb.lexicon, kb.safety, kg)
    assert loaded.evidence("咳嗽")["paths"] == [["咳嗽", "风寒束肺", "麻黄"]]
    assert loaded.categories["麻黄"] == {"解表药"}
    assert "口渴" not in loaded.herb_symptoms.get("甘遂", ())
    assert loaded.candidates("咳嗽")[0]["principles"] == ["温肺"]
    for name in ("train.txt", "symPair-5.txt", "kg_final_one_hop.txt", "unlisted.txt"):
        with pytest.raises(ValueError):
            read_kg_file(kg / name)
    (kg / "train.txt").write_text("forbidden")
    with pytest.raises(ValueError, match="forbidden"):
        TCMKnowledgeBase.load(ptm, kb.lexicon, kb.safety, kg)


def test_metrics_one_to_one_and_reference_order():
    _, kb, _ = setup()
    assert f1(GOOD, GOOD) == ndcg(GOOD, GOOD) == soft_f1(GOOD, GOOD, kb.categories) == 1
    assert ndcg(list(reversed(GOOD)), GOOD) < 1
    assert soft_f1(["干姜", "桂枝"], ["麻黄"], kb.categories) == pytest.approx(1 / 3)
    assert category_f1(GOOD, BAD, kb.categories) == 0
    assert f1([], []) == 0
    report = paired_bootstrap({"a": 1.0, "b": 0.9}, {"b": 0.2, "a": 0.3}, samples=100)
    assert report["mean_difference"] == pytest.approx(0.7) and report["p_value"] < 0.05
    assert paired_bootstrap({"a": 1}, {"a": 1}, samples=100)["p_value"] == 1
    with pytest.raises(ValueError):
        paired_bootstrap({"a": 1}, {"b": 1})


def test_graph_round_trip_links_retrieval_and_stop_loss(tmp_path):
    _, kb, _ = setup()
    graph = SkillGraph()
    old = graph.add(card())
    other = graph.add(card(BAD, ["口渴"]))
    graph.link(old.sid, other.sid, "differential", ["prior"], "恶寒或口渴")
    retrieved = graph.retrieve("咳嗽恶寒", kb)
    assert {c.sid for c in retrieved} == {old.sid, other.sid}
    assert graph.retrieve("咳嗽恶寒", kb, exclude_cid="prior") == []
    upgraded = graph.revise(old.sid, card(["麻黄", "杏仁"]))
    assert upgraded.version == 2
    for _ in range(5):
        graph.record(old.sid, 2, 0.1, 0.4)
    assert graph.stop_loss()[0]["restored_version"] == 1
    assert graph.cards[old.sid].core_herbs == GOOD
    assert graph.cards[old.sid].stats["2"]["uses"] == 5
    assert graph.revise(old.sid, card()).version == 3
    path = tmp_path / "library.json"
    graph.save(path)
    assert SkillGraph.load(path).to_dict() == graph.to_dict()
    with pytest.raises(ValueError):
        graph.add(card(), split="val")


def test_validator_rejects_copy_unknown_and_unrevealed_evidence():
    _, kb, _ = setup()
    valid = card()
    validate_card(valid, kb.lexicon, allowed_evidence={"prior"})
    valid.reasoning = "检索相似医案后照抄原方"
    with pytest.raises(ValueError, match="forbidden"):
        validate_card(valid, kb.lexicon)
    invalid = card(["麻黄", "未知药"])
    with pytest.raises(ValueError):
        validate_card(invalid, kb.lexicon)
    with pytest.raises(ValueError):
        validate_card(card(), kb.lexicon, allowed_evidence={"other"})


def test_merge_rollback_restores_source_cards_and_edges():
    graph = SkillGraph()
    target, source = graph.add(card()), graph.add(card())
    branch = graph.add(card(BAD))
    graph.link(source.sid, branch.sid, "parallel", ["prior"])
    graph.link(target.sid, branch.sid, "parallel", ["earlier"])
    bodies = {sid: c.body() for sid, c in graph.cards.items()}
    links = {sid: [e.to_dict() for e in c.links] for sid, c in graph.cards.items()}
    merged = graph.merge(target.sid, card(), [source.sid], ["prior"])
    assert graph.cards[source.sid].status == "merged"
    for _ in range(5):
        graph.record(target.sid, merged.version, 0.1, 0.5)
    graph.stop_loss()
    assert graph.cards[source.sid].status == "active"
    assert {sid: c.body() for sid, c in graph.cards.items()} == bodies
    assert {sid: [e.to_dict() for e in c.links] for sid, c in graph.cards.items()} == links


def test_usage_survives_cache_reopen(tmp_path):
    cfg, _, _ = setup()
    response = {"choices": [{"message": {"content": '{}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 13, "completion_tokens": 7}}
    path = tmp_path / "cache.sqlite"
    client = LLMClient(cfg.llm, path, lambda payload: response)
    client.chat_json([], sample_key="first")
    client.close()
    client = LLMClient(cfg.llm, path, lambda payload: response)
    try:
        client.chat_json([], sample_key="first")
        assert client.usage_snapshot()["prompt_tokens"] == 13
        assert client.usage_snapshot()["cache_hits"] == 1
    finally:
        client.close()


def test_stop_loss_suspension_and_protected_statistics():
    graph = SkillGraph()
    one = graph.add(card())
    for _ in range(10):
        graph.record(one.sid, 1, 0.0, 1.0, protected=True)
    assert graph.stop_loss() == []
    for _ in range(5):
        graph.record(one.sid, 1, 0.0, 1.0)
    assert graph.stop_loss()[0]["status"] == "suspended"


@pytest.mark.parametrize("raw", ['[]', '```json\n{}\n```', '{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'])
def test_strict_json_rejects_repair_and_nonfinite(raw):
    with pytest.raises(ValueError):
        strict_json(raw)


def test_llm_cache_separates_samples_and_counts_usage(tmp_path):
    cfg, _, _ = setup(["llm.retries=0"])
    calls = []

    def transport(payload):
        calls.append(payload)
        return {"choices": [{"message": {"content": '{"herbs":["麻黄"]}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    client = LLMClient(cfg.llm, tmp_path / "cache.sqlite", transport)
    messages = [{"role": "user", "content": "same prompt"}]
    try:
        results = client.map(lambda key: client.chat_json(messages, sample_key=key, temperature=0.7), ["r1", "r2", "r3"])
        assert all(result.ok for result in results) and len(calls) == 3
        client.chat_json(messages, sample_key="r1", temperature=0.7)
        assert len(calls) == 3 and client.usage_snapshot()["cache_hits"] == 1
        assert client.usage_snapshot()["prompt_tokens"] == 30
    finally:
        client.close()


def test_llm_transport_failures_raise_parse_failures_scoreable(tmp_path):
    cfg, _, _ = setup(["llm.retries=0"])

    def fail(payload):
        raise OSError("network failed")

    client = LLMClient(cfg.llm, tmp_path / "cache.sqlite", fail)
    try:
        with pytest.raises(LLMTransportError):
            client.chat_json([], sample_key="failure")
        client.transport = lambda p: {"choices": [{"message": {"content": "invalid"}, "finish_reason": "stop"}]}
        result = client.chat_json([], sample_key="invalid")
        assert not result.ok
    finally:
        client.close()


def test_llm_retries_truncated_json_without_repair(tmp_path):
    cfg, _, _ = setup(["llm.retries=1"])
    payloads = []

    def transport(payload):
        payloads.append(payload)
        return {"choices": [{"message": {"content": '{}'}, "finish_reason": "length" if len(payloads) == 1 else "stop"}]}

    client = LLMClient(cfg.llm, tmp_path / "cache.sqlite", transport)
    try:
        assert client.chat_json([], sample_key="retry").ok
        assert len(payloads) == 2 and payloads[1]["messages"]
    finally:
        client.close()
