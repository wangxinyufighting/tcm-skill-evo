from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rskill.baselines import _extract_list
from rskill.methods.archskill_llm import (
    ARM_NAMES,
    build_card_evidence,
    build_stage_b_prompt,
    build_stage_c_prompt,
    build_router_prompt,
    build_router_retry_prompt,
    build_stage_c_retry_prompt,
    deidentify_text,
    extract_strings,
    extract_prose,
    filter_card_response,
    llm_json_with_retry,
    normalize_prediction,
    parse_router_selection,
    project_training_cases,
    render_skillbook_markdown,
    run_mock_pipeline,
    stage_c_material,
    verify_prediction_barrier,
    write_prediction_barrier,
)


def _train_data():
    raw = []
    d0 = []
    for i in range(18):
        group = i % 2
        raw.append(
            {
                "case_id": f"tr{i:03d}",
                "text_key": f"tk{i:03d}",
                "text": f"病案症状组{group}，记录编号{i:03d}",
                "gold_herbs": ["甲药", "乙药"] if group == 0 else ["丙药", "丁药"],
                "disease": ["疾病标签"],
                "syndrome": ["证候标签"],
                "treatment": ["治法标签"],
                "formula": ["方剂标签"],
                "think": "隐藏推理标签",
            }
        )
        d0.append(
            {
                "case_id": f"tr{i:03d}",
                "herbs": ["甲药", "错药"] if group == 0 else ["丙药", "错药"],
                "reasoning": "不应读取的 d0 推理",
            }
        )
    return raw, d0


def _scripted(*items):
    class Client:
        endpoint_id = "mock"

        def __init__(self):
            self.calls = []

        def chat_json(self, messages, *, task, sample_id, temperature=0.0, max_tokens=None):
            self.calls.append((messages, task, sample_id, max_tokens))
            return items[len(self.calls) - 1]

    return Client()


def _response(data=None, *, ok=True, finish_reason="stop", error="", raw=""):
    return SimpleNamespace(
        ok=ok,
        data=data,
        finish_reason=finish_reason,
        error=error,
        raw=raw,
        cached=False,
        usage={"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        endpoint_id="mock",
    )


def test_extract_lists_unwrap_named_objects_and_reject_unrecognized_objects():
    class Opaque:
        def __str__(self):
            return "SHOULD_NOT_APPEAR"

    mixed = ["甲药", {"name": "乙药"}, {"name": "  ", "herb": "丙药"}, {"x": "坏值"}, Opaque(), 3]
    assert _extract_list(mixed) == ["甲药", "乙药", "丙药"]
    assert extract_strings(mixed) == ["甲药", "乙药", "丙药"]
    assert extract_strings(["{'name': '伪药'}", {"title": "丁药"}]) == ["丁药"]
    assert _extract_list(["{'name': '伪药'}", {"item": "庚药"}]) == ["庚药"]
    assert extract_strings({"name": "戊药", "herb": "己药"}) == ["戊药"]
    assert _extract_list("甲药、乙药") == ["甲药", "乙药"]
    scrubbed = deidentify_text("姓名：张三，电话：13800138000，2024-11-02 咳嗽胸闷")
    assert "张三" not in scrubbed and "13800138000" not in scrubbed and "2024-11-02" not in scrubbed


def test_prose_extraction_preserves_sentences_and_named_nested_scalars():
    prose = "咳嗽明显伴胸闷，夜间更重；舌尖偏红。"
    assert extract_prose(prose) == prose
    assert extract_prose({"text": prose, "ignored": {"x": 1}}) == prose
    assert extract_prose([{"content": prose}, {"reason": "因夜间症状加重"}, 3]) == [
        prose, "因夜间症状加重"
    ]
    assert extract_prose({"title": "不能当作自然语言"}) == ""
    assert extract_prose(prose, max_chars=8) == prose[:8]
    assert extract_strings("咳嗽胸闷、夜间不安") == ["咳嗽胸闷", "夜间不安"]


def test_card_filter_keeps_complete_prose_and_checks_grounded_conditionals():
    card = {
        "card_id": "C01", "cluster": 0,
        "core_backbone": [{"herb": "党参", "p": 0.94}],
        "frequent_adjuncts": [
            {"herb": "白术", "p": 0.55}, {"herb": "陈皮", "p": 0.22},
            {"herb": "砂仁", "p": 0.87},
        ],
        "_full_formula_scores": {"党参": 0.94, "白术": 0.55, "陈皮": 0.22, "砂仁": 0.87},
        "_cue_refs": ["舌尖发红", "睡眠欠安", "胸闷气短"],
        "textbook_traps": [{"herb": "黄连", "posterior_fp": 0.88, "d0_n": 5}],
    }
    long_reason = "结合夜间表现与舌象变化，先调整和中理气之品，再观察胸闷及睡眠的整体转归。"
    response = {
        "title": "舌红胸闷夜寐不安", "routing_summary": "舌尖偏红，夜间睡眠欠安，兼有胸闷气短，咳嗽遇冷加剧，痰量不多，脉象偏弱，需结合四诊区分虚实与兼夹。",
        "indications": ["咳嗽遇冷加重", "胸闷气短", "夜间睡眠欠安"],
        "differential_boundaries": ["舌尖偏红且夜间不安时优先考虑本卡", "痰热明显而舌苔黄腻时转向他卡"],
        "abduced_syndrome": ["肺脾气虚，兼气机不畅"], "abduced_treatment": ["益气健脾", "理气宽胸"],
        "formula_rationale": "以益气健脾为基础，兼顾理气化痰；根据胸闷、睡眠和舌象变化调整配伍，避免偏寒伤中。",
        "core_herbs_with_roles": [{"name": "白术", "role": "健脾益气", "function": long_reason}],
        "conditional_modifications": [
            {"trigger": "舌尖发红并且睡眠欠安", "action": "ADD", "herbs": ["白术"], "reason": long_reason},
            {"trigger": "胸闷气短", "action": "ADD", "herbs": ["党参"], "reason": "高频主干药不可作为加味"},
            {"trigger": "胸闷气短", "action": "ADD", "herbs": ["陈皮"], "reason": "簇内出现率处于可加减区间"},
            {"trigger": "胸闷气短", "action": "ADD", "herbs": ["砂仁"], "reason": "灰区药物不得作为新增"},
            {"trigger": "胸闷气短", "action": "REPLACE", "herbs": ["陈皮"], "reason": "替换目标在本簇出现率达到下限"},
            {"trigger": "夜间睡眠欠安", "action": "SUPPRESS", "herbs": ["黄连"], "reason": "训练中存在可重复的误用证据"},
            {"trigger": "舌尖发红", "action": "SUPPRESS", "herbs": ["党参"], "reason": "没有误用统计支持"},
            {"trigger": "喘", "action": "ADD", "herbs": ["白术"], "reason": "短词不得触发"},
        ],
        "textbook_traps": [{"herb": "黄连", "reason": "该药在训练 d0 中存在误用统计支持。"}],
    }
    filtered, audit = filter_card_response(card, response)
    assert filtered["title"] == response["title"]
    assert filtered["routing_summary"] == response["routing_summary"]
    assert filtered["formula_rationale"] == response["formula_rationale"]
    assert filtered["core_herbs_with_roles"][0]["function"] == long_reason
    assert filtered["conditional_modifications"] == [
        {"trigger": "舌尖发红并且睡眠欠安", "action": "ADD", "herbs": ["白术"], "reason": long_reason},
        {"trigger": "胸闷气短", "action": "ADD", "herbs": ["陈皮"], "reason": "簇内出现率处于可加减区间"},
        {"trigger": "胸闷气短", "action": "REPLACE", "herbs": ["陈皮"], "reason": "替换目标在本簇出现率达到下限"},
        {"trigger": "夜间睡眠欠安", "action": "SUPPRESS", "herbs": ["黄连"], "reason": "训练中存在可重复的误用证据"},
    ]
    assert filtered["textbook_traps"][0]["reason"] == "该药在训练 d0 中存在误用统计支持。"
    assert audit["conditional_reason_nonempty"] == audit["conditional_kept"]
    assert audit["reason_nonempty_rate"] == 1.0
    assert audit["filtered_items"] == 4
    assert any(item["reason"] == "required_herb" for item in audit["rejections"])
    assert any(item["reason"] == "frequency_gray_zone" for item in audit["rejections"])
    assert any(item["reason"] == "trigger_not_grounded" for item in audit["rejections"])


def test_skillbook_markdown_is_compact_readable_and_excludes_training_case_text():
    raw, d0 = _train_data()
    _, evidence = build_card_evidence(project_training_cases(raw, d0), requested_c=2, seed=42)
    cards = []
    for card in evidence:
        cards.append({
            **card,
            "title": "咳嗽胸闷舌红证候", "routing_summary": "咳嗽胸闷，舌尖偏红，夜间睡眠不安，遇冷加重。",
            "indications": ["咳嗽遇冷加重", "胸闷气短", "夜间睡眠欠安"],
            "differential_boundaries": ["舌尖偏红并夜间不安时优先", "痰热明显时转向竞争卡"],
            "abduced_syndrome": ["肺脾气虚"], "abduced_treatment": ["益气健脾", "理气宽胸"],
            "formula_rationale": "益气健脾为基础，兼顾理气化痰，根据胸闷与舌象变化随症加减。",
            "core_herbs_with_roles": [{"name": "甲药", "role": "君药", "function": "益气健脾", "observed_p": 0.82}],
            "conditional_modifications": [{"trigger": "胸闷气短", "action": "ADD", "herbs": ["乙药"], "reason": "增强理气宽胸作用"}],
            "textbook_traps": [{"herb": "丙药", "posterior_fp": 0.83, "d0_n": 4, "reason": "训练中误用证据较稳定"}],
        })
    markdown = render_skillbook_markdown(cards)
    assert "## 卡片目录" in markdown and "### [C01]" in markdown
    assert "主症：" in markdown and "鉴别：" in markdown
    assert "君药甲药" in markdown and "增强理气宽胸作用" in markdown
    assert "不得复述" not in markdown
    assert all(row["text"] not in markdown for row in raw)
    assert "0.820000000000" not in markdown
    assert len(markdown) > 200


def test_train_projection_and_abc_prompts_ignore_counterfactual_hidden_labels():
    raw, d0 = _train_data()
    changed = copy.deepcopy(raw)
    for row in changed:
        row["disease"] = ["反事实疾病"]
        row["syndrome"] = ["反事实证候"]
        row["treatment"] = ["反事实治法"]
        row["formula"] = ["反事实方剂"]
        row["think"] = "反事实思维链"

    left = project_training_cases(raw, d0)
    right = project_training_cases(changed, d0)
    assert left == right

    model, cards = build_card_evidence(left, requested_c=2, seed=42)
    model2, cards2 = build_card_evidence(right, requested_c=2, seed=42)
    assert cards == cards2
    for card, card2 in zip(cards, cards2, strict=True):
        assert build_stage_b_prompt(card, contrast=True) == build_stage_b_prompt(card2, contrast=True)
        assert build_stage_b_prompt(card, contrast=False) == build_stage_b_prompt(card2, contrast=False)

    query = "病案症状组0，有咳嗽"
    c1 = build_stage_c_prompt("archskill_centroid_purellm", query, cards, [0, 1], [0.6, 0.4])
    c2 = build_stage_c_prompt("archskill_centroid_purellm", query, cards2, [0, 1], [0.6, 0.4])
    assert c1.encode() == c2.encode()
    assert "反事实" not in c1
    assert "反事实" not in json.dumps(model.cluster_audit, ensure_ascii=False)
    assert "反事实" not in json.dumps(model2.cluster_audit, ensure_ascii=False)


def test_contrast_and_nocontrast_remove_all_competitor_derived_material():
    raw, d0 = _train_data()
    _, cards = build_card_evidence(project_training_cases(raw, d0), requested_c=2, seed=42)
    card = cards[0]
    with_contrast = build_stage_b_prompt(card, contrast=True)
    without = build_stage_b_prompt(card, contrast=False)
    assert "rival" in with_contrast
    assert "rival" not in without
    assert "hard_negative_examples" not in without
    assert "competitive_herb_differences" not in without
    assert card["examples"]
    assert card["examples"] == card["no_contrast_examples"]
    no_contrast_payload = json.loads(without.rsplit("证据：", 1)[1])
    assert no_contrast_payload["feature_enrichment"] == card["intra_cluster_cue_enrichment"]
    assert len(no_contrast_payload["positive_examples"]) == 4
    assert all("rival_n" not in item and "log_odds" not in item
               for item in no_contrast_payload["feature_enrichment"])


def test_primary_and_retry_prompt_templates_are_utf8_and_retry_keeps_arm_material():
    raw, d0 = _train_data()
    model, cards = build_card_evidence(project_training_cases(raw, d0), requested_c=2, seed=42)
    catalog = [{k: c[k] for k in ("card_id", "title", "routing_summary", "differential_boundaries")} for c in cards]
    router = build_router_prompt("\u75c5\u6848", catalog)
    router_retry = build_router_retry_prompt("\u75c5\u6848", catalog)
    primary = build_stage_c_prompt("archskill_centroid_purellm", "\u75c5\u6848", cards, [0, 1], [0.6, 0.4])
    retry = build_stage_c_retry_prompt("archskill_centroid_purellm", "\u75c5\u6848", cards, [0, 1], [0.6, 0.4])
    for prompt in (router, router_retry, primary, retry, build_stage_b_prompt(cards[0], contrast=True)):
        assert "?" not in prompt
        assert "\ufffd" not in prompt
        assert any("\u4e00" <= char <= "\u9fff" for char in prompt)
    assert "\u53ea\u6309\u75c5\u4f8b\u6587\u672c" in router_retry
    assert "[C01]" in router_retry and "主症：" in router_retry
    assert "请结合患者完整四诊文本" in primary
    retry_material = json.loads(retry.rsplit("\n", 1)[1])
    assert retry_material["selected_cards_markdown"]
    assert retry_material["patient_text"] == "\u75c5\u6848"
    assert "d0" not in json.dumps(retry_material, ensure_ascii=False)
    stage_b = build_stage_b_prompt(cards[0], contrast=True)
    assert "35–70" in stage_b and "只写可观察" in stage_b
    assert "不得比较药频" in stage_b and "reason" in stage_b and "herb" in stage_b
    assert "主症：" in router and "鉴别：" in router
    assert "不要求复制卡片" not in primary
    assert "12–18" in primary and "reasoning" in primary


def test_router_reason_and_prediction_formula_reasoning_preserve_prose():
    full = "根据舌尖偏红、夜间睡眠欠安和胸闷气短综合判断，兼顾病程变化。"
    selected, reason = parse_router_selection({"selected_cards": ["C01", "C02"], "reason": full}, {"C01", "C02"})
    assert selected == ["C01", "C02"] and reason == full
    result = normalize_prediction({
        "syndrome": ["肺脾气虚"], "treatment": ["益气健脾"], "formula": full,
        "herbs": ["甲药", "甲药", {"name": "乙药"}], "reasoning": full,
    })
    assert result["formula"] == full
    assert result["reasoning"] == full
    assert result["herbs"] == ["甲药", "乙药"]


def test_p1_judge_primary_and_repair_prompts_are_utf8():
    from types import SimpleNamespace
    from rskill.metrics import LLMRationaleJudge

    class CaptureLLM:
        def __init__(self):
            self.messages = []
            self.calls = 0

        def chat_json(self, messages, **_kwargs):
            self.messages.append(messages)
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(ok=False, data=None, raw="bad", error="invalid_json")
            return SimpleNamespace(
                ok=True,
                data={"equivalent": True, "score": 0.8, "matched_gold_count": 1, "reason": "synthetic"},
                raw='{"equivalent":true}', error="", endpoint_id="synthetic",
            )

    llm = CaptureLLM()
    result = LLMRationaleJudge(llm).judge(
        "synthetic-case", "syndrome", ["\u9884\u6d4b\u8bc1\u5019"], ["\u53c2\u8003\u8bc1\u5019"],
    )
    assert result["ok"] is True
    assert llm.calls == 2
    prompts = "\n".join(message["content"] for call in llm.messages for message in call)
    assert "\u8bf7\u4e25\u683c\u4ec5\u8f93\u51fa\u4e00\u4e2a JSON \u5bf9\u8c61" in prompts
    assert "\u6ce8\u610f\uff1a\u4e0a\u4e00\u6b21\u8f93\u51fa\u672a\u80fd\u89e3\u6790\u4e3a\u5408\u6cd5 JSON" in prompts
    assert "\ufffd" not in prompts
    assert "?" not in prompts


def test_stage_c_arm_material_isolates_examples_d0_and_neighbors():
    raw, d0 = _train_data()
    _, cards = build_card_evidence(project_training_cases(raw, d0), requested_c=2, seed=42)
    catalog = [{k: c[k] for k in ("card_id", "title", "routing_summary", "differential_boundaries")} for c in cards]
    selected = [cards[0], cards[1]]
    neighbors = [{"text": "相似训练病案", "herbs": ["甲药"]}]
    d_skill = ["甲药", "乙药"]

    pure = stage_c_material("archskill_puretext_llmrouter", "当前病例", catalog, selected, [0.7, 0.3], neighbors, d_skill)
    nc = stage_c_material("archskill_nocontrast_puretext", "当前病例", catalog, selected, [0.7, 0.3], neighbors, d_skill)
    centroid = stage_c_material("archskill_centroid_purellm", "当前病例", catalog, selected, [0.7, 0.3], neighbors, d_skill)
    anchored = stage_c_material("archskill_anchored_llm", "当前病例", catalog, selected, [0.7, 0.3], neighbors, d_skill)
    rag = stage_c_material("archskill_cardrag_llm", "当前病例", catalog, selected, [0.7, 0.3], neighbors, d_skill)

    assert set(ARM_NAMES) == {
        "archskill_puretext_llmrouter",
        "archskill_nocontrast_puretext",
        "archskill_centroid_purellm",
        "archskill_anchored_llm",
        "archskill_cardrag_llm",
    }
    for item in (pure, nc, centroid):
        assert "neighbors" not in item and "d_skill" not in item and "training_examples" not in item
        assert "d0" not in item
    assert anchored["d_skill"] == d_skill
    assert "neighbors" not in anchored
    assert rag["neighbors"] == neighbors
    assert "d_skill" not in rag
    assert "reasoning" not in json.dumps(rag, ensure_ascii=False)
    assert "formula" not in json.dumps(rag, ensure_ascii=False)


def test_truncated_or_invalid_json_retries_with_unique_sample_and_shorter_prompt():
    for first in (
        _response({"partial": True}, finish_reason="length"),
        _response(ok=False, error="invalid_json", raw="not json"),
    ):
        llm = _scripted(first, _response({"ok": True}, finish_reason="stop"))
        result = llm_json_with_retry(
            llm,
            [{"role": "user", "content": "x" * 4000}],
            task="unit",
            sample_id="case-a",
            max_tokens=512,
            compact_prompt="short input",
        )
        assert result.data == {"ok": True}
        assert [call[2] for call in llm.calls] == ["case-a", "case-a:retry1"]
        assert llm.calls[0][3] == 512
        assert len(llm.calls[1][0][0]["content"]) == len("short input")


def test_stage_b_schema_retry_raises_token_budget_and_keeps_arm_evidence():
    raw, d0 = _train_data()
    _, cards = build_card_evidence(project_training_cases(raw, d0), requested_c=2, seed=42)
    primary = build_stage_b_prompt(cards[0], contrast=True)
    compact = build_stage_b_prompt(cards[0], contrast=True, compact=True)
    llm = _scripted(_response({"invalid": True}), _response({"valid": True}))
    result = llm_json_with_retry(
        llm, primary, task="stage-b", sample_id="sample", max_tokens=2048,
        compact_prompt=compact, retry_max_tokens=3072,
        response_validator=lambda value: value.get("valid") is True,
    )
    assert result.data == {"valid": True}
    assert [call[2] for call in llm.calls] == ["sample", "sample:retry1"]
    assert [call[3] for call in llm.calls] == [2048, 3072]
    assert "hard_negative_examples" in llm.calls[1][0][0]["content"]
    assert "competitive_herb_differences" in llm.calls[1][0][0]["content"]


def test_prediction_barrier_fsyncs_all_files_before_verification(monkeypatch):
    out_dir = ROOT / "runs" / "archskill_v6_1_llm" / "mock" / "test_tmp" / "barrier"
    sync_count = 0
    real_fsync = os.fsync

    def observed_fsync(fd):
        nonlocal sync_count
        sync_count += 1
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", observed_fsync)
    rows = {
        "108635": {arm: [{"case_id": "case0", "text_key": "tk0", "herbs": ["甲药"]}] for arm in ARM_NAMES}
    }
    manifest = write_prediction_barrier(out_dir, rows, expected_per_arm=1)
    assert sync_count >= len(ARM_NAMES) + 1
    assert manifest["barrier_complete"] is True
    assert verify_prediction_barrier(out_dir, expected_per_arm=1)["barrier_complete"] is True

    with (out_dir / "preds" / "108635_archskill_cardrag_llm.jsonl").open("a", encoding="utf-8") as f:
        f.write("{}\n")
    with pytest.raises(ValueError):
        verify_prediction_barrier(out_dir, expected_per_arm=1)


def test_stage_d_gold_projection_rejects_train_or_incomplete_rows():
    import run_archskill_v6_1_llm as runner

    val_by_id = {f"v{doc}-{i}": doc for doc in ("108635", "124126", "182") for i in range(100)}
    rows = [
        {"case_id": cid, "doctor_id": doc, "syndrome": ["\u8bc1\u5019"], "treatment": ["\u6cbb\u6cd5"]}
        for cid, doc in val_by_id.items()
    ]
    assert runner._validate_stage_d_gold_rows(rows, val_by_id, {"train-only"}) == {
        "108635": 100, "124126": 100, "182": 100
    }
    train_leak = list(rows)
    train_leak[0] = {**train_leak[0], "case_id": "train-only"}
    with pytest.raises(ValueError):
        runner._validate_stage_d_gold_rows(train_leak, val_by_id, {"train-only"})
    incomplete = list(rows)
    incomplete[1] = {**incomplete[1], "treatment": []}
    with pytest.raises(ValueError):
        runner._validate_stage_d_gold_rows(incomplete, val_by_id, {"train-only"})


def test_stage_d_gold_file_is_not_touched_before_all_prediction_files_pass_barrier(monkeypatch):
    import run_archskill_v6_1_llm as runner

    run_dir = ROOT / "runs" / "archskill_v6_1_llm" / "mock" / "test_tmp" / "gold_barrier_missing"
    gold_path = run_dir / "synthetic_gold.jsonl"
    monkeypatch.setattr(runner, "STAGE_D_GOLD_INPUT", gold_path)

    def no_gold_hash(path):
        if Path(path) == gold_path:
            raise AssertionError("gold hash was read before barrier")
        raise AssertionError("unexpected file access")

    monkeypatch.setattr(runner, "_sha_file", no_gold_hash)
    rows = [{"case_id": "v", "doctor_id": "108635", "split": "val"}]
    with pytest.raises(ValueError, match="prediction barrier"):
        runner._load_or_extract_stage_d_gold(rows, run_dir)


def test_stage_d_resume_checkpoint_is_bound_to_gold_hash():
    import run_archskill_v6_1_llm as runner

    class Judge:
        def __init__(self):
            self.calls = 0

        def judge(self, _case_id, field, _pred, gold):
            self.calls += 1
            return {"ok": True, "score": 0.9 if gold == ["\u6807\u7b7e\u7532"] else 0.4,
                    "equivalent": False, "reason": "synthetic", "matched_gold_count": 0, "field": field}

    run_dir = ROOT / "runs" / "archskill_v6_1_llm" / "mock" / "test_tmp" / "stage_d_resume"
    prediction = [{"case_id": "v-case", "text_key": "v-key", "syndrome": ["pred"], "treatment": ["pred"]}]
    judge = Judge()
    first = [{"case_id": "v-case", "text_key": "v-key", "syndrome": ["\u6807\u7b7e\u7532"], "treatment": ["\u6807\u7b7e\u7532"]}]
    second = [{"case_id": "v-case", "text_key": "v-key", "syndrome": ["\u6807\u7b7e\u4e59"], "treatment": ["\u6807\u7b7e\u4e59"]}]
    out1 = runner._judge_arm("108635", "test-arm", prediction, first, judge=judge, run_dir=run_dir)
    out2 = runner._judge_arm("108635", "test-arm", prediction, second, judge=judge, run_dir=run_dir)
    changed_prediction = [{"case_id": "v-case", "text_key": "v-key",
                           "syndrome": ["different prediction"], "treatment": ["pred"]}]
    out3 = runner._judge_arm("108635", "test-arm", changed_prediction, second,
                             judge=judge, run_dir=run_dir)
    assert judge.calls == 6
    assert out1["v-case"]["syndrome"]["score"] == 0.9
    assert out2["v-case"]["syndrome"]["score"] == 0.4
    assert out3["v-case"]["syndrome"]["score"] == 0.4


def test_retry_prompt_impact_aggregates_without_persisting_case_ids():
    import hashlib
    import run_archskill_v6_1_llm as runner

    run_dir = ROOT / "runs" / "archskill_v6_1_llm" / "mock" / "test_tmp" / "retry_impact"
    log = run_dir / "logs" / "request_metadata.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    examples = [
        ("108635", "archskill_nocontrast_puretext", "case-nc-ok", True),
        ("124126", "archskill_anchored_llm", "case-anchored-fail", False),
    ]
    predictions = {doc: {arm: [] for arm in runner.ARM_NAMES} for doc in runner.DOCTORS}
    log_rows = []
    for doc, arm, case_id, ok in examples:
        predictions[doc][arm].append({"case_id": case_id, "ok": ok})
        sample = f"archskill_v6_1:{doc}:{arm}:{case_id}:synthesis"
        log_rows.append({"task": arm, "sample_hash": hashlib.sha256(sample.encode()).hexdigest()[:20],
                         "sample_attempt": 1, "success": True, "endpoint_id": "synthetic"})
    log.write_text("".join(json.dumps(row) + "\n" for row in log_rows), encoding="utf-8")
    impact, affected = runner._frozen_retry_prompt_impact(run_dir, predictions)
    assert impact["damaged_retry_requests_total"] == 2
    assert impact["distinct_affected_cases"] == 2
    assert impact["damaged_retry_requests_by_arm"]["archskill_nocontrast_puretext"] == {
        "damaged_retry_requests": 1, "accepted_final_predictions": 1, "final_prediction_failures": 0,
    }
    assert impact["damaged_retry_requests_by_arm"]["archskill_anchored_llm"] == {
        "damaged_retry_requests": 1, "accepted_final_predictions": 0, "final_prediction_failures": 1,
    }
    assert affected == {"case-nc-ok", "case-anchored-fail"}
    assert "case-nc-ok" not in json.dumps(impact)


def test_auto_dual_workbuddy_local_proxy_needs_no_key_and_go_uses_only_approved_go_key(monkeypatch):
    import run_archskill_v6_1_llm as runner

    class FakeEndpointClient:
        calls = []

        @classmethod
        def from_endpoint(cls, endpoint_id, **kwargs):
            cls.calls.append((endpoint_id, kwargs))
            return SimpleNamespace(endpoint_id=endpoint_id, close=lambda: None)

    class FakeDual:
        def __init__(self, clients, **kwargs):
            self.clients = clients
            self.kwargs = kwargs

    out_dir = ROOT / "runs" / "archskill_v6_1_llm" / "mock" / "test_tmp" / "endpoint_init"
    out_dir.mkdir(parents=True, exist_ok=True)
    fake_env = out_dir / "credentials_placeholder.env"
    fake_env.write_text("", encoding="utf-8")
    monkeypatch.setattr(runner, "APPROVED_ENV", fake_env)
    monkeypatch.setattr(runner, "load_env_file", lambda _path: {"OPENCODE_GO_API_KEYS": "synthetic-go-key"})
    monkeypatch.setattr(runner, "RSkillLLMClient", FakeEndpointClient)
    monkeypatch.setattr(runner, "DualEndpointLLMClient", FakeDual)
    FakeEndpointClient.calls.clear()

    wrapped, _, meta = runner._make_client(out_dir, mock=False)

    assert [call[0] for call in FakeEndpointClient.calls] == ["magpie_workbuddy", "opencode_go"]
    assert FakeEndpointClient.calls[0][1]["api_keys"] == []
    assert FakeEndpointClient.calls[0][1]["base_url"] == "http://127.0.0.1:3425/v1"
    assert FakeEndpointClient.calls[1][1]["api_keys"] == ["synthetic-go-key"]
    assert FakeEndpointClient.calls[1][1]["base_url"] == "https://opencode.ai/zen/go/v1"
    assert meta["routing_mode"] == "concurrent"
    assert wrapped._client.clients[0].endpoint_id == "magpie_workbuddy"


def test_p1_cov5_is_unique_set_coverage_and_family_has_33_unique_pairs(monkeypatch):
    import run_archskill_v6_1_llm as runner

    normalizer = SimpleNamespace(normalize_list=lambda values: list(dict.fromkeys(values or [])))
    rows = [
        {"ok": True, "herbs": ["a", "b", "c", "d", "e"]},
        {"ok": True, "herbs": ["b", "f"]},
        {"ok": False, "herbs": ["g"]},
    ]
    assert runner._set_cov_at_5(rows, 8, normalizer) == pytest.approx(6 / 8)

    monkeypatch.setattr(
        runner, "_bootstrap_pair",
        lambda *_args, **_kwargs: {"diff_macro_equal_doctor": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0},
    )
    names = (*runner.ARM_NAMES, *runner.BASELINE_FILES)
    summaries = {name: {doc: [] for doc in runner.DOCTORS} for name in names}
    output = runner._comparison_tables(summaries)
    for metric in ("f1@15", "nc_f1@15"):
        pairs = [(row["left"], row["right"]) for row in output["tests"][metric]]
        assert len(pairs) == 33
        assert len(set(pairs)) == 33
        assert pairs.count(("archskill_cardrag_llm", "expel")) == 1
        assert pairs.count(("archskill_cardrag_llm", "knn_k10")) == 1
    assert output["holm_family_size_per_metric"] == 33


def test_judge_equivalence_uses_same_valid_mask_and_pairs_common_case_ids():
    import math
    import run_archskill_v6_1_llm as runner

    predictions = {}
    judge_by_id = {}
    val_by_id = {}
    for doc in runner.DOCTORS:
        predictions[doc] = []
        judge_by_id[doc] = {}
        val_by_id[doc] = []
        for i in range(2):
            cid, key = f"{doc}-c{i}", f"{doc}-t{i}"
            predictions[doc].append({"case_id": cid, "text_key": key, "herbs": ["a"]})
            val_by_id[doc].append({"case_id": cid, "text_key": key, "gold_herbs": ["a"]})
            valid = i == 0
            judge_by_id[doc][cid] = {
                "syndrome": {"ok": True, "reason": "ok" if valid else "empty_pred", "equivalent": True, "score": 0.8},
                "treatment": {"ok": True, "reason": "ok" if valid else "empty_pred", "equivalent": True, "score": 0.7},
            }
    rows_by_doc = {
        doc: runner._judge_rows_by_arm(doc, judge_by_id[doc], predictions[doc], val_by_id[doc])
        for doc in runner.DOCTORS
    }
    assert all(math.isnan(rows_by_doc[doc][1]["syndrome_equiv"]) for doc in runner.DOCTORS)
    paired = runner._bootstrap_pair(rows_by_doc, rows_by_doc, "syndrome_equiv", pair_key="case_id", n_boot=20)
    assert paired["n"] == 3
    assert paired["paired_on"] == "case_id"


def test_markdown_report_structure_validator_checks_tables_and_fences():
    import run_archskill_v6_1_llm as runner

    good = "| a | b |\n|---|---|\n| x | y |\n\n```json\n{\"x\": 1}\n```\n"
    bad = "| a | b |\n|---|---|\n| x |\n```json\n{\"x\": 1}\n"
    assert runner._markdown_structure_errors(good) == []
    errors = runner._markdown_structure_errors(bad)
    assert any("table has" in error for error in errors)
    assert any("unclosed fenced" in error for error in errors)


def test_mock_pipeline_runs_a_to_d_without_network_or_raw_parquet():
    out_dir = ROOT / "runs" / "archskill_v6_1_llm" / "mock" / "test_tmp" / "mock_pipeline"
    raw, d0 = _train_data()
    val = [
        {"case_id": "v0", "text_key": "vk0", "text": "當前病例甲", "gold_herbs": ["甲藥"], "syndrome": ["脾虛"], "treatment": ["健脾"]},
        {"case_id": "v1", "text_key": "vk1", "text": "當前病例乙", "gold_herbs": ["丙藥"], "syndrome": ["肺熱"], "treatment": ["清肺"]},
    ]

    class Offline:
        endpoint_id = "mock"

        def __init__(self):
            self.calls = 0

        def chat_json(self, messages, *, task, sample_id, temperature=0.0, max_tokens=None):
            self.calls += 1
            if task.endswith("router"):
                return _response({"selected_cards": ["C01", "C02"], "reason": "synthetic"})
            return _response({
                "syndrome": ["synthetic"],
                "treatment": ["synthetic"],
                "formula": "synthetic",
                "herbs": ["甲药", "乙药", "丙药"],
                "reasoning": "synthetic",
            })

    llm = Offline()
    result = run_mock_pipeline(raw, d0, val, llm=llm, out_dir=out_dir, requested_c=2)
    assert result["stages"] == ["A", "B", "C", "D"]
    assert result["prediction_barrier"]["barrier_complete"] is True
    assert result["scored_cases"] == len(ARM_NAMES) * len(val)
    assert llm.calls > 0
    books = list((out_dir / "skillbooks").glob("*.json"))
    assert books
    assert list((out_dir / "skillbooks").glob("*.md"))
    train_text = raw[0]["text"]
    assert all(train_text not in p.read_text(encoding="utf-8") for p in books)
    assert (out_dir / "audit" / "stage_d_started.json").exists()


def test_runner_mock_is_synthetic_and_never_reads_real_approved_data(monkeypatch):
    import run_archskill_v6_1_llm as runner

    def forbidden(*_args, **_kwargs):
        raise AssertionError("mock must not read approved real inputs")

    monkeypatch.setattr(runner, "_read_approved_p1", forbidden)
    out_dir = ROOT / "runs" / "archskill_v6_1_llm" / "mock" / "test_tmp" / "runner_synthetic"
    result = runner._run_mock_synthetic(out_dir)
    assert result["stages"] == ["A", "B", "C", "D"]
    assert result["reads_real_dataset"] is False and result["reads_real_gold"] is False
    assert result["network_calls"] == 0
    assert result["scored_cases"] == len(ARM_NAMES) * 3
    assert (out_dir / "skillbooks" / "mock_contrast.md").is_file()
    assert (out_dir / "prediction_barrier.json").is_file()
    assert "mock-val-001" not in (out_dir / "logs" / "request_metadata.jsonl").read_text(encoding="utf-8")


def _compact_sample_card(card_id="C01", summary="晨咳痰少、鼻痒清涕；舌边齿痕、苔白厚腻"):
    return {
        "card_id": card_id,
        "title": "晨咳鼻痒痰湿证",
        "routing_summary": summary,
        "indications": ["晨起咳嗽、咽痒", "鼻痒、喷嚏、清涕"],
        "differential_boundaries": ["晨起咳嗽、鼻痒、清涕选本卡；若高热痰鸣则归竞争卡"],
        "abduced_syndrome": ["肺脾气虚", "痰湿阻肺"],
        "abduced_treatment": ["益气化痰", "宣肺通窍"],
        "formula_rationale": "健脾益气；宣肺化痰、通窍止咳。",
        "core_herbs_with_roles": [
            {"name": "柴胡", "role": "君", "function": "和解少阳，疏肝解郁", "observed_p": 0.95},
            {"name": "半夏", "role": "燥湿化痰", "function": "降逆和胃", "observed_p": 0.8},
        ],
        "core_backbone_stats": [{"herb": "柴胡", "p": 0.95}, {"herb": "半夏", "p": 0.8}],
        "frequent_adjuncts_stats": [{"herb": "桔梗", "p": 0.45}, {"herb": "陈皮", "p": 0.3}],
        "conditional_modifications": [
            {"trigger": "咳嗽、痰多", "action": "ADD", "herbs": ["前胡"], "reason": "前胡降气化痰，可止咳平喘"},
        ],
        "textbook_traps": [{"herb": "甘草", "posterior_fp": 0.84,
                            "reason": "训练统计显示甘草误用后验概率高，无证据支持常规加入。"}],
        "generation_ok": True,
        "raw_model_response": "never render raw response",
    }


def test_compact_card_keeps_required_sections_and_not_raw_generation():
    from rskill.methods.archskill_compact import render_compact_card

    card = _compact_sample_card()
    text = render_compact_card(card)
    for label in ("指征/辨证", "鉴别", "证候", "治法", "方义", "骨干药", "佐药", "加减", "避药"):
        assert label in text
    assert card["raw_model_response"] not in text
    assert "甘草" in text and "不支持常规加入" in text


def test_compact_formula_and_modification_reasons_drop_duplicate_herbs_and_case_detail():
    from rskill.methods.archskill_compact import render_compact_card

    card = _compact_sample_card()
    card["formula_rationale"] = "以柴胡、半夏疏肝化痰；全方针对肺脾气虚，标本兼顾、散结而不伤正。"
    card["textbook_traps"] = []
    card["conditional_modifications"] = [
        {"trigger": "胸闷气短", "action": "ADD", "herbs": ["半夏"],
         "reason": "训练病例中患者4岁、痰多时出现频次较高，取其化痰降逆。"},
    ]
    text = render_compact_card(card)
    formula_line = next(line for line in text.splitlines() if line.startswith("方义："))
    mod_line = next(line for line in text.splitlines() if line.startswith("加减："))
    assert "柴胡" not in formula_line and "半夏" not in formula_line
    assert "标本兼顾" in formula_line and "化痰降逆" in mod_line
    assert "训练病例" not in text and "4岁" not in text
    assert "避药：未见训练避药证据" in text


def test_compact_formula_preserves_distinct_group_actions_without_herb_repetition():
    from rskill.methods.archskill_compact import render_compact_card

    card = _compact_sample_card()
    card["formula_rationale"] = (
        "\u4ee5\u767e\u90e8\u3001\u6b3e\u51ac\u82b1\u3001\u7518\u8349\u6b62\u54b3\u5316\u75f0\uff1b"
        "\u8f9b\u5937\u901a\u9f3b\u7a8d\uff1b\u767d\u524d\u3001\u82cd\u8033\u5b50\u52a9\u5316\u75f0\u6b62\u54b3\u901a\u7a8d\uff1b"
        "\u6842\u679d\u3001\u9ebb\u9ec4\u5ba3\u80ba\u6563\u5bd2\uff1b\u767d\u672f\u3001\u830f\u82d3\u3001\u7d2b\u82cf\u6897\u5065\u813e\u8c03\u4e2d\u3002"
    )
    card["core_herbs_with_roles"] = []
    card["core_backbone_stats"] = [
        {"herb": name, "p": 0.7}
        for name in [
            "\u767e\u90e8", "\u6b3e\u51ac\u82b1", "\u7518\u8349", "\u8f9b\u5937",
            "\u767d\u524d", "\u82cd\u8033\u5b50", "\u6842\u679d", "\u9ebb\u9ec4",
            "\u767d\u672f", "\u830f\u82d3", "\u7d2b\u82cf\u6897",
        ]
    ]
    text = render_compact_card(card)
    formula_line = next(line for line in text.splitlines() if line.startswith("\u65b9\u4e49\uff1a"))

    for herb in ["\u767d\u524d", "\u82cd\u8033\u5b50", "\u7d2b\u82cf\u6897", "\u6842\u679d"]:
        assert herb not in formula_line
    for action in ["\u6b62\u54b3\u5316\u75f0", "\u901a\u9f3b\u7a8d", "\u5ba3\u80ba\u6563\u5bd2", "\u5065\u813e\u8c03\u4e2d"]:
        assert action in formula_line


def test_compact_catalog_prefers_full_summary_and_fallback_is_counted():
    from rskill.methods.archskill_compact import render_compact_catalog

    first = _compact_sample_card("C01", "症状晨咳、痰少、舌苔白腻；脉象细滑且右关稍滑")
    second = _compact_sample_card("C02", "")
    second["indications"] = ["易惊醒、苔厚腻"]
    catalog, audit = render_compact_catalog([first, second])
    assert audit["examples"]["routing_summary"][0]["text"] == first["routing_summary"]
    assert "主症：症状晨咳" in catalog
    assert "舌脉：" in catalog and "鉴别：" in catalog
    assert "晨起咳嗽、咽痒" not in catalog
    assert "柴胡" not in catalog and "半夏" not in catalog
    assert audit["counts"]["routing_summary"] == 1
    assert audit["counts"]["indications_fallback"] == 1


def test_card_body_tfidf_fit_uses_only_markdown_cards_and_stable_ties():
    from rskill.methods.archskill_compact import card_body_from_skillbook, fit_card_text_tfidf, route_tfidf

    markdown = (
        "## 目录\n- [C01] 不进入拟合\n- [C02] 不进入拟合\n\n"
        "### [C01] 咳嗽甲卡\n晨起咳嗽，痰少难咯。\n\n"
        "### [C02] 咳嗽乙卡\n午后咳嗽，痰多黏稠。\n"
    )
    bodies = card_body_from_skillbook(markdown)
    assert list(bodies) == ["C01", "C02"]
    assert "咳嗽甲卡" in bodies["C01"] and "C01" not in bodies["C01"]
    assert "不进入拟合" not in "".join(bodies.values())
    vectorizer, audit = fit_card_text_tfidf(markdown, source_name="synthetic-card-markdown")
    before = sorted(vectorizer.vocabulary_)
    routes = route_tfidf(vectorizer, audit["fit_document_ids"], ["病例独有查询词元TOKENXYZ"])
    assert audit["fit_document_count"] == 2
    assert audit["ngram_range"] == [2, 4] and audit["norm"] == "l2"
    assert "TOKENXYZ" not in "".join(vectorizer.vocabulary_)
    assert routes[0]["selected_card_ids"] == ["C01", "C02"]
    assert before == sorted(vectorizer.vocabulary_)
    all_zero = route_tfidf(vectorizer, audit["fit_document_ids"], ["no-overlap-opaque-query-987654"])[0]
    assert all_zero["selected_card_ids"] == ["C01", "C02"]
    assert all_zero["scores"] == [0.0, 0.0]


def test_cardonly_route_weights_and_score_map_match_program_mixer():
    from rskill.methods.archskill import card_score_map
    from rskill.methods.archskill_compact import card_only_score_map, rank_card_only_scores, top2_route_weights

    cards = [
        {"card_id": "C01", "full_formula_scores": {"A": 0.8, "B": 0.4},
         "suppress_herbs": [{"herb": "B", "posterior_fp": 0.9, "d0_n": 4}]},
        {"card_id": "C02", "full_formula_scores": {"B": 0.8, "C": 0.6}, "suppress_herbs": []},
    ]
    equal = top2_route_weights([0.3, 0.1], similarity_weighted=False)
    assert equal == [0.5, 0.5]
    weighted = top2_route_weights([0.3, 0.1], similarity_weighted=True)
    assert weighted == pytest.approx([0.75, 0.25])
    assert top2_route_weights([0.0, 0.0], similarity_weighted=True) == [0.5, 0.5]

    original = card_score_map(SimpleNamespace(cards=cards), [0, 1], equal)
    actual = card_only_score_map(cards, ["C01", "C02"], equal)
    assert actual == original
    assert rank_card_only_scores(actual) == ["A", "B", "C"]


def test_frozen_compact_books_meet_p1_token_budgets_when_available():
    from rskill.methods.archskill_compact import render_compact_skillbook

    root = ROOT / "runs" / "archskill_v6_1_llm" / "real" / "skillbooks"
    if not root.is_dir() or len(list(root.glob("*_contrast.json"))) != 3:
        pytest.skip("first-round v6.1 skillbook outputs are not present")
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        markdown, audit = render_compact_skillbook(payload["cards"])
        assert audit["card_count"] == len(payload["cards"])
        assert audit["card_max_tokens"] <= 450
        assert audit["card_pair_max_tokens"] <= 1000
        assert 1600 <= audit["catalog_tokens"] <= 2400
        assert audit["book_tokens"] <= 13000
        assert "\ufffd" not in markdown and "????" not in markdown

