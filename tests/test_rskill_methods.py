"""Offline unit, anti-leakage, snapshot, and cache-key tests for all 8 evolving methods."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import (
    CasebookBaseline,
    CaseRAGBaseline,
    CaseRAGPoolBaseline,
    ZeroShotLLMBaseline,
    memory_records_tokens,
    select_kmeans_prototype_cases,
    select_kmeans_prototypes,
)
from rskill.data import text_key
from rskill.engine import OnlineEngine
from rskill.llm import BudgetExceededError, CostLedger, MockRSkillLLM, RSkillLLMClient
from rskill.methods import (
    GENERAL_METHODS,
    ACEAgent,
    DynamicCheatsheetAgent,
    ExpeLAgent,
    HtTAgent,
    HypoGeniCAgent,
    ReasoningBankAgent,
    STaRRationaleAgent,
    TfidfSVDEmbedder,
    TrainingFreeGRPOAgent,
    build_evolving_method,
)
from rskill.metrics import LLMRationaleJudge
from rskill.schema import CaseGold, CaseInput, GoldStore, MemoryState


def _make_single_doctor_cases() -> tuple[list[CaseInput], list[CaseInput], dict[str, CaseGold]]:
    train_raw = [
        ("tr01", "主诉:鼻塞流涕打喷嚏2周。现病史:晨起加重，鼻痒，舌淡红苔薄白，脉浮。", ("柴胡", "黄芩", "甘草", "辛夷", "苍耳子", "防风")),
        ("tr02", "主诉:小儿咳嗽痰白3天。现病史:夜间咳甚，鼻塞流清涕，苔薄白，脉浮滑。", ("麻黄", "杏仁", "甘草", "紫苏梗", "蝉蜕", "前胡")),
        ("tr03", "主诉:鼻塞喷嚏反复1月。现病史:遇冷风加重，鼻流清涕，舌淡苔白，脉细。", ("黄芪", "白术", "防风", "辛夷", "苍耳子", "甘草")),
        ("tr04", "主诉:咳嗽咽痒声嘶5天。现病史:痰少难咯，鼻塞，舌红苔薄黄，脉浮数。", ("柴胡", "黄芩", "蝉蜕", "桔梗", "甘草", "紫苏梗")),
        ("tr05", "主诉:发热咳嗽2天。现病史:微恶风，鼻塞流涕，咽红，舌红苔薄白，脉数。", ("银花", "连翘", "柴胡", "黄芩", "甘草", "蝉蜕")),
        ("tr06", "主诉:反复鼻痒鼻塞2月。现病史:晨起喷嚏连作，纳呆，苔白腻，脉滑。", ("柴胡", "黄芩", "苍耳子", "辛夷", "白术", "茯苓")),
    ]
    val_raw = [
        ("va01", "主诉:鼻塞流清涕喷嚏1周。现病史:遇风加重，舌淡苔薄白，脉浮细。", ("柴胡", "黄芩", "辛夷", "苍耳子", "甘草", "防风")),
        ("va02", "主诉:小儿咳嗽伴鼻塞4天。现病史:痰白量少，咽痒，苔薄白，脉浮。", ("柴胡", "黄芩", "紫苏梗", "蝉蜕", "甘草", "杏仁")),
    ]
    tr_cases, va_cases, golds = [], [], {}
    for cid, txt, herbs in train_raw:
        tr_cases.append(CaseInput(cid, txt, text_key(txt), "train", "doc_A", f"pg_{cid}"))
        golds[cid] = CaseGold(
            cid,
            herbs,
            herbs,
            ("鼻鼽",),
            ("风寒袭肺证",),
            ("疏风通窍",),
            ("苍耳子散",),
        )
    for cid, txt, herbs in val_raw:
        va_cases.append(CaseInput(cid, txt, text_key(txt), "val", "doc_A", f"pg_{cid}"))
        golds[cid] = CaseGold(
            cid,
            herbs,
            herbs,
            ("鼻鼽",),
            ("风寒袭肺证",),
            ("疏风通窍",),
            ("苍耳子散",),
        )
    return tr_cases, va_cases, golds


def _smart_mock_handler(messages: list[dict[str, str]], task: str, sample_id: str) -> dict[str, Any]:
    """Deterministic task-aware mock handler exercising every method's update & memory ops."""
    user = messages[-1]["content"]
    if "rationalize" in task:
        return {
            "reasoning": "鼻塞流涕配伍柴胡黄芩辛夷苍耳子疏风通窍。",
            "inferred_syndrome": ["风寒束表证"],
            "inferred_treatment": ["疏风通窍"],
            "inferred_formula": ["苍耳子散"],
        }
    if task.startswith("expel_update"):
        return {
            "operations": [
                {"op": "ADD", "text": f"鼻塞流涕优先考虑柴胡、黄芩、辛夷、苍耳子配伍（{sample_id[-4:]}）。"},
                {"op": "UPVOTE", "index": 1},
            ]
        }
    if task == "dynamic_cheatsheet_curate":
        return {
            "cheatsheet": f"<cheatsheet>\n- 鼻塞喷嚏核心药：柴胡、黄芩、辛夷、苍耳子、甘草\n- 咳嗽咽痒配伍：紫苏梗、蝉蜕（步{sample_id[-4:]}）\n</cheatsheet>"
        }
    if task == "ace_generate":
        return {
            "bullet_ids": ["B001"],
            "reasoning": "风寒鼻塞疏风通窍",
            "syndrome": ["风寒袭肺证"],
            "treatment": ["疏风通窍"],
            "formula": ["苍耳子散"],
            "herbs": ["柴胡", "黄芩", "甘草", "辛夷", "防风", "茯苓"],
        }
    if task == "ace_reflect":
        return {
            "error_analysis": "需强化苍耳子、紫苏梗在鼻塞咳嗽中的权重。",
            "bullet_tags": [{"id": "B001", "tag": "helpful"}],
            "candidate_insights": [
                {"section": "核心用药与高频配伍", "content": "鼻塞流涕常联合柴胡、黄芩、辛夷、苍耳子。"}
            ],
        }
    if task == "ace_curate":
        return {
            "operations": [
                {"op": "ADD", "section": "核心用药与高频配伍", "content": f"鼻塞流涕首选柴胡黄芩辛夷苍耳子（{sample_id[-4:]}）"},
                {"op": "TAG", "id": "B001", "tag": "helpful"},
            ]
        }
    if task.startswith("hypogenic_gen"):
        return {
            "hypotheses": [
                f"鼻塞流清涕患者优先选用柴胡、黄芩、辛夷、苍耳子（{sample_id[-4:]}）。",
                f"咳嗽咽痒伴鼻塞优先加入紫苏梗与蝉蜕（{sample_id[-4:]}）。",
            ]
        }
    if task == "htt_induce":
        return {
            "rules": [
                {
                    "if_pattern": "鼻塞流涕或喷嚏",
                    "condition_keywords": ["鼻塞", "流涕"],
                    "then_herbs": ["柴胡", "黄芩", "辛夷", "苍耳子"],
                    "rationale": "疏风清热通窍",
                }
            ]
        }
    if task == "training_free_grpo_sem_adv":
        return {"semantic_advantage": f"高分采样包含柴胡黄芩辛夷苍耳子，应强化鼻窍用药（{sample_id[-4:]}）。"}
    if task == "training_free_grpo_exp_update":
        return {
            "operations": [
                {"op": "ADD", "content": f"鼻塞喷嚏优先选用柴胡、黄芩、辛夷、苍耳子（{sample_id[-4:]}）。"}
            ]
        }
    if task.startswith("reasoning_bank_distill"):
        return {
            "items": [
                {
                    "title": f"鼻塞通窍策略{sample_id[-3:]}",
                    "description": "鼻塞流涕优先配伍柴胡黄芩辛夷苍耳子",
                    "content": "遇鼻塞、喷嚏、流涕，核心君臣药优先考虑柴胡、黄芩、甘草、辛夷、苍耳子。",
                }
            ]
        }
    # Vary rollout slightly by sample_id so GRPO sees non-zero variance across G=4
    if "training_free_grpo" in task and sample_id.endswith("g1"):
        herbs = ["柴胡", "黄芩", "甘草", "苍耳子", "辛夷", "防风"]
    elif "training_free_grpo" in task and sample_id.endswith("g2"):
        herbs = ["茯苓", "白术", "陈皮", "半夏", "甘草", "党参"]
    elif "咳嗽" in user:
        herbs = ["柴胡", "黄芩", "紫苏梗", "蝉蜕", "甘草", "杏仁"]
    else:
        herbs = ["柴胡", "黄芩", "甘草", "辛夷", "防风", "白术"]
    return {
        "reasoning": "辨证为风寒/风热犯肺，予疏风通窍止咳。",
        "syndrome": ["风寒袭肺证"],
        "treatment": ["疏风通窍"],
        "formula": ["苍耳子散"],
        "herbs": herbs,
    }


def _make_agent(method_name: str, llm) -> Any:
    kwargs: dict[str, Any] = {}
    if method_name == "hypogenic":
        kwargs = {"init_batch_size": 2, "wrong_pool_size": 2}
    elif method_name == "htt":
        kwargs = {"min_occ": 2, "min_acc": 0.4}
    elif method_name == "training_free_grpo":
        kwargs = {"group_size": 4, "update_batch_size": 2, "rollout_workers": 1}
    elif method_name == "expel":
        kwargs = {"compare_success_every": 2}
    elif method_name == "reasoning_bank":
        kwargs = {"embedder": TfidfSVDEmbedder(n_components=16)}
    return build_evolving_method(method_name, llm, **kwargs)


@pytest.mark.parametrize("method_name", GENERAL_METHODS)
def test_all_8_methods_online_anti_leakage_and_no_hidden_rationale(method_name: str, tmp_path: Path):
    """For every method:
    1) Counterfactually mutating gold.herbs at step >= t MUST NOT affect predictions at <= t.
    2) Mutating ALL hidden rationales (syndrome/treatment/formula/disease) MUST yield identical
       predictions and identical memory snapshots (proving training never reads hidden labels).
    """
    tr_cases, _, golds = _make_single_doctor_cases()
    t = 3

    mut_future = dict(golds)
    for c in tr_cases[t:]:
        mut_future[c.case_id] = CaseGold(
            case_id=c.case_id,
            herbs=("附子", "干姜", "肉桂", "细辛", "乌头"),
            raw_herbs=("附子", "干姜", "肉桂", "细辛", "乌头"),
            disease=("篡改疾病",),
            syndrome=("篡改证候",),
            treatment=("篡改治法",),
            formula=("篡改方剂",),
        )

    mut_rationale = {
        cid: CaseGold(
            case_id=g.case_id,
            herbs=g.herbs,
            raw_herbs=g.raw_herbs,
            disease=("完全不同的假病",),
            syndrome=("完全不同的假证候",),
            treatment=("完全不同的假治法",),
            formula=("完全不同的假方剂",),
        )
        for cid, g in golds.items()
    }

    engine = OnlineEngine(fsync=False)
    p_orig = tmp_path / f"{method_name}_orig.jsonl"
    p_fut = tmp_path / f"{method_name}_fut.jsonl"
    p_rat = tmp_path / f"{method_name}_rat.jsonl"

    ag_orig = _make_agent(method_name, MockRSkillLLM(handler=_smart_mock_handler))
    ag_fut = _make_agent(method_name, MockRSkillLLM(handler=_smart_mock_handler))
    ag_rat = _make_agent(method_name, MockRSkillLLM(handler=_smart_mock_handler))

    engine.run(tr_cases, GoldStore(golds), ag_orig, MemoryState(), p_orig, update=True, resume=False)
    engine.run(tr_cases, GoldStore(mut_future), ag_fut, MemoryState(), p_fut, update=True, resume=False)
    engine.run(tr_cases, GoldStore(mut_rationale), ag_rat, MemoryState(), p_rat, update=True, resume=False)

    # 1. Steps 0..t (inclusive) MUST be byte-for-byte identical despite future mutation
    orig_lines = p_orig.read_text(encoding="utf-8").splitlines()
    fut_lines = p_fut.read_text(encoding="utf-8").splitlines()
    assert orig_lines[: t + 1] == fut_lines[: t + 1], f"{method_name} leaked future gold!"

    # 2. Mutating hidden rationales MUST yield identical predictions & snapshots
    assert p_orig.read_bytes() == p_rat.read_bytes(), f"{method_name} read hidden rationale!"
    assert ag_orig.export_snapshot() == ag_rat.export_snapshot()
    assert "完全不同的假证候" not in ag_rat.render_memory_text()
    assert "完全不同的假治法" not in ag_rat.render_memory_text()
    assert "完全不同的假方剂" not in ag_rat.render_memory_text()


@pytest.mark.parametrize("method_name", GENERAL_METHODS)
def test_all_8_methods_snapshot_save_load_and_frozen_eval_equivalence(method_name: str, tmp_path: Path):
    """Exporting a checkpoint snapshot, reloading into a fresh agent, and running frozen eval
    must yield byte-for-byte identical predictions and non-empty memory."""
    tr_cases, va_cases, golds = _make_single_doctor_cases()
    engine = OnlineEngine(fsync=False)

    mem = MemoryState()
    ag_trained = _make_agent(method_name, MockRSkillLLM(handler=_smart_mock_handler))
    engine.run(tr_cases, GoldStore(golds), ag_trained, mem, tmp_path / f"{method_name}_tr.jsonl", update=True, resume=False)

    snap_path = tmp_path / f"{method_name}_step6.json"
    snap = ag_trained.save_snapshot(snap_path, step=len(tr_cases))
    for req_key in ("method", "step", "entry_count", "char_count", "est_tokens", "memory_text", "state"):
        assert req_key in snap
    assert snap["method"] == method_name
    assert snap["step"] == len(tr_cases)
    assert snap["entry_count"] >= 1
    assert snap["char_count"] > 0 and snap["est_tokens"] > 0

    # Eval directly with trained agent vs fresh agent loaded from snapshot
    ag_trained.set_eval_mode(True)
    ag_reloaded = _make_agent(method_name, MockRSkillLLM(handler=_smart_mock_handler))
    ag_reloaded.load_snapshot_file(snap_path)
    ag_reloaded.set_eval_mode(True)

    ev1 = tmp_path / f"{method_name}_eval1.jsonl"
    ev2 = tmp_path / f"{method_name}_eval2.jsonl"
    preds1, _ = engine.run(va_cases, GoldStore(golds), ag_trained, mem, ev1, update=False, resume=False)
    preds2, _ = engine.run(va_cases, GoldStore(golds), ag_reloaded, mem, ev2, update=False, resume=False)

    assert ev1.read_bytes() == ev2.read_bytes()
    for c in va_cases:
        pr = preds1[c.case_id]
        assert pr.ok and pr.herbs and pr.syndrome and pr.treatment and pr.formula


def test_training_free_grpo_g4_cache_keys_and_eval_temp0(tmp_path: Path):
    """Training-Free GRPO must invoke G=4 distinct sample_ids with temperature=0.7 on train,
    hit distinct (model, prompt, sample_id) cache keys, reuse all 4 on replay, and use T=0 on eval."""
    tr_cases, va_cases, golds = _make_single_doctor_cases()
    transport_log: list[dict[str, Any]] = []

    def fake_transport(payload, api_key):
        idx = len(transport_log)
        transport_log.append({
            "temperature": payload["temperature"],
            "model": payload["model"],
            "n_msgs": len(payload["messages"]),
        })
        herbs = ["柴胡", "黄芩", "辛夷", "苍耳子", "甘草"] if idx % 2 == 0 else ["茯苓", "白术", "陈皮", "半夏", "甘草"]
        content = json.dumps(
            {
                "syndrome": ["风寒袭肺证"],
                "treatment": ["疏风通窍"],
                "formula": ["苍耳子散"],
                "herbs": herbs,
                "semantic_advantage": "强化柴胡黄芩辛夷苍耳子",
                "operations": [{"op": "ADD", "content": "鼻塞流涕首选柴胡黄芩辛夷苍耳子"}],
            },
            ensure_ascii=False,
        )
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
        }

    db_path = tmp_path / "grpo_cache.sqlite"
    client = RSkillLLMClient(model="ds-test", cache_path=db_path, transport=fake_transport)
    agent = TrainingFreeGRPOAgent(client, group_size=4, rollout_temperature=0.7, update_batch_size=1, rollout_workers=1)

    # First pass on tr_cases[0]: 4 rollouts at T=0.7
    pred1 = agent.predict(tr_cases[0], MemoryState())
    assert len(pred1.meta["group_rollouts"]) == 4
    sids = [r["sample_id"] for r in pred1.meta["group_rollouts"]]
    assert len(set(sids)) == 4
    assert len(transport_log) == 4
    assert all(abs(e["temperature"] - 0.7) < 1e-6 for e in transport_log)

    # Replay same predict BEFORE update -> all 4 MUST hit SQLite cache (0 new transport calls!)
    pred1_replay = agent.predict(tr_cases[0], MemoryState())
    assert len(transport_log) == 4
    assert pred1_replay.meta["group_rollouts"] == pred1.meta["group_rollouts"]

    # Update runs semantic advantage (T=0.0) + exp updater (T=0.0)
    mem = MemoryState()
    agent.update(mem, tr_cases[0], pred1, golds[tr_cases[0].case_id])
    assert agent.memory_entry_count() == 1

    # Frozen eval: single call at temperature=0.0
    n_before_eval = len(transport_log)
    agent.set_eval_mode(True)
    eval_pred = agent.predict(va_cases[0], mem)
    assert eval_pred.ok and len(transport_log) == n_before_eval + 1
    assert transport_log[-1]["temperature"] == 0.0
    client.close()


def test_llm_rationale_judge_format_repair_retry(tmp_path: Path):
    """LLMRationaleJudge retries once with a format-repair prompt when the first response is invalid JSON."""
    calls = {"n": 0}

    def flaky_json_transport(payload, api_key):
        calls["n"] += 1
        if calls["n"] == 1:
            content = "我认为这两者语义基本一致，打分 0.85（忘了输出JSON）"
        else:
            content = '{"equivalent": true, "score": 0.85, "matched_gold_count": 1, "reason": "语义等价"}'
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
        }

    client = RSkillLLMClient(model="ds-judge", cache_path=tmp_path / "judge.sqlite", transport=flaky_json_transport)
    judge = LLMRationaleJudge(client)
    res = judge.judge("c01", "syndrome", ["肝气郁结证"], ["肝郁气滞证"])
    assert calls["n"] == 2
    assert res["ok"] is True
    assert res["repaired"] is True
    assert res["equivalent"] is True
    assert res["score"] == pytest.approx(0.85)
    client.close()


def test_unified_4_field_baselines():
    """ZeroShotLLMBaseline and CaseRAGBaseline parse and populate all 4 fields including formula."""
    tr_cases, va_cases, golds = _make_single_doctor_cases()
    mem = MemoryState()
    for c in tr_cases:
        mem.add(c, golds[c.case_id], include_rationale=False)
    mock = MockRSkillLLM(handler=_smart_mock_handler)
    zs = ZeroShotLLMBaseline(mock)
    rag = CaseRAGBaseline(mock, k=3)
    p_zs = zs.predict(va_cases[0], mem)
    p_rag = rag.predict(va_cases[0], mem)
    assert p_zs.ok and p_zs.formula == ["苍耳子散"]
    assert p_rag.ok and p_rag.formula == ["苍耳子散"]


def test_ace_uncapped_growth_above_50_and_semantic_dedup():
    """Faithful ACE (max_bullets=None) grows past 50 bullets without truncation and deduplicates near-duplicates."""
    agent = ACEAgent(MockRSkillLLM(handler=_smart_mock_handler), max_bullets=None)
    syms = ["鼻塞流涕", "干咳少痰", "失眠多梦", "胃脘胀痛", "头晕目眩", "腰膝酸软", "胁肋刺痛", "便溏纳呆", "咽喉肿痛", "心悸怔忡"]
    pulses = ["脉浮紧苔白", "脉弦滑苔黄腻", "脉细弱舌淡胖", "脉沉细尺弱", "脉滑数舌红", "脉涩舌紫暗"]
    herbs_p = ["柴胡黄芩", "麻黄杏仁", "茯苓白术", "丹参川芎", "熟地山萸肉", "天麻钩藤"]
    ops = []
    for i in range(60):
        s = syms[i % len(syms)]
        p = pulses[(i // len(syms)) % len(pulses)]
        h = herbs_p[(i + i // 3) % len(herbs_p)]
        ops.append({
            "op": "ADD",
            "section": "症状舌脉加减规则",
            "content": f"{s}兼{p}时优先选{h}配伍（独立规则编号{chr(0x4E00 + i * 37)}{chr(0x5200 + i * 29)}）",
        })
    # Apply in batches of 6 (per step cap)
    for start in range(0, 60, 6):
        agent._apply_delta_ops(ops[start : start + 6], [])
    assert len(agent.bullets) == 60
    assert agent.memory_entry_count() == 60

    # Near-duplicate ADD should NOT add a 61st bullet, instead reinforces existing bullet & increments DEDUP_SKIP
    before_help = agent.bullets[0]["helpful_count"]
    near_dup = agent.bullets[0]["content"] + "。"
    agent._apply_delta_ops(
        [{"op": "ADD", "section": "症状舌脉加减规则", "content": near_dup}],
        [],
    )
    assert len(agent.bullets) == 60
    assert agent.bullets[0]["helpful_count"] == before_help + 1
    assert agent._op_counts["DEDUP_SKIP"] >= 1


def test_dc_curator_routing_finish_reason_and_budget_breaker(tmp_path: Path):
    """DC-Cu routes Curator calls to dedicated curator_llm, records finish_reason in cache & CostLedger,
    enforces hard max_live_calls circuit breaker, and NEVER commits truncated finish_reason='length' outputs."""
    from rskill.methods.dynamic_cheatsheet import _DC_CURATOR_SYSTEM

    # Prompt must contain an explicit safe length ceiling
    assert "2,800 字以内" in _DC_CURATOR_SYSTEM

    tr_cases, _, golds = _make_single_doctor_cases()
    main_calls: list[dict[str, Any]] = []
    cur_calls: list[dict[str, Any]] = []

    def main_transport(payload, api_key):
        main_calls.append(payload)
        return {
            "model": payload["model"],
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": json.dumps({
                    "syndrome": ["风寒袭肺证"],
                    "treatment": ["疏风通窍"],
                    "formula": ["苍耳子散"],
                    "herbs": ["柴胡", "黄芩", "甘草", "辛夷", "苍耳子"] * 3,
                }, ensure_ascii=False)},
            }],
            "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
        }

    valid_v1 = "<cheatsheet>\n- 第一版有效临床速查手册：柴胡黄芩甘草核心配伍。\n</cheatsheet>"
    valid_v2_compact = "<cheatsheet>\n- 精简压缩版第二版手册：柴胡黄芩甘草配伍辛夷白芷。\n</cheatsheet>"
    truncated_bad = "<cheatsheet>\n- 被截断的坏版本绝不能写入记忆"  # unclosed + length

    def curator_transport(payload, api_key):
        idx = len(cur_calls)
        user_txt = payload["messages"][-1]["content"]
        cur_calls.append({"max_tokens": payload["max_tokens"], "api_key": api_key, "user_txt": user_txt})
        if idx == 0:
            # Step 1: clean stop -> commits valid_v1
            return {
                "model": payload["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"cheatsheet": valid_v1}, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
            }
        if idx == 1:
            # Step 2 initial call: finish_reason="length" -> MUST NOT commit, triggers compacting retry!
            return {
                "model": payload["model"],
                "choices": [{"finish_reason": "length", "message": {"content": json.dumps({"cheatsheet": truncated_bad}, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 4096, "total_tokens": 4296},
            }
        if idx == 2:
            # Step 2 retry_compact call: succeeds with stop -> commits valid_v2_compact!
            return {
                "model": payload["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"cheatsheet": valid_v2_compact}, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 240, "completion_tokens": 100, "total_tokens": 340},
            }
        # Step 3 initial & retry calls: BOTH finish_reason="length" -> MUST preserve valid_v2_compact unchanged!
        return {
            "model": payload["model"],
            "choices": [{"finish_reason": "length", "message": {"content": json.dumps({"cheatsheet": truncated_bad}, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 250, "completion_tokens": 4096, "total_tokens": 4346},
        }

    main_client = RSkillLLMClient(model="magpie-flash", cache_path=tmp_path / "main.sqlite", transport=main_transport)
    cur_client = RSkillLLMClient(
        model="magpie-flash-long",
        cache_path=tmp_path / "cur.sqlite",
        max_tokens=4096,
        max_live_calls=5,
        transport=curator_transport,
    )
    agent = DynamicCheatsheetAgent(main_client, curator_llm=cur_client, curator_max_tokens=4096, max_cheatsheet_chars=None)

    mem = MemoryState()
    # Step 1: clean commit
    p0 = agent.predict(tr_cases[0], mem)
    assert p0.ok and p0.meta["finish_reason"] == "stop"
    agent.update(mem, tr_cases[0], p0, golds[tr_cases[0].case_id])
    assert "第一版有效临床速查手册" in agent.cheatsheet
    assert agent._update_count == 1 and agent._curator_retry_calls == 0

    # Step 2: initial truncates -> compacting retry succeeds -> commits valid_v2_compact
    p1 = agent.predict(tr_cases[1], mem)
    agent.update(mem, tr_cases[1], p1, golds[tr_cases[1].case_id])
    assert len(cur_calls) == 3
    assert "2,200 字以内" in cur_calls[2]["user_txt"]
    assert "精简压缩版第二版手册" in agent.cheatsheet
    assert "被截断的坏版本" not in agent.cheatsheet
    assert agent._update_count == 2
    assert agent._curator_retry_calls == 1 and agent._curator_retry_successes == 1

    # Step 3: both initial and retry truncate -> MUST preserve valid_v2_compact unchanged!
    p2 = agent.predict(tr_cases[2], mem)
    agent.update(mem, tr_cases[2], p2, golds[tr_cases[2].case_id])
    assert len(cur_calls) == 5
    assert "精简压缩版第二版手册" in agent.cheatsheet
    assert "被截断的坏版本" not in agent.cheatsheet
    assert agent._update_count == 2
    assert agent._curator_rejected_truncated == 1
    assert cur_client.ledger.summary()["totals"]["truncated_calls"] == 3

    # Step 4: exceeds max_live_calls=5 circuit breaker -> raises BudgetExceededError
    p3 = agent.predict(tr_cases[3], mem)
    with pytest.raises(BudgetExceededError):
        agent.update(mem, tr_cases[3], p3, golds[tr_cases[3].case_id])

    main_client.close()
    cur_client.close()


def test_b1_expel_ablation_modes_isolation_and_counterfactual_blindness(tmp_path: Path):
    """B1: ExpeL step=k snapshot reloaded into full / insights_only / retrieval_only must strictly
    isolate prompt components and remain counterfactually blind to val gold labels."""
    tr_cases, va_cases, golds = _make_single_doctor_cases()
    engine = OnlineEngine(fsync=False)

    with pytest.raises(ValueError):
        ExpeLAgent(MockRSkillLLM(handler=_smart_mock_handler), ablation_mode="bad_mode")

    # Train base ExpeL and save snapshot
    mem_tr = MemoryState()
    base_agent = ExpeLAgent(MockRSkillLLM(handler=_smart_mock_handler), compare_success_every=2)
    engine.run(tr_cases, GoldStore(golds), base_agent, mem_tr, tmp_path / "expel_tr.jsonl", update=True, resume=False)
    assert len(base_agent.insights) >= 1 and len(base_agent.all_cases) == len(tr_cases)
    snap_path = tmp_path / "expel_step6.json"
    base_agent.save_snapshot(snap_path, step=len(tr_cases))

    def _run_mode(amode: str, eval_golds: dict[str, CaseGold], tag: str):
        captured: list[str] = []

        def capturing_handler(messages, task, sample_id):
            captured.append(messages[-1]["content"])
            return _smart_mock_handler(messages, task, sample_id)

        ag = ExpeLAgent(MockRSkillLLM(handler=capturing_handler), ablation_mode=amode)
        ag.load_snapshot_file(snap_path)
        ag.set_eval_mode(True)
        pf = tmp_path / f"{amode}_{tag}.jsonl"
        preds, _ = engine.run(va_cases, GoldStore(eval_golds), ag, mem_tr, pf, update=False, resume=False)
        return ag, preds, captured, pf.read_bytes()

    ag_full, p_full, cap_full, _ = _run_mode("full", golds, "orig")
    ag_ins, p_ins, cap_ins, raw_ins_orig = _run_mode("insights_only", golds, "orig")
    ag_ret, p_ret, cap_ret, raw_ret_orig = _run_mode("retrieval_only", golds, "orig")

    assert ag_full.name == "expel"
    assert ag_ins.name == "expel_insights_only"
    assert ag_ret.name == "expel_retrieval_only"

    insight_texts = [it["text"] for it in base_agent.insights]
    train_snippets = [c.text[:14] for c in tr_cases]

    # 1. insights_only: MUST include insights, MUST NOT include ANY training case text or demo markers
    for prompt in cap_ins:
        assert "【已总结的临床开方经验（Insights）】" in prompt
        assert any(itxt in prompt for itxt in insight_texts)
        assert "[成功参考病例" not in prompt
        for sn in train_snippets:
            assert sn not in prompt
    for c in va_cases:
        assert p_ins[c.case_id].ok
        assert p_ins[c.case_id].meta["ablation_mode"] == "insights_only"
        assert p_ins[c.case_id].meta["neighbor_ids"] == []
        assert p_ins[c.case_id].meta["n_insights"] == len(base_agent.insights)

    # 2. retrieval_only: MUST include retrieved demos, MUST NOT include ANY insight text or insight header
    for prompt in cap_ret:
        assert "[成功参考病例1" in prompt
        assert any(sn in prompt for sn in train_snippets)
        assert "【已总结的临床开方经验" not in prompt
        for itxt in insight_texts:
            assert itxt not in prompt
    for c in va_cases:
        assert p_ret[c.case_id].ok
        assert p_ret[c.case_id].meta["ablation_mode"] == "retrieval_only"
        assert p_ret[c.case_id].meta["n_insights"] == 0
        assert len(p_ret[c.case_id].meta["neighbor_ids"]) >= 1
        assert p_ret[c.case_id].meta["neighbor_ids"] == p_full[c.case_id].meta["neighbor_ids"]

    # 3. full: MUST include BOTH insights and retrieved demos
    for prompt in cap_full:
        assert "【已总结的临床开方经验（Insights）】" in prompt
        assert "[成功参考病例1" in prompt

    # 4. Counterfactual val gold mutation MUST yield byte-for-byte identical prompts & predictions
    mut_val_golds = dict(golds)
    for c in va_cases:
        mut_val_golds[c.case_id] = CaseGold(
            case_id=c.case_id,
            herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            raw_herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            syndrome=("篡改验证证候",),
            treatment=("篡改验证治法",),
            formula=("篡改验证方剂",),
        )
    _, _, cap_ins_mut, raw_ins_mut = _run_mode("insights_only", mut_val_golds, "mut")
    _, _, cap_ret_mut, raw_ret_mut = _run_mode("retrieval_only", mut_val_golds, "mut")
    assert cap_ins == cap_ins_mut and raw_ins_orig == raw_ins_mut
    assert cap_ret == cap_ret_mut and raw_ret_orig == raw_ret_mut


def test_b2_reasoning_bank_ablation_items_plus_source_and_zero_rationale_leak(tmp_path: Path):
    """B2: ReasoningBank items_plus_source attaches exact source (x, y) alongside each retrieved
    distilled item, NEVER leaks hidden syndrome/treatment/formula/disease, and is val-gold-blind."""
    tr_cases, va_cases, base_golds = _make_single_doctor_cases()
    engine = OnlineEngine(fsync=False)

    with pytest.raises(ValueError):
        ReasoningBankAgent(MockRSkillLLM(handler=_smart_mock_handler), ablation_mode="bad_mode")

    # Inject unique secret markers into every train case's hidden rationale fields
    secret_golds: dict[str, CaseGold] = {}
    for cid, g in base_golds.items():
        secret_golds[cid] = CaseGold(
            case_id=g.case_id,
            herbs=g.herbs,
            raw_herbs=g.raw_herbs,
            disease=(f"SECRET_DIS_{cid}",),
            syndrome=(f"SECRET_SYN_{cid}",),
            treatment=(f"SECRET_TRT_{cid}",),
            formula=(f"SECRET_FRM_{cid}",),
        )

    mem_tr = MemoryState()
    emb = TfidfSVDEmbedder(n_components=16)
    base_rb = ReasoningBankAgent(MockRSkillLLM(handler=_smart_mock_handler), embedder=emb, k_mem=3)
    engine.run(tr_cases, GoldStore(secret_golds), base_rb, mem_tr, tmp_path / "rb_tr.jsonl", update=True, resume=False)
    assert len(base_rb.items) == len(tr_cases)
    assert all("source_case_id" in it and it["source_case_id"] for it in base_rb.items)

    snap_path = tmp_path / "rb_step6.json"
    base_rb.save_snapshot(snap_path, step=len(tr_cases))

    # Build both a standard eval memory (include_rationale=False) AND an adversarial memory (include_rationale=True)
    # to prove ReasoningBankAgent NEVER renders hidden rationale fields even if present on MemoryRecord!
    mem_eval_clean = MemoryState()
    mem_eval_adv = MemoryState()
    for c in tr_cases:
        mem_eval_clean.add(c, secret_golds[c.case_id], include_rationale=False)
        mem_eval_adv.add(c, secret_golds[c.case_id], include_rationale=True)

    def _run_rb_mode(amode: str, eval_mem: MemoryState, eval_golds: dict[str, CaseGold], tag: str):
        captured: list[str] = []

        def capturing_handler(messages, task, sample_id):
            captured.append(messages[-1]["content"])
            return _smart_mock_handler(messages, task, sample_id)

        ag = ReasoningBankAgent(
            MockRSkillLLM(handler=capturing_handler),
            embedder=TfidfSVDEmbedder(n_components=16),
            k_mem=3,
            ablation_mode=amode,
        )
        ag.load_snapshot_file(snap_path)
        ag.set_eval_mode(True)
        pf = tmp_path / f"rb_{amode}_{tag}.jsonl"
        preds, _ = engine.run(va_cases, GoldStore(eval_golds), ag, eval_mem, pf, update=False, resume=False)
        return ag, preds, captured, pf.read_bytes()

    ag_only, p_only, cap_only, _ = _run_rb_mode("items_only", mem_eval_clean, secret_golds, "orig")
    ag_src, p_src, cap_src, raw_src_orig = _run_rb_mode("items_plus_source", mem_eval_clean, secret_golds, "orig")
    _, _, cap_src_adv, raw_src_adv = _run_rb_mode("items_plus_source", mem_eval_adv, secret_golds, "adv")

    assert ag_only.name == "reasoning_bank"
    assert ag_src.name == "reasoning_bank_items_plus_source"

    tr_by_id = {c.case_id: c for c in tr_cases}
    item_by_id = {it["id"]: it for it in base_rb.items}

    # 1. items_only: NO source case block attached
    for prompt in cap_only:
        assert "[来源训练病例]" not in prompt

    # 2. items_plus_source: EXACT same retrieved items + exact source (x, y) attached + ZERO hidden rationale leakage
    for idx, c in enumerate(va_cases):
        pr_o = p_only[c.case_id]
        pr_s = p_src[c.case_id]
        assert pr_s.ok
        assert pr_s.meta["retrieved_item_ids"] == pr_o.meta["retrieved_item_ids"]
        assert pr_s.meta["ablation_mode"] == "items_plus_source"
        assert pr_s.meta["source_attached_count"] == len(pr_s.meta["retrieved_item_ids"])
        expected_src_ids = [item_by_id[mid]["source_case_id"] for mid in pr_s.meta["retrieved_item_ids"]]
        assert pr_s.meta["source_case_ids"] == expected_src_ids

        prompt = cap_src[idx]
        assert "[来源训练病例]" in prompt
        for scid in expected_src_ids:
            assert tr_by_id[scid].text[:18] in prompt
            assert "、".join(secret_golds[scid].herbs) in prompt
        for secret_prefix in ("SECRET_DIS_", "SECRET_SYN_", "SECRET_TRT_", "SECRET_FRM_"):
            assert secret_prefix not in prompt
            assert secret_prefix not in cap_src_adv[idx]

    # Even with adversarial include_rationale=True MemoryState, prompts & predictions MUST remain identical
    assert cap_src == cap_src_adv and raw_src_orig == raw_src_adv

    # 3. Counterfactual val gold mutation MUST yield byte-for-byte identical prompts & predictions
    mut_val_golds = dict(secret_golds)
    for c in va_cases:
        mut_val_golds[c.case_id] = CaseGold(
            case_id=c.case_id,
            herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            raw_herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            syndrome=("篡改验证证候",),
            treatment=("篡改验证治法",),
            formula=("篡改验证方剂",),
        )
    _, _, cap_src_mut, raw_src_mut = _run_rb_mode("items_plus_source", mem_eval_clean, mut_val_golds, "mut")
    assert cap_src == cap_src_mut and raw_src_orig == raw_src_mut


def test_stage7_casebook_prompt_zero_rationale_leak_and_counterfactual_blindness(tmp_path: Path):
    """Stage 7: CasebookBaseline must inject ALL m prototype (x, y) cases in deterministic order
    WITHOUT retrieval, leak 0 hidden rationales even on adversarial MemoryState, record exact
    memory_tokens / usage / finish_reason, and stay byte-for-byte invariant to val gold mutation."""
    tr_cases, va_cases, base_golds = _make_single_doctor_cases()
    engine = OnlineEngine(fsync=False)

    # Inject unique secret markers into every train case's hidden rationale fields
    secret_golds: dict[str, CaseGold] = {}
    for cid, g in base_golds.items():
        secret_golds[cid] = CaseGold(
            case_id=g.case_id,
            herbs=g.herbs,
            raw_herbs=g.raw_herbs,
            disease=(f"SECRET_DIS_{cid}",),
            syndrome=(f"SECRET_SYN_{cid}",),
            treatment=(f"SECRET_TRT_{cid}",),
            formula=(f"SECRET_FRM_{cid}",),
        )

    m = 3
    proto_cases = select_kmeans_prototype_cases(tr_cases, m)
    proto_ids = [c.case_id for c in proto_cases]
    outside_ids = [c.case_id for c in tr_cases if c.case_id not in set(proto_ids)]
    assert len(proto_cases) == m and len(outside_ids) == len(tr_cases) - m

    # Build restricted clean memory AND full adversarial memory (containing ALL 6 train cases + rationales!)
    mem_proto_clean = MemoryState()
    for c in proto_cases:
        mem_proto_clean.add(c, secret_golds[c.case_id], include_rationale=False)

    mem_full_adv = MemoryState()
    for c in tr_cases:
        mem_full_adv.add(c, secret_golds[c.case_id], include_rationale=True)

    expected_mem_tok = memory_records_tokens(mem_proto_clean.records(), clipped=False)

    def _run_cb(eval_mem: MemoryState, eval_golds: dict[str, CaseGold], tag: str):
        captured: list[str] = []

        def transport(payload, api_key):
            captured.append(payload["messages"][-1]["content"])
            content = json.dumps(
                {
                    "syndrome": ["风寒袭肺证"],
                    "treatment": ["疏风通窍"],
                    "formula": ["苍耳子散"],
                    "herbs": ["柴胡", "黄芩", "甘草", "辛夷", "苍耳子", "防风"],
                },
                ensure_ascii=False,
            )
            return {
                "model": payload["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 321, "completion_tokens": 64, "total_tokens": 385},
            }

        client = RSkillLLMClient(model="ds-s7", cache_path=tmp_path / f"cb_{tag}.sqlite", transport=transport)
        agent = CasebookBaseline(client, pool_case_ids=proto_ids, task_name=f"casebook_{m}")
        pf = tmp_path / f"cb_{tag}.jsonl"
        preds, _ = engine.run(va_cases, GoldStore(eval_golds), agent, eval_mem, pf, update=False, resume=False)
        client.close()
        return preds, captured, pf.read_bytes()

    p_clean, cap_clean, raw_clean = _run_cb(mem_proto_clean, secret_golds, "clean")
    p_adv, cap_adv, raw_adv = _run_cb(mem_full_adv, secret_golds, "adv")

    # Even when passed the full adversarial MemoryState, CasebookBaseline MUST read ONLY proto_ids & 0 rationales
    assert cap_clean == cap_adv and raw_clean == raw_adv

    for idx, c in enumerate(va_cases):
        prompt = cap_clean[idx]
        # All m prototype cases must appear in exact deterministic order with their herbs
        positions = []
        for k_idx, pc in enumerate(proto_cases, 1):
            marker = f"[原型病例{k_idx}]"
            assert marker in prompt
            positions.append(prompt.index(marker))
            assert pc.text in prompt
            assert "、".join(secret_golds[pc.case_id].herbs) in prompt
        assert positions == sorted(positions)
        # Outside cases must NOT appear in prompt
        for oc in tr_cases:
            if oc.case_id not in set(proto_ids):
                assert oc.text not in prompt
        # 0 hidden rationale leakage
        for secret_prefix in ("SECRET_DIS_", "SECRET_SYN_", "SECRET_TRT_", "SECRET_FRM_"):
            assert secret_prefix not in prompt
        # Meta accounting
        pr = p_clean[c.case_id]
        assert pr.ok
        assert pr.meta["pool_size"] == m
        assert pr.meta["pool_case_ids"] == proto_ids
        assert pr.meta["memory_tokens"] == expected_mem_tok
        assert pr.meta["prompt_tokens"] == 321
        assert pr.meta["completion_tokens"] == 64
        assert pr.meta["finish_reason"] == "stop"

    # Counterfactual val gold mutation MUST yield byte-for-byte identical prompts & predictions
    mut_val_golds = dict(secret_golds)
    for c in va_cases:
        mut_val_golds[c.case_id] = CaseGold(
            case_id=c.case_id,
            herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            raw_herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            syndrome=("篡改验证证候",),
            treatment=("篡改验证治法",),
            formula=("篡改验证方剂",),
        )
    _, cap_mut, raw_mut = _run_cb(mem_proto_clean, mut_val_golds, "mut")
    assert cap_clean == cap_mut and raw_clean == raw_mut


def test_stage7_case_rag_pool_strict_pool_isolation_format_and_blindness(tmp_path: Path):
    """Stage 7: CaseRAGPoolBaseline must strictly restrict retrieval to the m-case prototype pool
    (even when near-identical outside decoy cases exist in MemoryState), match CaseRAGBaseline prompt
    format with 0 rationale leakage, and stay byte-for-byte invariant to val gold mutation."""
    tr_cases, va_cases, base_golds = _make_single_doctor_cases()
    engine = OnlineEngine(fsync=False)

    # Add an adversarial outside decoy case whose text is nearly identical to va_cases[0]
    decoy_txt = va_cases[0].text + " 伴轻微咽干。"
    decoy_case = CaseInput("tr_decoy_outside", decoy_txt, text_key(decoy_txt), "train", "doc_A", "pg_decoy")
    all_tr = list(tr_cases) + [decoy_case]
    secret_golds: dict[str, CaseGold] = {
        cid: CaseGold(
            case_id=g.case_id,
            herbs=g.herbs,
            raw_herbs=g.raw_herbs,
            disease=(f"SECRET_DIS_{cid}",),
            syndrome=(f"SECRET_SYN_{cid}",),
            treatment=(f"SECRET_TRT_{cid}",),
            formula=(f"SECRET_FRM_{cid}",),
        )
        for cid, g in base_golds.items()
    }
    secret_golds["tr_decoy_outside"] = CaseGold(
        case_id="tr_decoy_outside",
        herbs=("诱饵药甲", "诱饵药乙", "诱饵药丙"),
        raw_herbs=("诱饵药甲", "诱饵药乙", "诱饵药丙"),
        disease=("SECRET_DIS_DECOY",),
        syndrome=("SECRET_SYN_DECOY",),
        treatment=("SECRET_TRT_DECOY",),
        formula=("SECRET_FRM_DECOY",),
    )

    proto_cases = select_kmeans_prototype_cases(tr_cases, 3)
    proto_ids = [c.case_id for c in proto_cases]
    proto_id_set = set(proto_ids)
    assert "tr_decoy_outside" not in proto_id_set

    # Full memory contains the near-identical decoy + adversarial rationales
    mem_full_with_decoy = MemoryState()
    for c in all_tr:
        mem_full_with_decoy.add(c, secret_golds[c.case_id], include_rationale=True)

    # Pure restricted memory contains ONLY proto_cases (no rationales)
    mem_proto_only = MemoryState()
    for c in proto_cases:
        mem_proto_only.add(c, secret_golds[c.case_id], include_rationale=False)

    def _run_pool(eval_mem: MemoryState, eval_golds: dict[str, CaseGold], tag: str):
        captured: list[str] = []

        def capturing_handler(messages, task, sample_id):
            captured.append(messages[-1]["content"])
            return _smart_mock_handler(messages, task, sample_id)

        ag = CaseRAGPoolBaseline(
            MockRSkillLLM(handler=capturing_handler),
            k=2,
            pool_case_ids=proto_ids,
            task_name="case_rag_k5_pool_3",
        )
        pf = tmp_path / f"pool_{tag}.jsonl"
        preds, _ = engine.run(va_cases, GoldStore(eval_golds), ag, eval_mem, pf, update=False, resume=False)
        return preds, captured, pf.read_bytes()

    p_full, cap_full, raw_full = _run_pool(mem_full_with_decoy, secret_golds, "full_decoy")
    p_only, cap_only, raw_only = _run_pool(mem_proto_only, secret_golds, "proto_only")

    # Retrieval over full memory with decoy MUST produce byte-for-byte identical prompts & outputs
    # to retrieval over the pure m-case prototype memory!
    assert cap_full == cap_only and raw_full == raw_only

    # Verify prompt format matches CaseRAGBaseline identically when given the same proto_only memory
    cap_std: list[str] = []
    std_rag = CaseRAGBaseline(
        MockRSkillLLM(handler=lambda m, t, s: (cap_std.append(m[-1]["content"]) or _smart_mock_handler(m, t, s))),
        k=2,
        include_doctor_profile=False,
        task_name="case_rag_std",
    )
    engine.run(va_cases, GoldStore(secret_golds), std_rag, mem_proto_only, tmp_path / "std_rag.jsonl", update=False, resume=False)
    assert cap_only == cap_std

    for idx, c in enumerate(va_cases):
        pr = p_full[c.case_id]
        assert pr.ok
        assert pr.meta["pool_size"] == 3
        assert pr.meta["pool_case_ids"] == proto_ids
        assert len(pr.meta["neighbor_ids"]) == 2
        assert set(pr.meta["neighbor_ids"]).issubset(proto_id_set)
        assert "tr_decoy_outside" not in pr.meta["neighbor_ids"]
        assert "诱饵药甲" not in cap_full[idx]
        for secret_prefix in ("SECRET_DIS_", "SECRET_SYN_", "SECRET_TRT_", "SECRET_FRM_"):
            assert secret_prefix not in cap_full[idx]

    # Counterfactual val gold mutation -> byte-for-byte identical
    mut_val_golds = dict(secret_golds)
    for c in va_cases:
        mut_val_golds[c.case_id] = CaseGold(
            case_id=c.case_id,
            herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            raw_herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            syndrome=("篡改验证证候",),
            treatment=("篡改验证治法",),
            formula=("篡改验证方剂",),
        )
    _, cap_mut, raw_mut = _run_pool(mem_proto_only, mut_val_golds, "mut")
    assert cap_only == cap_mut and raw_only == raw_mut


def test_stage7_kmeans_prototypes_match_a2_deterministically():
    """Shared `select_kmeans_prototypes` must be deterministic and 100% identical to P2-A2."""
    tr_cases, _, _ = _make_single_doctor_cases()
    idx1 = select_kmeans_prototypes(tr_cases, 3)
    idx2 = select_kmeans_prototypes(tr_cases, 3)
    assert idx1 == idx2 == sorted(idx1)
    assert len(idx1) == 3

    # Verify scripts/run_p2_zero_api_diagnostics.py delegates to the exact same selector
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "p2_diag_mod", ROOT / "scripts" / "run_p2_zero_api_diagnostics.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._select_kmeans_prototypes(tr_cases, 3) == idx1

    # Verify stage ordering in scripts/run_p1_experiment.py puts Stage 7 -> Stage 8 -> Stage 9 in order
    spec_p1 = importlib.util.spec_from_file_location(
        "p1_exp_mod", ROOT / "scripts" / "run_p1_experiment.py"
    )
    assert spec_p1 is not None and spec_p1.loader is not None
    mod_p1 = importlib.util.module_from_spec(spec_p1)
    spec_p1.loader.exec_module(mod_p1)
    stage_names = [s[0] for s in mod_p1.RESUME_PRIORITY_STAGES]
    assert stage_names[-4:] == [
        "stage6_b1_b2_ablations",
        "stage7_low_budget_llm",
        "stage8_train_d0_drafts",
        "stage9_diffskill_smoke",
    ]
    assert mod_p1.STAGE7_ARMS == (
        "casebook_10",
        "casebook_25",
        "casebook_50",
        "case_rag_k5_pool_10",
        "case_rag_k5_pool_25",
        "case_rag_k5_pool_50",
    )


