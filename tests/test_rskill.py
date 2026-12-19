"""Comprehensive offline unit & anti-leakage tests for `src/rskill/`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import (
    CaseRAGBaseline,
    GlobalFrequentBaseline,
    KNNVotingBaseline,
    ZeroShotLLMBaseline,
    build_doctor_herb_profile,
)
from rskill.data import (
    HerbNormalizer,
    apply_saved_splits,
    assert_split_isolation,
    build_group_splits,
    filter_ptm_unique,
    save_splits,
    text_key,
)
from rskill.engine import OnlineEngine
from rskill.llm import APIKeyPool, BudgetExceededError, CostLedger, MockRSkillLLM, RSkillLLMClient
from rskill.metrics import (
    LLMRationaleJudge,
    case_level_correlation,
    compute_core_herbs,
    evaluate_predictions,
    f1_at_k,
    jaccard,
    ndcg_at_k,
    noncore_metrics_at_k,
    normalized_exact_match,
    paired_win_tie_loss,
    precision_at_k,
    recall_at_k,
)
from rskill.schema import CaseGold, CaseInput, GoldStore, MemoryState
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni


def _make_synthetic_dataset() -> tuple[list[CaseInput], dict[str, CaseGold]]:
    raw = [
        ("c01", "主诉:咳嗽痰白畏寒3天。现病史:患者恶寒无汗，苔薄白，脉浮紧。", "d1", "pg1",
         ("麻黄", "桂枝", "杏仁", "甘草", "半夏"), ("风寒束肺证",), ("辛温解表", "宣肺止咳"), ("麻黄汤",)),
        ("c02", "主诉:咳嗽黄痰咽痛2天。现病史:患者发热口渴，舌红苔黄，脉浮数。", "d1", "pg2",
         ("银花", "连翘", "黄芩", "杏仁", "甘草"), ("风热犯肺证",), ("疏风清热", "宣肺止咳"), ("银翘散",)),
        ("c03", "主诉:失眠多梦健忘1月。现病史:患者心悸乏力，面色萎黄，舌淡苔白，脉细弱。", "d2", "pg3",
         ("黄芪", "党参", "白术", "茯苓", "当归", "酸枣仁"), ("心脾两虚证",), ("补益心脾", "养血安神"), ("归脾汤",)),
        ("c04", "主诉:胁痛口苦烦躁2周。现病史:患者抑郁善太息，纳差腹胀，舌淡红苔薄白，脉弦。", "d2", "pg4",
         ("柴胡", "白芍", "当归", "白术", "茯苓", "甘草"), ("肝郁脾虚证",), ("疏肝健脾",), ("逍遥散",)),
        ("c05", "主诉:腰膝酸软潮热盗汗3月。现病史:患者耳鸣口干，舌红少苔，脉细数。", "d1", "pg5",
         ("熟地黄", "山茱萸", "山药", "泽泻", "牡丹皮", "茯苓"), ("肝肾阴虚证",), ("滋补肝肾",), ("六味地黄丸",)),
        ("c06", "主诉:胃脘胀痛嗳气反酸1月。现病史:患者食后加重，舌苔白腻，脉弦滑。", "d2", "pg6",
         ("柴胡", "枳壳", "陈皮", "半夏", "茯苓", "甘草"), ("肝胃不和证",), ("疏肝和胃", "理气降逆"), ("柴胡疏肝散",)),
        ("c07", "主诉:咳嗽痰多胸闷气短1周。现病史:患者痰白黏腻，纳呆便溏，苔白腻，脉滑。", "d1", "pg7",
         ("半夏", "陈皮", "茯苓", "甘草", "白术", "杏仁"), ("痰湿蕴肺证",), ("燥湿化痰", "理气止咳"), ("二陈汤",)),
        ("c08", "主诉:头晕目眩面红急躁2周。现病史:患者口苦咽干，失眠多梦，舌红苔黄，脉弦数。", "d2", "pg8",
         ("天麻", "钩藤", "石决明", "黄芩", "栀子", "牛膝"), ("肝阳上亢证",), ("平肝潜阳", "清热活血"), ("天麻钩藤饮",)),
    ]
    cases, golds = [], {}
    for cid, txt, doc, pg, herbs, syn, trt, frm in raw:
        cases.append(CaseInput(cid, txt, text_key(txt), "train", doc, pg))
        golds[cid] = CaseGold(cid, herbs, herbs, ("内科病",), syn, trt, frm)
    return cases, golds


def test_case_input_forbids_label_metadata():
    with pytest.raises(ValueError, match="forbidden label keys"):
        CaseInput("c1", "咳嗽", text_key("咳嗽"), "val", metadata={"herbs": ["甘草"]})
    with pytest.raises(ValueError, match="forbidden label keys"):
        CaseInput("c2", "咳嗽", text_key("咳嗽"), "val", metadata={"syndrome": ["肺热证"]})


def test_memory_state_rejects_non_train_and_isolates_eval():
    cases, golds = _make_synthetic_dataset()
    mem = MemoryState()
    mem.add(cases[0], golds[cases[0].case_id])
    val_case = CaseInput("v1", "头晕乏力", text_key("头晕乏力"), "val", "d1", "pg_v1")
    val_gold = CaseGold("v1", ("黄芪", "当归"))
    with pytest.raises(ValueError, match="ONLY train"):
        mem.add(val_case, val_gold)
    # Disjointness catches matching text_key
    twin_val = CaseInput("v_twin", cases[0].text, cases[0].text_key, "val", "d1", "pg_t")
    with pytest.raises(ValueError, match="overlaps training memory"):
        mem.assert_disjoint_from([twin_val])


def test_group_split_isolates_twins_and_patients(tmp_path):
    # Create connected clusters:
    # - c0 & c1 share exact text_key (twins)
    # - c1 & c2 share patient_group_id (paraphrased revisit) -> transitive cluster {c0, c1, c2}!
    # - c3 & c4 share patient_group_id
    base_cases = []
    txt_twin = "主诉:失眠3月。现病史:入睡困难，多梦易醒，舌红苔薄黄，脉弦细。"
    base_cases.append(CaseInput("c0", txt_twin, text_key(txt_twin), "train", "d1", "pgA"))
    base_cases.append(CaseInput("c1", txt_twin, text_key(txt_twin), "train", "d1", "pgB"))
    txt_revisit = "主诉:失眠复诊。现病史:服药后睡眠稍好，仍多梦，舌红苔薄，脉细。"
    base_cases.append(CaseInput("c2", txt_revisit, text_key(txt_revisit), "train", "d1", "pgB"))
    for i in range(3, 30):
        t = f"主诉:症状编号{i}号。现病史:临床表现描述第{i}例，舌淡苔白，脉细弱。"
        pg = "pg_pair" if i in (3, 4) else f"pg_{i}"
        doc = "d1" if i % 2 == 0 else "d2"
        base_cases.append(CaseInput(f"c{i:02d}", t, text_key(t), "train", doc, pg))

    splits = build_group_splits(base_cases, val_frac=0.2, test_frac=0.2, seed=42, stratify_by_doctor=True)
    assert_split_isolation(splits)

    loc = {c.case_id: sp for sp, items in splits.items() for c in items}
    # Transitive twin+patient cluster {c0, c1, c2} must be in the exact same split
    assert loc["c0"] == loc["c1"] == loc["c2"]
    # Patient cluster {c3, c4} must be in the exact same split
    assert loc["c03"] == loc["c04"]
    assert sum(len(v) for v in splits.values()) == len(base_cases)

    # Save & reload manifest equivalence
    manifest = tmp_path / "splits.json"
    save_splits(splits, manifest, meta={"seed": 42})
    reloaded = apply_saved_splits(base_cases, manifest)
    assert {sp: [c.case_id for c in items] for sp, items in reloaded.items()} == {
        sp: [c.case_id for c in items] for sp, items in splits.items()
    }


def test_counterfactual_gold_mutation_frozen_eval(tmp_path):
    """Mutating ALL eval gold labels must yield byte-for-byte identical persisted predictions."""
    cases, golds = _make_synthetic_dataset()
    train_cases = cases[:5]
    eval_cases = [
        CaseInput(c.case_id, c.text, c.text_key, "val", c.doctor_id, c.patient_group_id)
        for c in cases[5:]
    ]
    mem = MemoryState()
    for c in train_cases:
        mem.add(c, golds[c.case_id], include_rationale=True)

    # Original vs counterfactually mutated eval golds
    mutated_golds = dict(golds)
    for c in eval_cases:
        mutated_golds[c.case_id] = CaseGold(
            case_id=c.case_id,
            herbs=("附子", "干姜", "肉桂", "细辛", "乌头"),
            syndrome=("完全篡改的假证候",),
            treatment=("完全篡改的假治法",),
            formula=("完全篡改的假方剂",),
        )

    engine = OnlineEngine(fsync=False)
    for agent_factory in (
        lambda: GlobalFrequentBaseline(top_k=5),
        lambda: KNNVotingBaseline(k=3, top_k=5),
        lambda: ZeroShotLLMBaseline(MockRSkillLLM()),
        lambda: CaseRAGBaseline(MockRSkillLLM(), k=3),
    ):
        p1 = tmp_path / f"{agent_factory().name}_orig.jsonl"
        p2 = tmp_path / f"{agent_factory().name}_mut.jsonl"
        engine.run(eval_cases, GoldStore(golds), agent_factory(), mem, p1, update=False, resume=False)
        engine.run(eval_cases, GoldStore(mutated_golds), agent_factory(), mem, p2, update=False, resume=False)
        assert p1.read_bytes() == p2.read_bytes()


def test_counterfactual_gold_mutation_online_streaming_and_persist_before_reveal(tmp_path):
    """In online streaming, mutating step t and future steps >t must NOT alter predictions at <=t."""
    cases, golds = _make_synthetic_dataset()
    t = 4  # step index 4 (5th case)

    mutated_golds = dict(golds)
    for c in cases[t:]:
        mutated_golds[c.case_id] = CaseGold(
            case_id=c.case_id,
            herbs=("人参", "附子", "麝香", "牛黄", "羚羊角"),
            syndrome=("未来篡改证候",),
            treatment=("未来篡改治法",),
            formula=("未来篡改方剂",),
        )

    # Custom GoldStore verifying prediction is ALREADY persisted on disk before reveal() runs
    class CheckingGoldStore(GoldStore):
        def __init__(self, g, pred_file: Path):
            super().__init__(g)
            self._pred_file = pred_file

        def reveal(self, case_id: str, *, require_persisted_file: Path | None = None) -> CaseGold:
            assert self._pred_file.exists()
            lines = [json.loads(ln)["case_id"] for ln in self._pred_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert case_id in lines, f"Gold revealed BEFORE prediction persisted for {case_id}!"
            return super().reveal(case_id, require_persisted_file=require_persisted_file)

    engine = OnlineEngine(fsync=False)
    f_orig = tmp_path / "online_orig.jsonl"
    f_mut = tmp_path / "online_mut.jsonl"

    engine.run(cases, CheckingGoldStore(golds, f_orig), KNNVotingBaseline(k=3, top_k=5), MemoryState(), f_orig, update=True, resume=False)
    engine.run(cases, CheckingGoldStore(mutated_golds, f_mut), KNNVotingBaseline(k=3, top_k=5), MemoryState(), f_mut, update=True, resume=False)

    orig_lines = f_orig.read_text(encoding="utf-8").splitlines()
    mut_lines = f_mut.read_text(encoding="utf-8").splitlines()
    # Steps 0..t (inclusive!) must be byte-for-byte identical
    assert orig_lines[: t + 1] == mut_lines[: t + 1]


def test_case_rag_prompt_hides_rationale_of_neighbors():
    cases, golds = _make_synthetic_dataset()
    mem = MemoryState()
    for c in cases[:4]:
        # Even if memory holds rationales, CaseRAG MUST NOT leak them into LLM prompt
        mem.add(c, golds[c.case_id], include_rationale=True)
    mock_llm = MockRSkillLLM()
    rag = CaseRAGBaseline(mock_llm, k=3)
    q = CaseInput(cases[4].case_id, cases[4].text, cases[4].text_key, "val", cases[4].doctor_id, cases[4].patient_group_id)
    pred = rag.predict(q, mem)
    assert pred.ok
    prompt_text = "\n".join(m["content"] for m in mock_llm.calls[0]["messages"])
    for c in cases[:4]:
        for term in golds[c.case_id].syndrome + golds[c.case_id].treatment + golds[c.case_id].formula:
            assert term not in prompt_text, f"CaseRAG leaked hidden rationale term {term!r}!"


def test_crash_and_resume_equivalence(tmp_path):
    cases, golds = _make_synthetic_dataset()
    train_c = cases[:5]
    val_c = [CaseInput(c.case_id, c.text, c.text_key, "val", c.doctor_id, c.patient_group_id) for c in cases[5:]]
    mem = MemoryState()
    for c in train_c:
        mem.add(c, golds[c.case_id])

    engine = OnlineEngine(fsync=False)
    full_path = tmp_path / "full.jsonl"
    res_path = tmp_path / "resumed.jsonl"

    engine.run(val_c, GoldStore(golds), KNNVotingBaseline(k=3, top_k=5), mem, full_path, update=False, resume=False)
    # Run first 2 cases, then resume full list
    engine.run(val_c[:2], GoldStore(golds), KNNVotingBaseline(k=3, top_k=5), mem, res_path, update=False, resume=True)
    engine.run(val_c, GoldStore(golds), KNNVotingBaseline(k=3, top_k=5), mem, res_path, update=False, resume=True)
    assert full_path.read_bytes() == res_path.read_bytes()


def test_metrics_stats_judge_and_budget_guard(tmp_path):
    # Prescription metrics
    assert precision_at_k(["A", "B", "C", "D", "E"], ["A", "C", "F"], k=5) == pytest.approx(0.4)
    assert recall_at_k(["A", "B", "C", "D", "E"], ["A", "C", "F"], k=5) == pytest.approx(2 / 3)
    assert f1_at_k(["A", "B", "C", "D", "E"], ["A", "C", "F"], k=5) == pytest.approx(2 * 0.4 * (2 / 3) / (0.4 + 2 / 3))
    assert ndcg_at_k(["A", "B", "C"], ["A", "B", "C"], k=5) == pytest.approx(1.0)
    assert jaccard(["A", "B"], ["B", "C"]) == pytest.approx(1 / 3)

    # NormalizedExactMatch
    nem = normalized_exact_match(["肝郁脾虚", "痰湿内阻证"], ["肝郁脾虚证", "气滞血瘀证"], strip_syndrome_suffix=True)
    assert nem["any_hit"] == 1.0
    assert nem["exact_set"] == 0.0
    assert nem["f1"] == pytest.approx(0.5)

    # LLMRationaleJudge with MockRSkillLLM (exact match shortcuts with 0 LLM calls)
    ledger = CostLedger()
    mock = MockRSkillLLM(ledger=ledger)
    judge = LLMRationaleJudge(mock)
    r_exact = judge.judge("c1", "syndrome", ["肝郁脾虚证"], ["肝郁脾虚"])
    assert r_exact["equivalent"] is True and r_exact["shortcut"] is True
    assert ledger.total_calls() == 0
    r_llm = judge.judge("c2", "syndrome", ["肝气郁结证"], ["肝郁气滞证"])
    assert r_llm["ok"] is True and r_llm["equivalent"] is True and r_llm["shortcut"] is False
    assert ledger.total_calls() == 1

    # Cluster bootstrap + paired test + Holm-Bonferroni
    vals_a = {f"c{i}": 0.6 + 0.01 * (i % 3) for i in range(20)}
    vals_b = {f"c{i}": 0.2 + 0.01 * (i % 3) for i in range(20)}
    groups = {f"c{i}": f"g{i // 2}" for i in range(20)}
    ci = cluster_bootstrap_ci(vals_a, groups, n_boot=500, seed=42)
    assert ci["n_clusters"] == 10 and ci["ci95"][0] <= ci["mean"] <= ci["ci95"][1]
    pb = cluster_paired_bootstrap(vals_a, vals_b, groups, n_boot=500, seed=42)
    assert pb["diff"] == pytest.approx(0.4, abs=1e-6) and pb["p_value"] < 0.05
    adj = holm_bonferroni({"h1": 0.001, "h2": 0.02, "h3": 0.20})
    assert adj["h1"] == pytest.approx(0.003) and adj["h2"] == pytest.approx(0.04) and adj["h3"] == pytest.approx(0.20)

    # Hard budget cap + SQLite cache in RSkillLLMClient
    call_counter = {"n": 0}

    def fake_transport(payload):
        call_counter["n"] += 1
        return {
            "model": "fake-ds",
            "choices": [{"message": {"content": '{"syndrome": ["脾虚证"], "treatment": ["健脾"], "herbs": ["茯苓", "白术", "甘草", "陈皮", "党参"]}'}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        }

    client = RSkillLLMClient(
        cache_path=tmp_path / "cache.sqlite",
        max_live_calls=1,
        transport=fake_transport,
    )
    r1 = client.chat_json([{"role": "user", "content": "case 1"}], task="t", sample_key="s1")
    assert r1.ok and not r1.cached
    # Exact same request hits SQLite cache without consuming live budget
    r1_cached = client.chat_json([{"role": "user", "content": "case 1"}], task="t", sample_key="s1")
    assert r1_cached.ok and r1_cached.cached
    assert call_counter["n"] == 1
    # New request exceeds max_live_calls=1 and MUST raise BudgetExceededError BEFORE HTTP transport
    with pytest.raises(BudgetExceededError):
        client.chat_json([{"role": "user", "content": "case 2"}], task="t", sample_key="s2")
    assert call_counter["n"] == 1
    client.close()


def test_herb_normalizer_handles_sku_and_processing():
    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    assert norm.normalize("炙甘草") == "甘草"
    assert norm.normalize("龟甲胶[康源](88折)") == "龟甲胶"
    assert norm.normalize("黑顺片") == "附子"
    assert norm.normalize("茯苓15g") == "茯苓"
    assert norm.normalize_list(["生黄芪", "炙黄芪", "茯苓"]) == ["黄芪", "茯苓"]


def test_evaluate_predictions_end_to_end():
    cases, golds = _make_synthetic_dataset()
    mem = MemoryState()
    for c in cases[:5]:
        mem.add(c, golds[c.case_id])
    val_c = [CaseInput(c.case_id, c.text, c.text_key, "val", c.doctor_id, c.patient_group_id) for c in cases[5:]]
    agent = KNNVotingBaseline(k=3, top_k=5)
    preds = {c.case_id: agent.predict(c, mem) for c in val_c}
    res = evaluate_predictions(val_c, preds, golds, active_vocab_size=20, k=5, n_boot=200, seed=42)
    s = res["summary"]
    for key in ("p@5", "r@5", "f1@5", "ndcg@5", "herb_macro_recall@5", "cov@5"):
        assert key in s and 0.0 <= float(s[key]) <= 1.0


def test_multi_key_round_robin_and_failover(tmp_path):
    """Multi-key pool rotates round-robin and fails over away from rate-limited/failing keys."""
    used_keys: list[str] = []

    def transport_rr(payload, api_key):
        used_keys.append(api_key)
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": '{"herbs": ["甘草"]}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    client = RSkillLLMClient(
        model="m1",
        api_keys=["k_alpha", "k_beta", "k_gamma"],
        cache_path=tmp_path / "rr.sqlite",
        transport=transport_rr,
    )
    # Never expose plaintext keys in repr or stats
    assert "k_alpha" not in repr(client)
    assert "k_alpha" not in json.dumps(client.key_pool.stats())

    for i in range(6):
        r = client.chat_json([{"role": "user", "content": f"prompt {i}"}], sample_id="0")
        assert r.ok
    assert used_keys == ["k_alpha", "k_beta", "k_gamma", "k_alpha", "k_beta", "k_gamma"]
    assert client.key_pool.stats()["usage_by_slot"] == {"key_0": 2, "key_1": 2, "key_2": 2}
    client.close()

    # Failover test: k_bad always raises RuntimeError (429), client rotates to k_good
    seen_failover: list[str] = []

    def transport_failover(payload, api_key):
        seen_failover.append(api_key)
        if api_key == "k_bad":
            raise RuntimeError("429 Too Many Requests")
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": '{"herbs": ["茯苓"]}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    client2 = RSkillLLMClient(
        model="m1",
        api_keys=["k_bad", "k_good"],
        cache_path=tmp_path / "fo.sqlite",
        max_retries=2,
        rate_limit_cooldown=60.0,
        transport=transport_failover,
    )
    r1 = client2.chat_json([{"role": "user", "content": "case A"}], sample_id="0")
    assert r1.ok and r1.data == {"herbs": ["茯苓"]}
    # First attempt hit k_bad -> rotated immediately to k_good
    assert seen_failover == ["k_bad", "k_good"]
    # Subsequent call skips k_bad (in cooldown) and goes straight to k_good
    r2 = client2.chat_json([{"role": "user", "content": "case B"}], sample_id="0")
    assert r2.ok
    assert seen_failover == ["k_bad", "k_good", "k_good"]
    client2.close()


def test_cache_key_strictly_model_prompt_sample_id(tmp_path):
    """Cache key is strictly (model, prompt, sample_id): changing ANY of the three misses cache."""
    calls = {"n": 0}

    def transport(payload, api_key):
        calls["n"] += 1
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": f'{{"call_no": {calls["n"]}}}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    db = tmp_path / "cache_mps.sqlite"
    c_m1 = RSkillLLMClient(model="model-A", cache_path=db, transport=transport)
    c_m2 = RSkillLLMClient(model="model-B", cache_path=db, transport=transport)

    msg1 = [{"role": "user", "content": "患者头痛恶寒"}]
    msg2 = [{"role": "user", "content": "患者头痛恶寒发热"}]

    r_base = c_m1.chat_json(msg1, sample_id="s0")
    assert r_base.ok and not r_base.cached and calls["n"] == 1

    # Exact same (model, prompt, sample_id) -> cache HIT (even with different task name)
    r_hit = c_m1.chat_json(msg1, task="other_task", sample_id="s0")
    assert r_hit.cached and r_hit.data == r_base.data and calls["n"] == 1

    # Different sample_id -> cache MISS (supports multi-sample resampling)
    r_diff_sid = c_m1.chat_json(msg1, sample_id="s1")
    assert not r_diff_sid.cached and calls["n"] == 2

    # Different prompt -> cache MISS
    r_diff_prompt = c_m1.chat_json(msg2, sample_id="s0")
    assert not r_diff_prompt.cached and calls["n"] == 3

    # Different model on same SQLite cache -> cache MISS
    r_diff_model = c_m2.chat_json(msg1, sample_id="s0")
    assert not r_diff_model.cached and calls["n"] == 4

    c_m1.close()
    c_m2.close()


def test_filter_ptm_unique_condition_a_and_b():
    """PTM-Unique drops exact duplicates (Cond A) AND near-duplicates cos>=0.90 (Cond B)."""
    raw_texts = [
        ("u1", "咳嗽痰白恶寒发热头痛无汗脉浮紧"),
        ("u2", "失眠多梦心悸健忘面色萎黄舌淡脉细弱"),
        ("u3", "腰膝酸软潮热盗汗五心烦热耳鸣遗精舌红少苔"),
        ("dup1", "咳嗽咽痛"),
        ("dup2", "咳嗽咽痛"),  # exact duplicate -> both dup1 and dup2 fail Cond A
        ("near1", "胃脘胀痛嗳气吞酸食后加重苔白腻脉弦滑便溏乏力纳差口苦咽干胸胁不适夜寐欠安神疲倦怠腹满"),
        ("near2", "胃脘胀痛嗳气吞酸食后加重苔白腻脉弦滑便溏乏力纳差口苦咽干胸胁不适夜寐欠安神疲倦怠腹胀"),  # cos >= 0.90 -> fails Cond B
    ]
    cases = [CaseInput(cid, txt, text_key(txt), "train", "", cid) for cid, txt in raw_texts]
    uniq, stats = filter_ptm_unique(cases, sim_threshold=0.90)
    kept_ids = {c.case_id for c in uniq}
    assert kept_ids == {"u1", "u2", "u3"}
    assert stats["n_total"] == 7
    assert stats["n_dup_desc"] == 2
    assert stats["n_cond_a"] == 5
    assert stats["n_cond_ab"] == 3
    # Ensure split isolation works cleanly on PTM-Unique
    splits = build_group_splits(uniq, val_frac=0.33, test_frac=0.33, seed=42, stratify_by_doctor=False)
    assert_split_isolation(splits)


def test_profile_baselines_anti_leakage_and_same_neighbors(tmp_path):
    """zero_shot_profile & case_rag_k5_profile must only read train[:step], hide rationales,
    be invariant to future/val gold mutation, and retrieve the exact same neighbors as case_rag_k5."""
    cases, golds = _make_synthetic_dataset()
    train_step = cases[:4]
    val_cases = [
        CaseInput(c.case_id, c.text, c.text_key, "val", c.doctor_id, c.patient_group_id)
        for c in cases[4:]
    ]
    mem = MemoryState()
    for c in train_step:
        # Even if rationales are loaded into memory, profile baselines MUST NOT expose them
        mem.add(c, golds[c.case_id], include_rationale=True)

    # Profile strictly reflects train[:4] only (e.g. 天麻 is only in c08=val, NEVER in train[:4])
    prof = build_doctor_herb_profile(mem, top_n=30)
    prof_herbs = {h for h, _, _ in prof}
    assert "甘草" in prof_herbs
    assert "天麻" not in prof_herbs and "熟地黄" not in prof_herbs

    mutated_golds = dict(golds)
    for c in val_cases:
        mutated_golds[c.case_id] = CaseGold(
            c.case_id,
            ("附子", "干姜", "肉桂", "细辛", "乌头"),
            syndrome=("篡改val证候",),
            treatment=("篡改val治法",),
            formula=("篡改val方剂",),
        )

    engine = OnlineEngine(fsync=False)
    for make_agent in (
        lambda llm: ZeroShotLLMBaseline(llm, include_doctor_profile=True, profile_top_n=30),
        lambda llm: CaseRAGBaseline(llm, k=3, include_doctor_profile=True, profile_top_n=30, task_name="case_rag_k3_profile"),
    ):
        llm1, llm2 = MockRSkillLLM(), MockRSkillLLM()
        p1 = tmp_path / f"{make_agent(llm1).name}_orig.jsonl"
        p2 = tmp_path / f"{make_agent(llm2).name}_mut.jsonl"
        engine.run(val_cases, GoldStore(golds), make_agent(llm1), mem, p1, update=False, resume=False)
        engine.run(val_cases, GoldStore(mutated_golds), make_agent(llm2), mem, p2, update=False, resume=False)
        assert p1.read_bytes() == p2.read_bytes()
        prompt_all = "\n".join(m["content"] for call in llm1.calls for m in call["messages"])
        assert "甘草(" in prompt_all
        assert "天麻" not in prompt_all
        for c in train_step:
            for term in golds[c.case_id].syndrome + golds[c.case_id].treatment + golds[c.case_id].formula:
                assert term not in prompt_all

    # Verify case_rag_k5_profile retrieves the EXACT same neighbors as case_rag_k5
    rag_plain = CaseRAGBaseline(MockRSkillLLM(), k=3, include_doctor_profile=False, task_name="case_rag_k3")
    rag_prof = CaseRAGBaseline(MockRSkillLLM(), k=3, include_doctor_profile=True, task_name="case_rag_k3_profile")
    for vc in val_cases:
        pr1 = rag_plain.predict(vc, mem)
        pr2 = rag_prof.predict(vc, mem)
        assert pr1.meta["neighbor_ids"] == pr2.meta["neighbor_ids"]


def test_full_prescription_noncore_win_tie_loss_and_correlation():
    """Verify F1@10/15, NonCore P/R/F1@15 (30/40/50% + boundaries), Win/Tie/Loss, and Pearson/Spearman."""
    train_herbs = [
        ["甘草", "柴胡", "黄芩", "杏仁"],
        ["甘草", "柴胡", "黄芩", "半夏"],
        ["甘草", "柴胡", "茯苓", "白术"],
        ["甘草", "陈皮", "茯苓", "白术"],
        ["甘草", "川芎", "当归", "白芍"],
    ]
    # Prevalences: 甘草=1.0, 柴胡=0.6, 黄芩=0.4, 茯苓=0.4, 白术=0.4, others=0.2
    c50, prev = compute_core_herbs(train_herbs, threshold=0.50)
    c40, _ = compute_core_herbs(train_herbs, threshold=0.40)
    c30, _ = compute_core_herbs(train_herbs, threshold=0.30)
    assert c50 == {"甘草", "柴胡"}
    assert c40 == {"甘草", "柴胡", "黄芩", "茯苓", "白术"}
    assert c30 == c40 and prev["甘草"] == pytest.approx(1.0)

    # Normal case
    nc = noncore_metrics_at_k(["甘草", "柴胡", "杏仁", "陈皮"], ["甘草", "杏仁", "川芎"], c40, k=15)
    assert nc["p"] == pytest.approx(0.5)
    assert nc["r"] == pytest.approx(0.5)
    assert nc["f1"] == pytest.approx(0.5)
    # Boundary: all-core prediction when gold has non-core
    nc_allcore = noncore_metrics_at_k(["甘草", "柴胡"], ["甘草", "杏仁"], c40, k=15)
    assert nc_allcore["f1"] == 0.0 and nc_allcore["all_core_pred"] == 1.0
    # Boundary: empty gold non-core & empty pred non-core
    nc_empty = noncore_metrics_at_k(["甘草", "柴胡"], ["甘草"], c40, k=15)
    assert nc_empty["f1"] == 1.0 and nc_empty["has_gold_nc"] == 0.0

    # End-to-end evaluate_predictions with F1@10/15 + 3 thresholds
    cases, golds = _make_synthetic_dataset()
    mem = MemoryState()
    for c in cases[:5]:
        mem.add(c, golds[c.case_id])
    val_c = [CaseInput(c.case_id, c.text, c.text_key, "val", c.doctor_id, c.patient_group_id) for c in cases[5:]]
    preds = {c.case_id: KNNVotingBaseline(k=3, top_k=20).predict(c, mem) for c in val_c}
    ev = evaluate_predictions(
        val_c,
        preds,
        golds,
        active_vocab_size=30,
        k=5,
        core_herbs=c40,
        core_herbs_by_threshold={"0.30": c30, "0.40": c40, "0.50": c50},
        n_boot=200,
        seed=42,
    )
    s = ev["summary"]
    for key in ("f1@10", "f1@15", "mean_pred_len", "ge15_rate", "noncore_p@15", "noncore_r@15", "noncore_f1@15"):
        assert key in s
    assert set(s["noncore_by_threshold"].keys()) == {"0.30", "0.40", "0.50"}

    # Win/Tie/Loss
    left = {"a": 0.8, "b": 0.5, "c": 0.2, "d": 0.9}
    right = {"a": 0.4, "b": 0.5, "c": 0.6, "d": 0.7}
    grp = {"a": "g1", "b": "g2", "c": "g3", "d": "g4"}
    wtl = paired_win_tie_loss(left, right, grp, n_boot=200, seed=42)
    assert (wtl["win_count"], wtl["tie_count"], wtl["loss_count"]) == (2, 1, 1)
    assert wtl["win_rate"] == pytest.approx(0.5)

    # Case-level correlation (monotone positive & constant edge case)
    corr = case_level_correlation({"a": 0.1, "b": 0.3, "c": 0.6, "d": 0.9}, {"a": 0.2, "b": 0.4, "c": 0.7, "d": 0.95})
    assert corr["n"] == 4 and corr["pearson_r"] > 0.99 and corr["spearman_rho"] == pytest.approx(1.0)
    corr_const = case_level_correlation({"a": 0.5, "b": 0.5, "c": 0.5}, {"a": 0.1, "b": 0.5, "c": 0.9})
    assert corr_const["constant"] is True and corr_const["pearson_r"] == 0.0
