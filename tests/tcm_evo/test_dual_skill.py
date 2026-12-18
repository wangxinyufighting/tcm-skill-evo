from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcm_evo.data.dataset import text_key
from tcm_evo.data.lexicon import HerbLexicon, IncompatibilityChecker
from tcm_evo.dual_skill.agent import (
    DualSkillAgent,
    DualSkillStreamRunner,
    evaluate_dual_skill_frozen,
    install_mock_handlers,
)
from tcm_evo.dual_skill.baselines import run_llm_agent_baselines, run_supervised_baselines
from tcm_evo.dual_skill.memory import DualSkillMemory
from tcm_evo.kb.store import TCMKnowledgeBase
from tcm_evo.llm.mock import MockLLM
from tcm_evo.types import Case


def _make_fixture():
    herbs = ["甘草", "杏仁", "茯苓", "半夏", "陈皮", "人参", "桔梗", "麻黄", "黄芩", "桑白皮", "麦冬", "五味子", "肉桂", "干姜", "乌头", "阿胶"]
    lex = HerbLexicon(herbs, aliases={}, merge_processed=True)
    safety = IncompatibilityChecker({"rules": [{"type": "十八反", "a": "甘草", "b": ["乌头"]}, {"type": "十八反", "a": "半夏", "b": ["乌头"]}]}, lex)
    kb = TCMKnowledgeBase(
        lex,
        safety,
        herb_symptoms={"麻黄": {"恶寒", "咳嗽", "喘"}, "黄芩": {"肺热", "口渴"}, "阿胶": {"咳血"}, "半夏": {"痰多", "呕吐"}},
        categories={"甘草": {"补虚"}, "麻黄": {"解表"}, "黄芩": {"清热"}, "半夏": {"化痰"}, "杏仁": {"止咳平喘"}, "阿胶": {"补血"}, "茯苓": {"利水"}},
    )
    texts = [
        ("风寒咳嗽恶寒无汗喘促", ["麻黄", "杏仁", "甘草", "肉桂", "干姜"]),
        ("肺热咳嗽口渴痰黄咽痛", ["黄芩", "桑白皮", "杏仁", "桔梗", "甘草"]),
        ("小儿咳嗽痰多呕吐腹胀", ["半夏", "陈皮", "茯苓", "桔梗", "甘草"]),
        ("久咳咳血骨蒸盗汗肺虚", ["阿胶", "麦冬", "人参", "五味子", "甘草"]),
        ("用于慢性支气管炎痰热咳嗽", ["黄芩", "桔梗", "杏仁", "甘草", "桑白皮"]),
        ("风寒束表恶寒气喘无汗", ["麻黄", "杏仁", "肉桂", "干姜", "甘草"]),
        ("痰饮咳嗽胸闷呕吐痰多", ["半夏", "茯苓", "陈皮", "甘草", "杏仁"]),
        ("虚劳久咳咽干咯血少气", ["阿胶", "人参", "麦冬", "五味子", "甘草"]),
    ]
    train_cases = []
    for i in range(24):
        txt, hs = texts[i % len(texts)]
        t_full = f"{txt}，症见第{i}例"
        train_cases.append(Case(f"tr{i:03d}", t_full, list(hs), "train", text_key(t_full)))
    val_cases = []
    for i in range(6):
        txt, hs = texts[i % len(texts)]
        t_full = f"{txt}，验证第{i}例"
        val_cases.append(Case(f"va{i:03d}", t_full, list(hs), "val", text_key(t_full)))
    return kb, train_cases, val_cases


class _GuardCase:
    """Fails immediately if `.herbs` is accessed before rollout is persisted to disk."""

    def __init__(self, case: Case, rollout_path: Path):
        self._case = case
        self._path = rollout_path
        self.cid = case.cid
        self.text = case.text
        self.split = case.split
        self.text_key = case.text_key

    def public(self) -> dict:
        return self._case.public()

    @property
    def herbs(self) -> list[str]:
        if not self._path.exists():
            raise AssertionError(f"GOLD LEAKAGE: herbs read before rollout persisted at {self._path}")
        return list(self._case.herbs)


def test_gold_label_blindness_and_prereveal_persistence(tmp_path):
    kb, train_cases, _ = _make_fixture()
    llm1, llm2 = MockLLM(), MockLLM()

    # 1. Counterfactual mutation of gold herbs MUST produce byte-identical pre-reveal rollout & prompt
    mem = DualSkillMemory(kb.lexicon.labels)
    agent1 = DualSkillAgent(kb, llm1, copy.deepcopy(mem))
    agent2 = DualSkillAgent(kb, llm2, copy.deepcopy(mem))
    c_orig = train_cases[0]
    c_mut = copy.deepcopy(c_orig)
    c_mut.herbs = ["乌头", "阿胶"]
    ro1 = agent1.predict(c_orig)
    ro2 = agent2.predict(c_mut)
    assert ro1 == ro2
    assert llm1.calls[0]["messages"] == llm2.calls[0]["messages"]
    assert "cid" not in json.dumps(llm1.calls[0]["messages"], ensure_ascii=False)

    # 2. GuardCase proves case.herbs is NEVER accessed before rollout JSON hits disk
    run_dir = tmp_path / "guard_run"
    guarded = [_GuardCase(c, run_dir / "rollouts" / f"{c.cid}.json") for c in train_cases[:12]]
    runner = DualSkillStreamRunner(kb, MockLLM(), guarded, run_dir, batch_size=4, consolidate_every=6, reflect_every=12)
    summary = runner.run()
    assert summary["completed"] == 12


def test_split_isolation_and_leakage_guards(tmp_path):
    kb, train_cases, val_cases = _make_fixture()
    mem = DualSkillMemory(kb.lexicon.labels)
    llm = MockLLM()
    install_mock_handlers(llm)
    agent = DualSkillAgent(kb, llm, mem)

    # Val case must be rejected by update_online & DualSkillStreamRunner
    ro = agent.predict(val_cases[0])
    from tcm_evo.dual_skill.schema import DeliberativeOutput
    with pytest.raises(ValueError, match="train"):
        mem.update_online(val_cases[0], DeliberativeOutput.from_dict(ro["deliberative"]), val_cases[0].herbs, ro["final_herbs"], kb)
    with pytest.raises(ValueError, match="train"):
        DualSkillStreamRunner(kb, llm, val_cases, tmp_path / "bad_split")

    # Eval must reject any case ID already in revealed training memory
    runner = DualSkillStreamRunner(kb, MockLLM(), train_cases[:8], tmp_path / "ok_run", batch_size=4, consolidate_every=4, reflect_every=0)
    runner.run()
    with pytest.raises(ValueError, match="overlap"):
        evaluate_dual_skill_frozen(kb, MockLLM(), runner.memory, train_cases[:2], tmp_path / "leak_eval")


def test_crash_and_resume_equivalence(tmp_path):
    kb, train_cases, val_cases = _make_fixture()
    subset = train_cases[:16]

    # Full uninterrupted run
    r_full = DualSkillStreamRunner(
        kb, MockLLM(), subset, tmp_path / "full",
        batch_size=4, consolidate_every=8, reflect_every=8,
    )
    s_full = r_full.run()

    # Interrupted at step 8 then resumed to 16
    r_part = DualSkillStreamRunner(
        kb, MockLLM(), subset, tmp_path / "resumed",
        batch_size=4, consolidate_every=8, reflect_every=8,
    )
    r_part.run(stop_after=8)
    r_res = DualSkillStreamRunner(
        kb, MockLLM(), subset, tmp_path / "resumed",
        batch_size=4, consolidate_every=8, reflect_every=8,
    )
    s_res = r_res.run(stop_after=16)

    assert s_full["completed"] == s_res["completed"] == 16
    assert s_full["final"]["p@5"] == s_res["final"]["p@5"]
    assert r_full.memory.to_dict() == r_res.memory.to_dict()

    # Frozen eval + safety verification
    ev = evaluate_dual_skill_frozen(kb, MockLLM(), r_full.memory, val_cases, tmp_path / "eval_out")
    assert ev["n_cases"] == len(val_cases)
    assert ev["final_summary"]["safety"] == 1.0


def test_safety_blocking_and_baselines_offline(tmp_path):
    kb, train_cases, val_cases = _make_fixture()
    mem = DualSkillMemory(kb.lexicon.labels)
    # Force incompatible pair 甘草 + 乌头 both high in bias -> safety must block the lower-ranked one
    mem.n_cases = 20
    mem.bias[:] = -5.0
    mem.bias[mem.h2i["甘草"]] = 5.0
    mem.bias[mem.h2i["乌头"]] = 4.5
    herbs, trace = mem.predict_with_trace("风寒咳嗽", None, kb, top_k=6)
    assert not kb.safety.violations(herbs)
    assert "乌头" in trace.safety_blocked

    # Offline baselines smoke test (supervised incl. SMGCN/SDPR/KDHR + 9 LLM memory baselines)
    sup = run_supervised_baselines(train_cases, val_cases, kb, ["咳嗽", "恶寒", "肺热", "痰多", "咳血", "气喘"])
    assert {"Global_Freq", "CharTFIDF_kNN25", "TFIDF_Ridge", "TFIDF_LR", "Text_NeuralMLP", "SMGCN", "SDPR", "KDHR"} <= set(sup)
    llm_b = run_llm_agent_baselines(
        train_cases[:10], val_cases, kb, MockLLM(), tmp_path / "llm_b",
        methods=["S0_clean", "Case_RAG", "KG_RAG", "Reflexion", "ExpeL", "Dynamic_Cheatsheet", "ACE_Playbook", "ReasoningBank", "MemRL"],
    )
    assert len(llm_b) == 9


def test_make_dual_llm_headers_offline(tmp_path):
    from tcm_evo.config import Cfg
    from tcm_evo.dual_skill.io_utils import DualSkillLLMClient, make_dual_llm

    cfg_mock = Cfg({"llm": Cfg({"provider": "mock"})})
    assert isinstance(make_dual_llm(cfg_mock, tmp_path / "c1.sqlite"), MockLLM)

    cfg_oc = Cfg({
        "llm": Cfg({
            "provider": "openai_compatible",
            "base_url": "https://opencode.ai/inference/go/openai/v1",
            "model": "deepseek-v4.1-flash",
            "api_key_env": "DEEPSEEK_API_KEY",
            "workers": 2,
            "timeout": 30,
            "retries": 1,
            "max_tokens": 256,
            "input_cost_per_million": 0.0,
            "output_cost_per_million": 0.0,
        })
    })
    client = make_dual_llm(cfg_oc, tmp_path / "c2.sqlite")
    try:
        assert isinstance(client, DualSkillLLMClient)
        assert client._extra_headers.get("x-opencode-session") == "tcm-skill-evo-c2"
        assert client.transport == client._http
    finally:
        client.close()
