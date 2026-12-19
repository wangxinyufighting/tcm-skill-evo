from __future__ import annotations

import copy
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcm_evo.config import Cfg
from tcm_evo.data.dataset import text_key
from tcm_evo.data.lexicon import HerbLexicon, IncompatibilityChecker
from tcm_evo.dual_skill.agent import DualSkillStreamRunner
from tcm_evo.dual_skill.baselines import run_llm_agent_baselines
from tcm_evo.dual_skill.hlffy import (
    HLFFYAgent,
    HLFFYMemory,
    HLFFYStreamRunner,
    evaluate_hlffy_frozen,
    evaluate_symbolic_card_transfer,
    make_symbolic_card_packet,
)
from tcm_evo.dual_skill.io_utils import DualSkillLLMClient
from tcm_evo.dual_skill.schema import DeliberativeOutput
from tcm_evo.kb.store import TCMKnowledgeBase
from tcm_evo.llm.mock import MockLLM
from tcm_evo.types import Case


def _make_hlffy_fixture():
    herbs = [
        "甘草", "杏仁", "茯苓", "半夏", "陈皮", "人参", "桔梗", "麻黄",
        "黄芩", "桑白皮", "麦冬", "五味子", "肉桂", "干姜", "乌头", "阿胶",
    ]
    lex = HerbLexicon(herbs, aliases={}, merge_processed=True)
    safety = IncompatibilityChecker(
        {"rules": [{"type": "十八反", "a": "甘草", "b": ["乌头"]}, {"type": "十八反", "a": "半夏", "b": ["乌头"]}]},
        lex,
    )
    kb = TCMKnowledgeBase(
        lex,
        safety,
        herb_symptoms={"麻黄": {"恶寒", "咳嗽", "喘"}, "黄芩": {"肺热", "口渴"}, "阿胶": {"咳血"}, "半夏": {"痰多", "呕吐"}},
        categories={
            "甘草": {"补益药"}, "麻黄": {"解表药"}, "黄芩": {"清热药"}, "桑白皮": {"化痰止咳平喘药"},
            "半夏": {"化痰止咳平喘药"}, "陈皮": {"理气药"}, "杏仁": {"化痰止咳平喘药"}, "桔梗": {"化痰止咳平喘药"},
            "阿胶": {"理血药", "补益药"}, "人参": {"补益药"}, "麦冬": {"补益药"}, "五味子": {"收涩药"},
            "茯苓": {"利水渗湿药"}, "肉桂": {"温里药"}, "干姜": {"温里药"},
        },
    )
    archetypes = [
        ("风寒咳嗽恶寒无汗喘促胸闷", ["麻黄", "杏仁", "甘草", "肉桂", "干姜"]),
        ("肺热咳嗽口渴痰黄咽痛发热", ["黄芩", "桑白皮", "杏仁", "桔梗", "甘草"]),
        ("小儿咳嗽痰多呕吐腹胀胸痞", ["半夏", "陈皮", "茯苓", "桔梗", "甘草"]),
        ("久咳咳血骨蒸盗汗虚劳少气", ["阿胶", "麦冬", "人参", "五味子", "甘草"]),
    ]
    train_cases = []
    for i in range(24):
        txt, hs = archetypes[i % len(archetypes)]
        t_full = f"{txt}，临证医案第{i}号"
        train_cases.append(Case(f"tr{i:03d}", t_full, list(hs), "train", text_key(t_full)))
    val_cases = []
    for i in range(8):
        txt, hs = archetypes[i % len(archetypes)]
        t_full = f"{txt}，验证医案第{i}号"
        val_cases.append(Case(f"va{i:03d}", t_full, list(hs), "val", text_key(t_full)))
    return kb, train_cases, val_cases


class _GuardCase:
    """Raises immediately if `.herbs` is read before rollout JSON hits disk."""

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


def test_hlffy_gold_blindness_and_prereveal_persistence(tmp_path):
    kb, train_cases, val_cases = _make_hlffy_fixture()

    # Build a consolidated memory on train_cases[:20] so consultation packets actively fire in dual mode
    warm_runner = HLFFYStreamRunner(
        kb, MockLLM(), train_cases[:20], tmp_path / "warm",
        consult_mode="1call", batch_size=5, consolidate_every=10, reflect_every=0,
    )
    warm_runner.run()
    assert len(warm_runner.memory.grad_cards) >= 2

    # 1. Counterfactual gold mutation in BOTH 1call & dual consultation modes MUST produce identical rollouts
    for mode in ("1call", "dual"):
        llm1, llm2 = MockLLM(), MockLLM()
        ag1 = HLFFYAgent(kb, llm1, copy.deepcopy(warm_runner.memory), consult_mode=mode)
        ag2 = HLFFYAgent(kb, llm2, copy.deepcopy(warm_runner.memory), consult_mode=mode)
        c_orig = val_cases[0]
        c_mut = copy.deepcopy(c_orig)
        c_mut.herbs = ["乌头", "肉桂"]
        ro1 = ag1.predict(c_orig)
        ro2 = ag2.predict(c_mut)
        assert ro1 == ro2
        assert llm1.calls == llm2.calls
        assert "cid" not in json.dumps(llm1.calls, ensure_ascii=False)

    # 2. GuardCase proves case.herbs is NEVER accessed before rollout JSON hits disk in dual mode
    guard_dir = tmp_path / "guard_dual"
    guarded = [_GuardCase(c, guard_dir / "rollouts" / f"{c.cid}.json") for c in train_cases[:16]]
    runner = HLFFYStreamRunner(
        kb, MockLLM(), guarded, guard_dir,
        consult_mode="dual", batch_size=4, consolidate_every=8, reflect_every=16,
    )
    summary = runner.run()
    assert summary["completed"] == 16


def test_hlffy_split_isolation_and_self_exclusion(tmp_path):
    kb, train_cases, val_cases = _make_hlffy_fixture()
    mem = HLFFYMemory(kb.lexicon.labels)
    ag = HLFFYAgent(kb, MockLLM(), mem)
    ro = ag.predict(val_cases[0])

    with pytest.raises(ValueError, match="train"):
        mem.update_online(val_cases[0], DeliberativeOutput.from_dict(ro["deliberative"]), val_cases[0].herbs, ro["final_herbs"], kb)
    with pytest.raises(ValueError, match="train"):
        HLFFYStreamRunner(kb, MockLLM(), val_cases, tmp_path / "bad_split")

    runner = HLFFYStreamRunner(kb, MockLLM(), train_cases[:12], tmp_path / "ok_tr", batch_size=4, consolidate_every=6, reflect_every=0)
    runner.run()
    with pytest.raises(ValueError, match="overlap"):
        evaluate_hlffy_frozen(kb, MockLLM(), runner.memory, train_cases[:2], tmp_path / "leak_ev")

    # Self-retrieval exclusion check
    _, tr_excl = runner.memory.predict_with_trace(train_cases[0].text, None, kb, exclude_cid=train_cases[0].cid)
    assert all(p["cid"] != train_cases[0].cid for p in tr_excl.top_precedents)


def test_hlffy_crash_resume_card_graduation_and_safety(tmp_path):
    kb, train_cases, val_cases = _make_hlffy_fixture()
    subset = train_cases[:24]

    r_full = HLFFYStreamRunner(
        kb, MockLLM(), subset, tmp_path / "full",
        consult_mode="dual", batch_size=4, consolidate_every=8, reflect_every=12,
    )
    s_full = r_full.run()

    r_part = HLFFYStreamRunner(
        kb, MockLLM(), subset, tmp_path / "resumed",
        consult_mode="dual", batch_size=4, consolidate_every=8, reflect_every=12,
    )
    r_part.run(stop_after=8)
    r_res = HLFFYStreamRunner(
        kb, MockLLM(), subset, tmp_path / "resumed",
        consult_mode="dual", batch_size=4, consolidate_every=8, reflect_every=12,
    )
    s_res = r_res.run(stop_after=24)

    assert s_full["completed"] == s_res["completed"] == 24
    assert s_full["final"]["p@5"] == s_res["final"]["p@5"]
    assert r_full.memory.to_dict() == r_res.memory.to_dict()
    assert len(r_full.memory.grad_cards) >= 2

    exported = r_full.memory.export_readable_lffy_skills()
    assert exported["summary_counts"]["graduated_formula_syndrome_cards"] >= 2
    assert len(exported["stage3_formula_syndrome_cards"]) >= 2

    # Verify frozen evaluation & explicit 4-stage trace attribution
    ev = evaluate_hlffy_frozen(kb, MockLLM(), r_full.memory, val_cases, tmp_path / "ev_dual", consult_mode="dual")
    assert ev["n_cases"] == len(val_cases)
    assert ev["final_summary"]["safety"] == 1.0
    sample_ro = json.loads((tmp_path / "ev_dual" / "rollouts" / f"{val_cases[0].cid}.json").read_text(encoding="utf-8"))
    assert "inferred_li" in sample_ro["trace"]
    assert "inferred_fa" in sample_ro["trace"]
    assert "activated_formula_cards" in sample_ro["trace"]
    assert "fang_card_contrib" in sample_ro["trace"]["top_herb_explanations"][0]

    # Verify 100% 十八反 safety gate blocks 乌头 when 甘草 is ranked higher
    mem_safe = copy.deepcopy(r_full.memory)
    mem_safe.bias[:] = -8.0
    mem_safe.bias[mem_safe.h2i["甘草"]] = 9.0
    mem_safe.bias[mem_safe.h2i["乌头"]] = 8.5
    herbs_safe, trace_safe = mem_safe.predict_with_trace("风寒咳嗽", None, kb, top_k=6, ablate_flags={"use_episodic": False})
    assert not kb.safety.violations(herbs_safe)
    assert "乌头" in trace_safe.safety_blocked


def test_hlffy_upgrade_from_dual_memory_and_multikey_failover(tmp_path, monkeypatch):
    kb, train_cases, _ = _make_hlffy_fixture()
    v4_runner = DualSkillStreamRunner(kb, MockLLM(), train_cases[:16], tmp_path / "v4_run", batch_size=4, consolidate_every=8, reflect_every=0)
    v4_runner.run()

    upgraded = HLFFYMemory.from_dual_memory(v4_runner.memory, kb)
    assert upgraded.n_cases == 16
    assert upgraded._ready
    assert len(upgraded.grad_cards) >= 2

    # Multi-key failover: first key returns HTTP 403, second key succeeds
    monkeypatch.setenv("TEST_MULTI_OC_KEY", "bad_key_1,good_key_2")
    cfg = Cfg({
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "model": "deepseek-v4.1-flash",
        "api_key_env": "TEST_MULTI_OC_KEY",
        "workers": 2,
        "timeout": 10,
        "retries": 1,
        "max_tokens": 128,
        "input_cost_per_million": 0.0,
        "output_cost_per_million": 0.0,
    })
    client = DualSkillLLMClient(cfg, tmp_path / "failover.sqlite", extra_headers={"x-opencode-session": "sess"})
    seen_auth: list[str] = []

    def fake_send(url: str, body: bytes, headers: dict[str, str]) -> dict:
        auth = headers.get("Authorization", "")
        seen_auth.append(auth)
        if "bad_key_1" in auth:
            raise urllib.error.HTTPError(url, 403, "Forbidden", None, io.BytesIO(b"{}"))
        return {
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    monkeypatch.setattr(client, "_send_once", fake_send)
    try:
        res = client._http({"model": "deepseek-v4.1-flash", "messages": []})
        assert res["choices"][0]["message"]["content"] == '{"ok": true}'
        assert "bad_key_1" in client._dead_keys
        assert any("good_key_2" in a for a in seen_auth)
    finally:
        client.close()


def test_hlffy_zero_rule_autonomous_li_symbolic_transfer_and_2call_baselines(tmp_path):
    kb, train_cases, val_cases = _make_hlffy_fixture()

    # 1. Verify default `li_mode == "autonomous"` (100% zero handcrafted text if-else rules)
    runner = HLFFYStreamRunner(
        kb,
        MockLLM(),
        train_cases[:24],
        tmp_path / "auto_li",
        memory_kwargs={"li_mode": "autonomous"},
        consult_mode="1call",
        batch_size=6,
        consolidate_every=12,
        reflect_every=0,
    )
    runner.run()
    assert runner.memory.li_mode == "autonomous"
    assert any(n.startswith(("理:药性", "理:归经", "理:自悟·")) for n in runner.memory.li_nodes)
    assert len(runner.memory.grad_cards) >= 2

    readable = runner.memory.export_readable_lffy_skills()
    pkt = make_symbolic_card_packet(readable, val_cases[0].text, kb)
    assert pkt is not None
    assert pkt["matched_formula_cards"] or pkt["empirical_jiajian"]

    # 2. Verify zero-weight pure symbolic card transfer with GuardCase pre-reveal persistence
    xfer_dir = tmp_path / "sym_xfer"
    guarded_val = [_GuardCase(c, xfer_dir / "symbolic_transfer_rollouts" / f"{c.cid}.json") for c in val_cases[:4]]
    xfer_res = evaluate_symbolic_card_transfer(
        kb,
        MockLLM(),
        readable,
        guarded_val,
        xfer_dir,
        verbose=False,
    )
    assert xfer_res["n_cases"] == 4
    assert xfer_res["symbolic_transfer_summary"]["safety"] == 1.0
    assert xfer_res["zero_shot_summary"]["safety"] == 1.0

    # 3. Verify compute-matched 2-Call baselines (Self_Consistency_2Call & Case_RAG_2Call)
    b_res = run_llm_agent_baselines(
        train_cases[:16],
        val_cases[:4],
        kb,
        MockLLM(),
        tmp_path / "baselines_2call",
        methods=["Self_Consistency_2Call", "Case_RAG_2Call"],
        verbose=False,
    )
    assert "Self_Consistency_2Call" in b_res
    assert "Case_RAG_2Call" in b_res
    assert b_res["Self_Consistency_2Call"]["summary"]["safety"] == 1.0
    assert b_res["Case_RAG_2Call"]["summary"]["safety"] == 1.0
