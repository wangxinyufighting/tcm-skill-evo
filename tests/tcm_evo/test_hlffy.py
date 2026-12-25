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


def test_hlffy_v6_stage2_hydration_card_audit_stacking_and_safety_parity(tmp_path):
    """Regression suite for v6 audit fixes:
      1) Empty kb.categories (Gancao/remote host bug) auto-hydrates Stage-2 Fa (never all 发汗解表);
      2) parse_formula_names excludes single herbs ('杏仁', '半夏') and strips modification tails;
      3) Classic formula composition auditing demotes mismatched clusters to '经验类方·...化裁';
      4) Stage-0 subsumption prunes chopped substrings;
      5) Unified safety parity, fixed KDHR multi-category graph, and flat LLM-draft stacking baselines;
      6) True Precision/Recall/F1 alignment metric (penalizes spurious extra tokens unlike Recall).
    """
    from types import MappingProxyType
    import numpy as np
    from tcm_evo.dual_skill.baselines import (
        apply_safety_filter,
        run_llm_stacking_baselines,
        run_supervised_baselines,
    )
    from tcm_evo.dual_skill.hlffy import (
        CANONICAL_FA_SPECS,
        _dominant_label,
        induce_autonomous_sign_lexicon,
        parse_formula_names,
    )

    # 1. Zero-vector Fa guard NEVER silently returns index 0 ('发汗解表')
    fa_lbls = [s[0] for s in CANONICAL_FA_SPECS]
    assert _dominant_label(np.zeros(len(fa_lbls)), fa_lbls, fallback="未定治法") == "未定治法"

    # 2. Empty kb.categories auto-hydrates from read-only Pharmacopoeia reference
    kb, train_cases, val_cases = _make_hlffy_fixture()
    kb_empty, _, _ = _make_hlffy_fixture()
    kb_empty.categories = MappingProxyType({})
    kb_empty.herb_nature = MappingProxyType({})
    kb_empty.herb_meridian = MappingProxyType({})
    runner = HLFFYStreamRunner(
        kb_empty, MockLLM(), train_cases[:24], tmp_path / "empty_kb_run",
        consult_mode="1call", batch_size=6, consolidate_every=12, reflect_every=0,
    )
    runner.run()
    exported = runner.memory.export_readable_lffy_skills()
    assert exported["summary_counts"]["fa_principle_nodes"] >= 3
    fa_set = {c["fa"] for c in exported["stage3_formula_syndrome_cards"]}
    assert fa_set != {"发汗解表"}

    # 3. parse_formula_names excludes herbs and strips '加...' tails
    herb_vocab = set(kb.lexicon.labels)
    assert parse_formula_names("二陈汤合三子养亲汤加杏仁、半夏", herb_vocab=herb_vocab) == ["二陈汤", "三子养亲汤"]
    assert parse_formula_names("杏仁、半夏", herb_vocab=herb_vocab) == []
    assert parse_formula_names("麻杏石甘汤加减", herb_vocab=herb_vocab) == ["麻杏石甘汤"]

    # 4. Formula verification demotes mismatched classic formula (e.g. '一贯煎' with non-matching herbs)
    mem_audit = HLFFYMemory(kb.lexicon.labels)
    for idx, c in enumerate(train_cases[:16]):
        # Deliberately feed wrong classic formula '一贯煎' for wind-cold/phlegm cases
        d_fake = DeliberativeOutput(
            syndrome="风寒袭肺证",
            principle="宣肺散寒",
            formula="一贯煎" if idx < 8 else "麻杏石甘汤",
            primary_herbs=[{"herb": h, "role": "君"} for h in c.herbs[:5]],
            ok=True,
        )
        mem_audit.update_online(c, d_fake, c.herbs, c.herbs, kb)
    mem_audit.consolidate_hierarchy(kb)
    yg_cards = [c for c in mem_audit.grad_cards if "一贯煎" in c.name]
    for c in yg_cards:
        assert not c.name.startswith("经典方证·"), f"Mismatched 一贯煎 should not be labeled verified classic: {c}"
        assert c.verification_status == "empirical_variant"

    # 5. Stage-0 maximal-substring subsumption prunes chopped sub-ngrams
    synth_eps = [
        {"text": "小儿惊风抽搐痰多发热" if i % 2 == 0 else "风寒咳嗽恶寒无汗", "gold_idx": [0, 1] if i % 2 == 0 else [2, 3]}
        for i in range(12)
    ]
    signs = induce_autonomous_sign_lexicon(synth_eps, n_herbs=6, min_df=3, max_signs=50)
    if "惊风抽搐" in signs:
        assert "惊风抽" not in signs and "风抽" not in signs and "风抽搐" not in signs

    # 6. Unified safety filter + fixed KDHR + flat LLM-Draft stacking baselines
    safe_out, blocked = apply_safety_filter(["甘草", "乌头", "麻黄"], kb, top_k=5)
    assert safe_out == ["甘草", "麻黄"] and blocked == ["乌头"]

    sup = run_supervised_baselines(
        train_cases[:24], val_cases[:8], kb, ["咳嗽", "喘", "痰多", "恶寒", "发热", "咳血", "呕吐"],
        apply_safety=True, seed=42,
    )
    for name, obj in sup.items():
        assert obj["summary"]["safety"] == 1.0, f"{name} violated unified safety parity"
        assert "raw_safety" in obj["summary"]

    tr_delibs = {ep["cid"]: ep["delib"] for ep in runner.memory.episodes}
    ev_delibs = {c.cid: {"ok": True, "primary_herbs": [{"herb": h, "role": "君"} for h in ["麻黄", "杏仁", "甘草"]], "syndrome": "风寒证", "principle": "解表", "formula": "三拗汤"} for c in val_cases[:8]}
    stack = run_llm_stacking_baselines(
        train_cases[:24], val_cases[:8], tr_delibs, ev_delibs, kb, apply_safety=True, seed=42,
    )
    assert "TFIDF_Ridge_Plus_LLMDraft" in stack
    assert "TFIDF_LR_Plus_LLMDraft" in stack
    assert "TFIDF_Ridge_Plus_LLMFull" in stack
    for k, v in stack.items():
        assert v["summary"]["safety"] == 1.0, f"{k} violated unified safety parity"

    # 7. True F1 alignment metric penalizes adding irrelevant extra text (unlike pure Recall)
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_gancao_lffy_alignment import _char_ngrams, _set_prf, holm_bonferroni
    _, r_clean, f1_clean = _set_prf(_char_ngrams(["疏肝理气"]), _char_ngrams(["疏肝理气"]))
    _, r_padded, f1_padded = _set_prf(_char_ngrams(["疏肝理气", "发汗解表清热泻火"]), _char_ngrams(["疏肝理气"]))
    assert r_clean == r_padded == 1.0
    assert f1_padded < f1_clean
    hb = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
    assert hb["a"] == 0.03 and hb["b"] == 0.08 and hb["c"] == 0.20


def test_hlffy_v6_clean_fixes_and_cross_domain_cards(tmp_path):
    """Verify four-diagnosis root-char retention, clean triggers, card dedup, E4 distillation, and RareBench cards."""
    from tcm_evo.dual_skill.hlffy import induce_autonomous_sign_lexicon

    # 1. Stage-0 retains core TCM four-diagnosis terms (脉/苔/便/纳/眠/乏/孕/儿) previously dropped
    emr_eps = [
        {"text": "患者纳差，乏力，大便溏，苔白腻，脉沉细", "gold_idx": [0, 1]} if i % 2 == 0
        else {"text": "患者失眠，口苦，小便频，妊娠，恶露", "gold_idx": [2, 3]}
        for i in range(16)
    ]
    signs = induce_autonomous_sign_lexicon(emr_eps, n_herbs=6, min_df=3, max_signs=100)
    assert any(t in signs for t in ("苔白腻", "脉沉细", "大便溏", "乏力", "纳差")), f"Missing four-diagnosis signs: {signs}"
    assert any(t in signs for t in ("失眠", "小便频", "妊娠")), f"Missing population/sleep signs: {signs}"

    # 2. Graduated cards have zero corrupted conjunction ('∧') triggers & E4 distillation has no 13x inflation
    kb, train_cases, _ = _make_hlffy_fixture()
    runner = HLFFYStreamRunner(
        kb, MockLLM(), train_cases[:24], tmp_path / "clean_tr",
        consult_mode="1call", batch_size=6, consolidate_every=12, reflect_every=0,
    )
    runner.run()
    for card in runner.memory.grad_cards:
        assert all("∧" not in t for t in card.triggers), f"Corrupted trigger in {card}"

    sys.path.insert(0, str(ROOT / "scripts"))
    from run_e4_pure_llm_pilot import PureSymbolicCardIndex, distill_standalone_card_library

    readable = runner.memory.export_readable_lffy_skills()
    dist = distill_standalone_card_library(readable, train_cases[:24], kb)
    for cd in dist["stage3_formula_syndrome_cards"]:
        assert "specific_core_herbs" in cd
        assert "exemplar_text" in cd
        assert cd["empirical_member_cases"] <= 24
    idx = PureSymbolicCardIndex(dist)
    pkt = idx.retrieve(train_cases[0].text, kb, d1=None)
    assert pkt is None or "distilled_skill_cards" in pkt

    # 3. RareBench domain-agnostic OOF-gated Diagnostic Skill Cards
    from run_rarebench_benchmark import PureRareCardIndex, induce_oof_rare_skill_cards, score_rare_prediction

    synth_rare = []
    for i in range(18):
        if i % 3 == 0:
            ph, dis = ["Hyperphenylalaninemia", "Seizure", "Microcephaly"], "Phenylketonuria"
        elif i % 3 == 1:
            ph, dis = ["Methylmalonic aciduria", "Metabolic acidosis", "Vomiting"], "Methylmalonic acidemia"
        else:
            ph, dis = ["Glutaric aciduria", "Macrocephaly", "Dystonia"], "Glutaric acidemia type I"
        synth_rare.append({
            "cid": f"r{i:02d}", "text_key": f"k{i:02d}",
            "phenotypes": ph + [f"Noise_{i}"], "diseases": [dis], "primary_disease": dis,
        })
    rlib = induce_oof_rare_skill_cards(synth_rare, min_support=3)
    assert rlib["n_graduated_cards"] == 3
    ridx = PureRareCardIndex(rlib)
    got = ridx.retrieve(["Hyperphenylalaninemia", "Seizure", "Microcephaly"])
    assert got and got[0]["disease"] == "Phenylketonuria"
    # Unrelated ultra-rare phenotype cluster is cleanly rejected (zero anchor hijacking!)
    assert ridx.retrieve(["Polydactyly", "Retinitis pigmentosa", "Situs inversus"]) == []
    sc = score_rare_prediction(["Classic Phenylketonuria", "Other"], [["phenylketonuria", "pku"]])
    assert sc["hit@1"] == 1.0 and sc["mrr@10"] == 1.0
    # Subtype contradiction guard: type 2 must NOT match type 1!
    sc_bad = score_rare_prediction(["Glutaric acidemia type II"], [["glutaric acidemia type 1"]])
    assert sc_bad["hit@1"] == 0.0

