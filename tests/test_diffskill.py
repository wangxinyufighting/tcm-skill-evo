"""Comprehensive offline unit tests for P3 DiffSkill (zero API / zero network)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.data import HerbNormalizer, text_key
from rskill.engine import OnlineEngine
from rskill.llm import MockRSkillLLM
from rskill.methods import (
    DIFFSKILL_METHODS,
    DIFFSKILL_VARIANT_CONFIGS,
    DiffSkill,
    DiffSkillAgent,
    DiffSkillLibrary,
    Embedder,
    RevealedDraftRecord,
    SkillOp,
    SkillRationale,
    SkillTrigger,
    TfidfSVDEmbedder,
    VerifierConfig,
    apply_ops_programmatically,
    build_diffskill_agent,
    build_evolving_method,
    compute_residual_diff,
    load_d0_cache_jsonl,
    match_trigger,
    verify_skill_candidate,
    verify_trigger_grounding,
)
from rskill.schema import CaseGold, CaseInput, GoldStore, MemoryState, Prediction


# ---------------------------------------------------------------------------
# Helpers & Synthetic Fixtures
# ---------------------------------------------------------------------------


def _make_handcalc_records() -> list[RevealedDraftRecord]:
    """Deterministic 10-case synthetic dataset with exact hand-calculated verifier stats.

    Core herbs (>=40% -> >=4/10 cases): 甘草 (10/10), 茯苓 (10/10), 白术 (6/10).
    Non-core herbs (<=3/10 cases): 杏仁 (3/10), 百部 (3/10), 陈皮 (3/10), 桔梗 (1/10), 石菖蒲 (0/10).
    Triggered by ["干咳少痰"]: c01, c02, c03, c04 (support = 4).
    """
    specs = [
        # (cid, text, d0_herbs, gold_herbs)
        ("c01", "主诉：干咳少痰5天，咽痒，舌淡苔薄白。", ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "百部", "陈皮")),
        ("c02", "主诉：干咳少痰1周，夜间加重，脉浮细。", ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "百部", "陈皮")),
        ("c03", "主诉：干咳少痰3天，微恶风，苔薄白。", ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "百部", "陈皮")),
        ("c04", "主诉：干咳少痰伴气短2周，舌红苔薄。", ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "杏仁", "桔梗")),
        ("c05", "主诉：胃脘胀痛1月，纳差，苔白腻。", ("甘草", "茯苓", "杏仁", "白术"), ("甘草", "茯苓", "杏仁", "白术")),
        ("c06", "主诉：胃脘胀痛2周，嗳气，脉弦滑。", ("甘草", "茯苓", "杏仁", "白术"), ("甘草", "茯苓", "杏仁", "白术")),
        ("c07", "主诉：纳呆便溏1月，乏力，舌淡胖。", ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术")),
        ("c08", "主诉：纳呆乏力2周，面色萎黄，脉弱。", ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术")),
        ("c09", "主诉：腹胀便溏3周，神疲，苔白。", ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术")),
        ("c10", "主诉：食少倦怠1月，舌淡苔白。", ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术")),
    ]
    return [
        RevealedDraftRecord(
            case_id=cid,
            text=txt,
            text_key=text_key(txt),
            d0_herbs=d0,
            gold_herbs=gold,
        )
        for cid, txt, d0, gold in specs
    ]


def _make_stream_dataset() -> tuple[list[CaseInput], list[CaseInput], dict[str, CaseGold]]:
    """10-case train stream + 3-case val set for end-to-end online DiffSkill tests."""
    recs = _make_handcalc_records()
    tr_cases: list[CaseInput] = []
    golds: dict[str, CaseGold] = {}
    for r in recs:
        tr_cases.append(CaseInput(r.case_id, r.text, r.text_key, "train", "doc_1", f"pg_{r.case_id}"))
        golds[r.case_id] = CaseGold(
            case_id=r.case_id,
            herbs=r.gold_herbs,
            raw_herbs=r.gold_herbs,
            disease=(f"SECRET_DIS_{r.case_id}",),
            syndrome=(f"SECRET_SYN_{r.case_id}",),
            treatment=(f"SECRET_TRT_{r.case_id}",),
            formula=(f"SECRET_FRM_{r.case_id}",),
        )
    val_specs = [
        ("v01", "主诉：干咳少痰4天，咽痒，舌淡苔薄白。", ("甘草", "茯苓", "百部", "陈皮")),
        ("v02", "主诉：干咳少痰10天，夜咳甚，脉细。", ("甘草", "茯苓", "百部", "陈皮")),
        ("v03", "主诉：纳呆腹胀1周，乏力，舌淡苔白。", ("甘草", "茯苓", "白术")),
    ]
    va_cases: list[CaseInput] = []
    for cid, txt, herbs in val_specs:
        va_cases.append(CaseInput(cid, txt, text_key(txt), "val", "doc_1", f"pg_{cid}"))
        golds[cid] = CaseGold(
            case_id=cid,
            herbs=herbs,
            raw_herbs=herbs,
            disease=(f"SECRET_DIS_{cid}",),
            syndrome=(f"SECRET_SYN_{cid}",),
            treatment=(f"SECRET_TRT_{cid}",),
            formula=(f"SECRET_FRM_{cid}",),
        )
    return tr_cases, va_cases, golds


def _make_diffskill_mock_handler(*, ungrounded: bool = False):
    """Deterministic task-aware MockRSkillLLM handler for DiffSkill."""

    def handler(messages: list[dict[str, str]], task: str, sample_id: str) -> dict[str, Any]:
        user = messages[-1]["content"]
        if task.endswith("_propose"):
            clauses = ["干咳少痰", "根本不存在的幻觉症状"] if ungrounded else ["干咳少痰"]
            return {
                "proposals": [
                    {
                        "action": "CREATE",
                        "target_skill_id": "",
                        "source_case_id": "c01",
                        "trigger": {"logic": "all_of", "clauses": clauses},
                        "rationale": {
                            "syndrome": ["肺阴亏虚证"],
                            "treatment": ["润肺止咳"],
                            "explanation": "该医生遇干咳少痰偏好以百部替代杏仁。",
                        },
                        "base_formula": ["止嗽散"],
                        "ops": [
                            {"op": "REPLACE", "from_herb": "杏仁", "to_herb": "百部", "reason": "同为止咳平喘药，医生偏用百部"},
                            {"op": "ADD", "to_herb": "百部", "reason": "润肺止咳"},
                        ],
                    }
                ]
            }
        if task.endswith("_apply"):
            return {
                "syndrome": ["肺阴亏虚证"],
                "treatment": ["润肺止咳"],
                "formula": ["止嗽散"],
                "herbs": ["甘草", "茯苓", "百部", "陈皮"],
                "applied_ops": [
                    {"skill_id": "DS001", "op": "REPLACE", "from_herb": "杏仁", "to_herb": "百部", "adopted": True}
                ],
            }
        # d0 draft generation
        if "干咳少痰" in user:
            return {
                "syndrome": ["风燥伤肺证"],
                "treatment": ["宣肺止咳"],
                "formula": ["桑杏汤"],
                "herbs": ["甘草", "茯苓", "杏仁", "陈皮"],
            }
        if "胃脘胀痛" in user:
            return {
                "syndrome": ["肝胃不和证"],
                "treatment": ["和胃理气"],
                "formula": ["柴胡疏肝散"],
                "herbs": ["甘草", "茯苓", "杏仁", "白术"],
            }
        return {
            "syndrome": ["脾气虚证"],
            "treatment": ["健脾益气"],
            "formula": ["四君子汤"],
            "herbs": ["甘草", "茯苓", "白术"],
        }

    return handler


class _FixedEmbedder(Embedder):
    """Deterministic unit-vector embedder for testing Merge cosine threshold cleanly."""

    name = "fixed_unit_embedder"

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def embed(self, texts) -> np.ndarray:
        vecs = []
        for t in texts:
            chosen = [1.0, 0.0]
            for key, v in self.mapping.items():
                if key in t:
                    chosen = v
                    break
            arr = np.asarray(chosen, dtype=np.float32)
            nrm = float(np.linalg.norm(arr))
            vecs.append(arr / (nrm if nrm > 1e-12 else 1.0))
        return np.stack(vecs, axis=0)


# ---------------------------------------------------------------------------
# 1. Online Anti-Leakage & Hidden Rationale Blindness Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant_name", ("diffskill", "diffskill_programmatic"))
def test_diffskill_online_anti_leakage_and_zero_hidden_rationale(variant_name: str, tmp_path: Path):
    """Counterfactually mutating current/future gold.herbs and ALL hidden rationales must yield
    byte-for-byte identical persisted predictions up to step t, and predictions must be persisted
    on disk strictly BEFORE GoldStore.reveal() is called."""
    tr_cases, _, golds = _make_stream_dataset()
    t = 5  # After first batch (batch_size=4) has evolved!

    mut_future = dict(golds)
    for c in tr_cases[t:]:
        mut_future[c.case_id] = CaseGold(
            case_id=c.case_id,
            herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            raw_herbs=("附子", "乌头", "干姜", "细辛", "肉桂"),
            disease=("FUTURE_DIS",),
            syndrome=("FUTURE_SYN",),
            treatment=("FUTURE_TRT",),
            formula=("FUTURE_FRM",),
        )

    mut_rationale = {
        cid: CaseGold(
            case_id=g.case_id,
            herbs=g.herbs,
            raw_herbs=g.raw_herbs,
            disease=("MUTATED_DIS",),
            syndrome=("MUTATED_SYN",),
            treatment=("MUTATED_TRT",),
            formula=("MUTATED_FRM",),
        )
        for cid, g in golds.items()
    }

    class PersistCheckGoldStore(GoldStore):
        def __init__(self, g, pred_file: Path):
            super().__init__(g)
            self._pred_file = pred_file

        def reveal(self, case_id: str, *, require_persisted_file: Path | None = None) -> CaseGold:
            assert self._pred_file.exists()
            saved_ids = [
                json.loads(ln)["case_id"]
                for ln in self._pred_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert case_id in saved_ids, f"Gold revealed before prediction persisted for {case_id}!"
            return super().reveal(case_id, require_persisted_file=require_persisted_file)

    engine = OnlineEngine(fsync=False)
    p_orig = tmp_path / f"{variant_name}_orig.jsonl"
    p_fut = tmp_path / f"{variant_name}_fut.jsonl"
    p_rat = tmp_path / f"{variant_name}_rat.jsonl"

    ag_orig = build_diffskill_agent(variant_name, MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=4)
    ag_fut = build_diffskill_agent(variant_name, MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=4)
    ag_rat = build_diffskill_agent(variant_name, MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=4)

    engine.run(tr_cases, PersistCheckGoldStore(golds, p_orig), ag_orig, MemoryState(), p_orig, update=True, resume=False)
    engine.run(tr_cases, PersistCheckGoldStore(mut_future, p_fut), ag_fut, MemoryState(), p_fut, update=True, resume=False)
    engine.run(tr_cases, PersistCheckGoldStore(mut_rationale, p_rat), ag_rat, MemoryState(), p_rat, update=True, resume=False)

    orig_lines = p_orig.read_text(encoding="utf-8").splitlines()
    fut_lines = p_fut.read_text(encoding="utf-8").splitlines()
    assert orig_lines[: t + 1] == fut_lines[: t + 1], f"{variant_name} leaked step>={t} gold!"

    assert p_orig.read_bytes() == p_rat.read_bytes(), f"{variant_name} read hidden rationale!"
    assert ag_orig.export_snapshot() == ag_rat.export_snapshot()
    mem_txt = ag_rat.render_memory_text()
    for secret in ("MUTATED_DIS", "MUTATED_SYN", "MUTATED_TRT", "MUTATED_FRM", "SECRET_SYN_"):
        assert secret not in mem_txt


# ---------------------------------------------------------------------------
# 2. Hard Verbatim Source-Text Grounding Gate Tests
# ---------------------------------------------------------------------------


def test_trigger_grounding_gate_unit_and_agent_rejection(tmp_path: Path):
    """Every clause must appear verbatim in source EMR text (only whitespace & full/halfwidth punct
    normalized). Even 1 ungrounded clause must reject the proposal and increment rejected_ungrounded."""
    src = "主诉：咳嗽，痰白；夜间加重（2周）。舌淡红、苔薄白，脉浮滑。"

    # Exact & whitespace/full-halfwidth punctuation normalized -> PASS
    assert verify_trigger_grounding(SkillTrigger("all_of", ["咳嗽, 痰白", "苔薄白", "脉浮滑"]), src) is True
    assert verify_trigger_grounding(SkillTrigger("any_of", ["夜间加重(2周)", "舌淡红,苔薄白"]), src) is True
    assert match_trigger(SkillTrigger("all_of", ["咳嗽,痰白", "脉浮滑"]), src) is True
    assert match_trigger(SkillTrigger("all_of", ["咳嗽", "脉弦数"]), src) is False
    assert match_trigger(SkillTrigger("any_of", ["脉弦数", "脉浮滑"]), src) is True

    # Empty clauses or ANY 1 ungrounded clause (including synonyms/paraphrases) -> REJECT
    assert verify_trigger_grounding(SkillTrigger("all_of", []), src) is False
    assert verify_trigger_grounding(SkillTrigger("all_of", ["咳嗽", "痰黄黏稠"]), src) is False
    assert verify_trigger_grounding(SkillTrigger("any_of", ["咳嗽", "虚构症状"]), src) is False

    # End-to-end inside OnlineEngine + DiffSkillAgent: ungrounded proposal MUST be rejected & increment rejected_ungrounded
    tr_cases, _, golds = _make_stream_dataset()
    engine = OnlineEngine(fsync=False)
    ag_bad = build_diffskill_agent(
        "diffskill",
        MockRSkillLLM(handler=_make_diffskill_mock_handler(ungrounded=True)),
        batch_size=10,
    )
    engine.run(tr_cases, GoldStore(golds), ag_bad, MemoryState(), tmp_path / "ungrounded.jsonl", update=True, resume=False)
    assert ag_bad.library.audit_counters["proposed"] == 1
    assert ag_bad.library.audit_counters["rejected_ungrounded"] == 1
    assert ag_bad.library.audit_counters["accepted"] == 0
    assert ag_bad.memory_entry_count() == 0


# ---------------------------------------------------------------------------
# 3. Exact Hand-Calculated Programmatic Verifier Tests
# ---------------------------------------------------------------------------


def test_programmatic_verifier_exact_hand_calculations_and_rejections():
    """Verify support, trigger_precision, per-op cond_prob/base_rate/lift, and net_noncore_f1_gain
    match exact hand calculations to 1e-9, and invalid/sub-threshold candidates are rejected."""
    recs = _make_handcalc_records()
    cfg = VerifierConfig(
        min_support=3,
        min_add_lift=1.20,
        min_add_prob=0.30,
        min_suppress_prob=0.70,
        min_suppress_applied=2,
        min_replace_applied=2,
        core_threshold=0.40,
        top_k=15,
    )

    # (a) REPLACE(杏仁 -> 百部) on ["干咳少痰"] -> ACCEPTED with exact rational metrics
    sk_rep = DiffSkill(
        skill_id="DS001",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale(["肺阴亏虚证"], ["润肺止咳"], "百部代杏仁"),
        ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
    )
    ok_rep, st_rep, _ = verify_skill_candidate(sk_rep, recs, config=cfg, step=10)
    assert ok_rep is True
    assert st_rep.support == 4
    assert st_rep.positive_gain_count == 3
    assert st_rep.negative_or_zero_count == 1
    assert st_rep.trigger_precision == pytest.approx(0.75, abs=1e-9)
    assert st_rep.net_noncore_f1_gain == pytest.approx(0.25, abs=1e-9)
    assert st_rep.utility_score == pytest.approx(1.0, abs=1e-9)
    op_rep = st_rep.op_stats[0]
    assert op_rep.applied_count == 4
    assert op_rep.hit_count == 3
    assert op_rep.suppress_prob == pytest.approx(0.75, abs=1e-9)
    assert op_rep.suppress_base_rate == pytest.approx(0.50, abs=1e-9)
    assert op_rep.cond_prob == pytest.approx(0.75, abs=1e-9)
    assert op_rep.base_rate == pytest.approx(0.30, abs=1e-9)
    assert op_rep.lift == pytest.approx(2.5, abs=1e-9)
    assert op_rep.passed is True

    # (b) ADD(百部) on ["干咳少痰"] -> ACCEPTED with exact rational metrics
    sk_add = DiffSkill(
        skill_id="DS002",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale(["肺阴亏虚证"], ["润肺止咳"], "加百部"),
        ops=[SkillOp(op="ADD", to_herb="百部")],
    )
    ok_add, st_add, _ = verify_skill_candidate(sk_add, recs, config=cfg, step=10)
    assert ok_add is True
    assert st_add.support == 4
    assert st_add.trigger_precision == pytest.approx(0.75, abs=1e-9)
    assert st_add.net_noncore_f1_gain == pytest.approx(0.20, abs=1e-9)
    assert st_add.utility_score == pytest.approx(0.80, abs=1e-9)
    op_add = st_add.op_stats[0]
    assert op_add.applied_count == 4
    assert op_add.hit_count == 3
    assert op_add.cond_prob == pytest.approx(0.75, abs=1e-9)
    assert op_add.base_rate == pytest.approx(0.30, abs=1e-9)
    assert op_add.lift == pytest.approx(2.5, abs=1e-9)
    assert op_add.passed is True

    # (c) SUPPRESS(杏仁) on ["干咳少痰"]: op passes (3/4=0.75 >= 0.70, base=0.50, lift=1.5),
    #     BUT net_noncore_f1_gain = (3*(1/6) - 1/2) / 4 = 0.0 -> REJECTED by Condition 3!
    sk_sup_zero = DiffSkill(
        skill_id="DS003",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale([], [], "去杏仁"),
        ops=[SkillOp(op="SUPPRESS", from_herb="杏仁")],
    )
    ok_sz, st_sz, _ = verify_skill_candidate(sk_sup_zero, recs, config=cfg, step=10)
    assert ok_sz is False
    assert st_sz.op_stats[0].passed is True
    assert st_sz.op_stats[0].cond_prob == pytest.approx(0.75, abs=1e-9)
    assert st_sz.op_stats[0].base_rate == pytest.approx(0.50, abs=1e-9)
    assert st_sz.op_stats[0].lift == pytest.approx(1.5, abs=1e-9)
    assert st_sz.net_noncore_f1_gain == pytest.approx(0.0, abs=1e-9)

    # (d) Pure-FP SUPPRESS(石菖蒲) on 4 cases -> ACCEPTED with exact +1/6 net gain
    recs_with_scp = [
        RevealedDraftRecord(
            case_id=r.case_id,
            text=r.text,
            text_key=r.text_key,
            d0_herbs=(r.d0_herbs + ("石菖蒲",)) if r.case_id in {"c01", "c02", "c03", "c04"} else r.d0_herbs,
            gold_herbs=r.gold_herbs,
        )
        for r in recs
    ]
    sk_sup_ok = DiffSkill(
        skill_id="DS004",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale([], [], "勿加石菖蒲"),
        ops=[SkillOp(op="SUPPRESS", from_herb="石菖蒲")],
    )
    ok_so, st_so, _ = verify_skill_candidate(sk_sup_ok, recs_with_scp, config=cfg, step=10)
    # Before: d0_nc={杏仁, 陈皮, 石菖蒲} (len 3), inter=1 -> P=1/3, R=1/2 -> F1=2/5=0.4 on c01..c04
    # After:  edited_nc={杏仁, 陈皮} (len 2), inter=1 -> P=1/2, R=1/2 -> F1=0.5 on c01..c04 -> delta = +0.1!
    assert ok_so is True
    assert st_so.support == 4
    assert st_so.trigger_precision == pytest.approx(1.0, abs=1e-9)
    assert st_so.op_stats[0].cond_prob == pytest.approx(1.0, abs=1e-9)
    assert st_so.op_stats[0].base_rate == pytest.approx(1.0, abs=1e-9)
    assert st_so.op_stats[0].lift == pytest.approx(1.0, abs=1e-9)
    assert st_so.net_noncore_f1_gain == pytest.approx(0.10, abs=1e-9)
    assert st_so.utility_score == pytest.approx(0.40, abs=1e-9)

    # (e) Low-support rejection (support=2 < min_support=3)
    sk_low_sup = DiffSkill(
        skill_id="DS005",
        trigger=SkillTrigger("all_of", ["胃脘胀痛"]),
        rationale=SkillRationale([], [], "支持度不足"),
        ops=[SkillOp(op="ADD", to_herb="杏仁")],
    )
    ok_ls, st_ls, _ = verify_skill_candidate(sk_low_sup, recs, config=cfg, step=10)
    assert ok_ls is False and st_ls.support == 2

    # (f) Low-lift rejection (ADD herb with 0 hits -> cond_prob=0.0 < min_add_prob)
    sk_low_lift = DiffSkill(
        skill_id="DS006",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale([], [], "零命中"),
        ops=[SkillOp(op="ADD", to_herb="石菖蒲")],
    )
    ok_ll, st_ll, _ = verify_skill_candidate(sk_low_lift, recs, config=cfg, step=10)
    assert ok_ll is False and st_ll.op_stats[0].passed is False

    # (g) Verify ADD into a full 15-herb draft actually enters Top-15 by evicting tail
    full15 = [f"药{i}" for i in range(1, 16)]
    edited15, log15 = apply_ops_programmatically(full15, [SkillOp(op="ADD", to_herb="百部")], top_k=15)
    assert len(edited15) == 15 and "百部" in edited15 and "药15" not in edited15
    assert log15[0]["effect"] == "added_evicted_tail"

    # (h) Verify residual diff pairs same-category candidates via herb_info map
    diff = compute_residual_diff(
        ["甘草", "杏仁", "石菖蒲"],
        ["甘草", "百部"],
        herb_categories={"杏仁": {"化痰止咳平喘药"}, "百部": {"化痰止咳平喘药"}, "石菖蒲": {"开窍药"}},
        core_herbs={"甘草"},
    )
    assert diff["missed_herbs"] == ["百部"]
    assert diff["false_positive_herbs"] == ["杏仁", "石菖蒲"]
    assert len(diff["same_category_replace_candidates"]) == 1
    assert diff["same_category_replace_candidates"][0]["from_herb"] == "杏仁"
    assert diff["same_category_replace_candidates"][0]["to_herb"] == "百部"


# ---------------------------------------------------------------------------
# 4. Snapshot Save/Reload Byte-for-Byte Equivalence & Token Budget Slicing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant_name", ("diffskill", "diffskill_programmatic"))
def test_diffskill_snapshot_save_reload_equivalence_and_token_budget_slicing(variant_name: str, tmp_path: Path):
    """Saving a snapshot, reloading into a fresh agent, and running frozen eval yields
    byte-for-byte identical predictions; `slice_by_token_budget` selects highest-utility skills."""
    tr_cases, va_cases, golds = _make_stream_dataset()
    engine = OnlineEngine(fsync=False)
    mem = MemoryState()

    ag = build_diffskill_agent(variant_name, MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=10)
    engine.run(tr_cases, GoldStore(golds), ag, mem, tmp_path / f"{variant_name}_tr.jsonl", update=True, resume=False)
    assert ag.memory_entry_count() == 1

    snap_path = tmp_path / f"{variant_name}_step10.json"
    snap = ag.save_snapshot(snap_path, step=len(tr_cases))
    assert snap["method"] == variant_name and snap["entry_count"] == 1

    ag.set_eval_mode(True)
    ag_reloaded = build_diffskill_agent(
        variant_name, MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=10
    )
    ag_reloaded.load_snapshot_file(snap_path)
    ag_reloaded.set_eval_mode(True)

    ev1 = tmp_path / f"{variant_name}_ev1.jsonl"
    ev2 = tmp_path / f"{variant_name}_ev2.jsonl"
    preds1, _ = engine.run(va_cases, GoldStore(golds), ag, mem, ev1, update=False, resume=False)
    preds2, _ = engine.run(va_cases, GoldStore(golds), ag_reloaded, mem, ev2, update=False, resume=False)
    assert ev1.read_bytes() == ev2.read_bytes()
    assert "百部" in preds1["v01"].herbs and "杏仁" not in preds1["v01"].herbs

    # Token-budget slicing sorts strictly by descending utility_score
    lib = DiffSkillLibrary()
    for sid, util in (("DS001", 0.20), ("DS002", 1.50), ("DS003", 0.80)):
        sk = DiffSkill(
            skill_id=sid,
            trigger=SkillTrigger("all_of", ["干咳少痰"]),
            rationale=SkillRationale(["肺阴虚"], ["润肺"], f"说明{sid}"),
            ops=[SkillOp(op="ADD", to_herb="百部")],
        )
        sk.stats.utility_score = util
        sk.stats.support = 5
        lib.add(sk)
    ordered = lib.active_skills()
    assert [s.skill_id for s in ordered] == ["DS002", "DS003", "DS001"]

    # Budget enough for exactly 2 skills should pick DS002 and DS003 (highest utility!)
    from rskill.baselines import estimate_tokens

    tok_top2 = estimate_tokens(ordered[0].render_text()) + estimate_tokens(ordered[1].render_text())
    sliced = lib.slice_by_token_budget(tok_top2)
    assert [s.skill_id for s in sliced] == ["DS002", "DS003"]
    assert lib.slice_by_token_budget(0) == []


# ---------------------------------------------------------------------------
# 5. Library Maintenance (Merge / Contrastive Split / Prune) & All 5 Ablations
# ---------------------------------------------------------------------------


def test_diffskill_maintenance_merge_split_refine_and_prune():
    """Verify Merge (identical ops + high embedding sim), Contrastive Split/Refine (positive vs
    negative split triggers LLM refinement with grounding + verifier improvement), and Prune."""
    recs = _make_handcalc_records()

    # --- (A) MERGE: two skills with identical ops & high embedding cosine ---
    emb = _FixedEmbedder({"干咳少痰": [1.0, 0.0], "咽痒": [0.99, 0.14]})
    ag_m = DiffSkillAgent(MockRSkillLLM(), embedder=emb, merge_sim_threshold=0.80)
    ag_m.revealed_records = recs
    ag_m.steps_seen = 10

    s1 = DiffSkill(
        skill_id="DS001",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale(["肺阴虚"], ["润肺"], "干咳少痰百部代杏仁"),
        ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
        prototypes=["c01", "c02"],
    )
    s2 = DiffSkill(
        skill_id="DS002",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale(["肺阴虚"], ["润肺"], "咽痒干咳百部代杏仁"),
        ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
        prototypes=["c02", "c03", "c04"],
    )
    ag_m.library.add(s1)
    ag_m.library.add(s2)
    maint = ag_m.run_maintenance()
    assert maint["merged"] == 1
    assert ag_m.memory_entry_count() == 1
    assert ag_m.library.audit_counters["merged"] == 1
    # Prototypes merged & capped at <= 3
    assert len(ag_m.library.active_skills()[0].prototypes) <= 3
    assert "c03" in ag_m.library.active_skills()[0].prototypes

    # --- (B) CONTRASTIVE SPLIT/REFINE: >=2 positive & >=2 negative/zero cases -> refined trigger ---
    # Construct 6 revealed cases matching broad trigger ["咳嗽"]:
    #   3 positive cases have "咳嗽" + "咽痒" (need 百部 instead of 杏仁, delta=+0.5)
    #   3 negative cases have "咳嗽" + "痰黄" (gold keeps 杏仁, delta=-0.5 -> mean=0.0, prec=0.50 < 0.60!)
    #   4 background cases for core herbs (甘草, 茯苓)
    split_recs = [
        RevealedDraftRecord("p1", "主诉：咳嗽伴咽痒3天。", text_key("p1"), ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "百部", "陈皮")),
        RevealedDraftRecord("p2", "主诉：咳嗽伴咽痒5天。", text_key("p2"), ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "百部", "陈皮")),
        RevealedDraftRecord("p3", "主诉：咳嗽伴咽痒1周。", text_key("p3"), ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "百部", "陈皮")),
        RevealedDraftRecord("n1", "主诉：咳嗽伴痰黄3天。", text_key("n1"), ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "杏仁", "桔梗")),
        RevealedDraftRecord("n2", "主诉：咳嗽伴痰黄5天。", text_key("n2"), ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "杏仁", "桔梗")),
        RevealedDraftRecord("n3", "主诉：咳嗽伴痰黄1周。", text_key("n3"), ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "杏仁", "桔梗")),
        RevealedDraftRecord("b1", "主诉：纳呆乏力1月。", text_key("b1"), ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术")),
        RevealedDraftRecord("b2", "主诉：纳呆乏力2月。", text_key("b2"), ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术")),
        RevealedDraftRecord("b3", "主诉：纳呆乏力3月。", text_key("b3"), ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术")),
        RevealedDraftRecord("b4", "主诉：纳呆乏力4月。", text_key("b4"), ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术")),
    ]

    def refine_handler(messages, task, sample_id):
        if task.endswith("_contrastive_refine"):
            return {
                "source_case_id": "p1",
                "trigger": {"logic": "all_of", "clauses": ["咳嗽", "咽痒"]},
                "reason": "限定咽痒排除痰黄反例",
            }
        return {"herbs": ["甘草", "茯苓"]}

    ag_s = DiffSkillAgent(
        MockRSkillLLM(handler=refine_handler),
        split_min_pos=2,
        split_min_neg=2,
        split_precision_threshold=0.60,
    )
    ag_s.revealed_records = split_recs
    ag_s.steps_seen = 10
    broad_skill = DiffSkill(
        skill_id="DS001",
        trigger=SkillTrigger("all_of", ["咳嗽"]),
        rationale=SkillRationale(["风燥证"], ["润肺"], "百部代杏仁"),
        ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
    )
    ag_s.library.add(broad_skill)
    m_res = ag_s.run_maintenance()
    assert m_res["split_refined"] == 1
    assert m_res["retired"] == 0
    assert ag_s.library.audit_counters["split_refined"] == 1
    refined = ag_s.library.active_skills()[0]
    assert refined.trigger.clauses == ["咳嗽", "咽痒"]
    assert refined.stats.trigger_precision == pytest.approx(1.0, abs=1e-9)
    assert refined.stats.net_noncore_f1_gain == pytest.approx(0.5, abs=1e-9)

    # --- (C) PRUNE / RETIRE: negative-gain skill retired to retired_skills ---
    ag_p = DiffSkillAgent(MockRSkillLLM())
    ag_p.revealed_records = recs
    ag_p.steps_seen = 10
    bad_skill = DiffSkill(
        skill_id="DS099",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale([], [], "负增益退库测试"),
        ops=[SkillOp(op="ADD", to_herb="石菖蒲")],  # Never in gold -> strictly negative gain!
    )
    ag_p.library.add(bad_skill)
    p_res = ag_p.run_maintenance()
    assert p_res["retired"] == 1
    assert ag_p.memory_entry_count() == 0
    assert len(ag_p.library.retired_skills) == 1
    assert ag_p.library.retired_skills[0].skill_id == "DS099"
    assert ag_p.library.retired_skills[0].active is False
    assert "non_positive_gain" in ag_p.library.retired_skills[0].retire_reason


def test_diffskill_all_variants_and_5_ablations(tmp_path: Path):
    """Test all 6 registered DiffSkill configs (2 main variants + 5 ablations):
    1. diffskill_add_only: filters out REPLACE/SUPPRESS, keeps only ADD;
    2. diffskill_no_verify: accepts unverified grounded proposals that verifier would reject;
    3. diffskill_no_trigger: applies active skills globally even when trigger doesn't match;
    4. diffskill_proto: attaches 1-3 prototype (x, y) cases with ZERO hidden rationale leakage
       even on adversarial MemoryState(include_rationale=True);
    5. diffskill_programmatic: 0 secondary LLM calls (and 0 total LLM calls with d0_cache JSONL).
    """
    assert set(DIFFSKILL_METHODS) == {
        "diffskill",
        "diffskill_proto",
        "diffskill_add_only",
        "diffskill_no_verify",
        "diffskill_no_trigger",
        "diffskill_programmatic",
    }
    assert len(DIFFSKILL_VARIANT_CONFIGS) == 6

    tr_cases, va_cases, golds = _make_stream_dataset()
    engine = OnlineEngine(fsync=False)

    # 1. diffskill_add_only: only ADD survives from a proposal containing REPLACE + ADD
    ag_add = build_evolving_method(
        "diffskill_add_only", MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=10
    )
    engine.run(tr_cases, GoldStore(golds), ag_add, MemoryState(), tmp_path / "add_only.jsonl", update=True, resume=False)
    assert ag_add.memory_entry_count() == 1
    assert all(op.op == "ADD" for op in ag_add.library.active_skills()[0].ops)

    # 2. diffskill_no_verify: accepts a grounded zero-gain proposal that standard diffskill rejects
    def bad_op_proposer(messages, task, sample_id):
        if task.endswith("_propose"):
            return {
                "proposals": [
                    {
                        "action": "CREATE",
                        "source_case_id": "c01",
                        "trigger": {"logic": "all_of", "clauses": ["干咳少痰"]},
                        "rationale": {"syndrome": ["肺热"], "treatment": ["清肺"], "explanation": "坏技能"},
                        "ops": [{"op": "ADD", "to_herb": "石菖蒲", "reason": "无效加药"}],
                    }
                ]
            }
        return _make_diffskill_mock_handler()(messages, task, sample_id)

    ag_strict = build_diffskill_agent("diffskill", MockRSkillLLM(handler=bad_op_proposer), batch_size=10)
    ag_nover = build_diffskill_agent("diffskill_no_verify", MockRSkillLLM(handler=bad_op_proposer), batch_size=10)
    engine.run(tr_cases, GoldStore(golds), ag_strict, MemoryState(), tmp_path / "strict.jsonl", update=True, resume=False)
    engine.run(tr_cases, GoldStore(golds), ag_nover, MemoryState(), tmp_path / "nover.jsonl", update=True, resume=False)
    assert ag_strict.memory_entry_count() == 0 and ag_strict.library.audit_counters["rejected_verifier"] == 1
    assert ag_nover.memory_entry_count() == 1

    # 3. diffskill_no_trigger: applies skill globally even to non-matching case v03 ("纳呆腹胀")
    ag_notrig = build_diffskill_agent(
        "diffskill_no_trigger", MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=10
    )
    mem_nt = MemoryState()
    engine.run(tr_cases, GoldStore(golds), ag_notrig, mem_nt, tmp_path / "nt_tr.jsonl", update=True, resume=False)
    # Manually add a verified skill with trigger ["干咳少痰"] to verify global firing on v03
    ag_notrig.library.skills = [
        DiffSkill(
            skill_id="DS001",
            trigger=SkillTrigger("all_of", ["干咳少痰"]),
            rationale=SkillRationale(["肺阴虚"], ["润肺"], "百部"),
            ops=[SkillOp(op="ADD", to_herb="百部")],
        )
    ]
    pred_v03 = ag_notrig.predict(va_cases[2], mem_nt)  # v03 does NOT mention 干咳少痰
    assert pred_v03.meta["triggered_skill_ids"] == ["DS001"]

    # 4. diffskill_proto: injects 1..3 prototypes (x, y) and leaks ZERO hidden rationale even on adversarial memory
    captured_prompts: list[str] = []

    def cap_handler(messages, task, sample_id):
        if task.endswith("_apply"):
            captured_prompts.append(messages[-1]["content"])
        return _make_diffskill_mock_handler()(messages, task, sample_id)

    ag_proto = build_diffskill_agent("diffskill_proto", MockRSkillLLM(handler=cap_handler), batch_size=10)
    mem_tr = MemoryState()
    engine.run(tr_cases, GoldStore(golds), ag_proto, mem_tr, tmp_path / "proto_tr.jsonl", update=True, resume=False)
    assert ag_proto.memory_entry_count() == 1

    # Adversarial eval memory containing hidden rationales
    mem_adv = MemoryState()
    for c in tr_cases:
        mem_adv.add(c, golds[c.case_id], include_rationale=True)

    ag_proto.set_eval_mode(True)
    pred_p1 = ag_proto.predict(va_cases[0], mem_adv)
    assert pred_p1.ok
    assert 1 <= len(pred_p1.meta["prototype_case_ids"]) <= 3
    assert len(captured_prompts) == 1
    prompt_txt = captured_prompts[0]
    assert "[原型病例" in prompt_txt
    assert "百部" in prompt_txt
    for secret_prefix in ("SECRET_DIS_", "SECRET_SYN_", "SECRET_TRT_", "SECRET_FRM_"):
        assert secret_prefix not in prompt_txt

    # 5. diffskill_programmatic: 0 secondary LLM calls; with pre-loaded d0_cache JSONL -> 0 LLM calls total!
    d0_jsonl = tmp_path / "d0_cache.jsonl"
    d0_lines = [
        Prediction(
            case_id=c.case_id,
            herbs=["甘草", "茯苓", "杏仁", "陈皮"],
            syndrome=["风燥伤肺证"],
            treatment=["宣肺止咳"],
            formula=["桑杏汤"],
            ok=True,
        ).to_dict()
        for c in va_cases
    ]
    d0_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in d0_lines) + "\n", encoding="utf-8")
    loaded_d0 = load_d0_cache_jsonl(d0_jsonl)
    assert len(loaded_d0) == len(va_cases)

    # First check programmatic WITHOUT d0_cache: exactly 1 LLM call per case (d0 only, 0 apply calls)
    llm_prog_live = MockRSkillLLM(handler=_make_diffskill_mock_handler())
    ag_prog_live = build_diffskill_agent("diffskill_programmatic", llm_prog_live, batch_size=10)
    ag_prog_live.library = ag_proto.library
    pred_live = ag_prog_live.predict(va_cases[0], mem_tr)
    assert pred_live.ok and pred_live.meta["secondary_llm_called"] is False
    assert len(llm_prog_live.calls) == 1 and llm_prog_live.calls[0]["task"].endswith("_d0")
    assert "百部" in pred_live.herbs and "杏仁" not in pred_live.herbs

    # Second check programmatic WITH d0_cache: 0 LLM calls total!
    llm_prog_cached = MockRSkillLLM(handler=_make_diffskill_mock_handler())
    ag_prog_cached = build_diffskill_agent(
        "diffskill_programmatic", llm_prog_cached, d0_cache=loaded_d0, batch_size=10
    )
    ag_prog_cached.library = ag_proto.library
    pred_cached = ag_prog_cached.predict(va_cases[0], mem_tr)
    assert pred_cached.ok and pred_cached.meta["secondary_llm_called"] is False
    assert len(llm_prog_cached.calls) == 0
    assert pred_cached.herbs == ["甘草", "茯苓", "百部", "陈皮"]
    assert any(op["op"] == "REPLACE" and op["to_herb"] == "百部" for op in pred_cached.meta["applied_ops"])


def test_stage8_priority_order_zero_leakage_and_resume(tmp_path: Path):
    """Verify Stage 8 is wired strictly after Stage 7 in RESUME_PRIORITY_STAGES, generates
    label-blind d0 drafts invariant to gold mutation, supports crash-resume, and loads cleanly
    into DiffSkillAgent via load_d0_cache_jsonl."""
    import argparse
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_p1_exp_mod", ROOT / "scripts" / "run_p1_experiment.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    stage_names = [s[0] for s in mod.RESUME_PRIORITY_STAGES]
    assert stage_names[-2:] == ["stage7_low_budget_llm", "stage8_train_d0_drafts"]

    tr_cases, _, golds = _make_stream_dataset()
    train_by_id = {c.case_id: c for c in tr_cases}
    manifest = {"doctors": {"doc_1": {"train_case_ids": [c.case_id for c in tr_cases], "val_case_ids": []}}}
    args = argparse.Namespace(
        mock=True,
        base_url="http://127.0.0.1:3425/v1",
        model="workbuddy-ai/deepseek-v4.1-flash",
        max_tokens=1024,
        eval_workers=1,
    )

    out1 = tmp_path / "s8_orig"
    out2 = tmp_path / "s8_mut"
    res1 = mod._run_stage8_train_d0_drafts(
        ["doc_1"], 6, manifest=manifest, train_by_id=train_by_id, gc_golds=golds, out_dir=out1, norm=HerbNormalizer(), args=args
    )
    assert res1["diffskill_executed"] is False
    assert res1["judge_skipped"] is True
    assert res1["opencode_disabled"] is True
    assert res1["total_cases"] == 6 and res1["total_ok"] == 6

    # Counterfactual mutation of ALL train gold herbs & hidden rationales -> byte-identical d0 JSONL!
    mut_golds = {
        cid: CaseGold(cid, ("附子", "乌头"), ("附子", "乌头"), ("MUT_D",), ("MUT_S",), ("MUT_T",), ("MUT_F",))
        for cid in golds
    }
    mod._run_stage8_train_d0_drafts(
        ["doc_1"], 6, manifest=manifest, train_by_id=train_by_id, gc_golds=mut_golds, out_dir=out2, norm=HerbNormalizer(), args=args
    )
    f1 = out1 / "d0_drafts" / "doc_1_train6_d0.jsonl"
    f2 = out2 / "d0_drafts" / "doc_1_train6_d0.jsonl"
    assert f1.exists() and f1.read_bytes() == f2.read_bytes()

    # Load into DiffSkillAgent via load_d0_cache_jsonl -> 0 extra LLM calls on cached train cases!
    loaded = load_d0_cache_jsonl(f1)
    assert len(loaded) == 6
    llm_zero = MockRSkillLLM()
    ag = build_diffskill_agent("diffskill_programmatic", llm_zero, d0_cache=loaded)
    p0 = ag.predict(tr_cases[0], MemoryState())
    assert p0.ok and len(llm_zero.calls) == 0

    # Resume call on out1 must make 0 new calls
    res_resume = mod._run_stage8_train_d0_drafts(
        ["doc_1"], 6, manifest=manifest, train_by_id=train_by_id, gc_golds=golds, out_dir=out1, norm=HerbNormalizer(), args=args
    )
    assert res_resume["per_doctor"]["doc_1"]["n_persisted"] == 6

