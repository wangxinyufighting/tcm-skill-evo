"""Comprehensive offline unit tests for P3 DiffSkill (zero API / zero network).

Covers:
  1. Online anti-leakage & zero hidden-rationale blindness (counterfactual mutation).
  2. Fix 1: Out-of-sample (OOS) verification, REFINE union exclusion, dual in_sample/out_of_sample
     SkillStats separation, and cold-start pending_validation_pool promotion & expiry.
  3. Fix 2: Exact Wilson 95% confidence lower bound math, small-sample rejection vs point-estimate
     ablation switch, and base_fp_rate == 1.0 boundary handling for ADD / SUPPRESS / REPLACE.
  4. Fix 3: Atomic trigger length gate (2..8 prompt, >10 / <2 rejected), strict verbatim source
     grounding (never relaxed by synonyms), and cacheable TriggerSynonymTable + LLM expansion.
  5. Fix 4: Per-batch diagnostic telemetry (`batch_diagnostics`) exact accounting & persistence.
  6. Snapshot save/reload equivalence, token-budget slicing, library maintenance (Merge / Split /
     Prune strictly OOS), all 6 variants/ablations, Stage 8, and Stage 9 smoke integration.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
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
from rskill.llm import LLMResponse, MockRSkillLLM
from rskill.methods import (
    DEFAULT_SYNONYM_TABLE_PATH,
    DIFFSKILL_METHODS,
    DIFFSKILL_VARIANT_CONFIGS,
    WILSON_Z_95,
    DiffSkill,
    DiffSkillAgent,
    DiffSkillLibrary,
    Embedder,
    RevealedDraftRecord,
    SkillOp,
    SkillRationale,
    SkillTrigger,
    TfidfSVDEmbedder,
    TriggerSynonymTable,
    VerifierConfig,
    apply_ops_programmatically,
    build_diffskill_agent,
    build_evolving_method,
    compute_residual_diff,
    expand_synonym_table_with_llm,
    load_d0_cache_jsonl,
    match_trigger,
    verify_skill_candidate,
    verify_trigger_grounding,
    wilson_lower_bound,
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


def _make_two_batch_stream(batch_size: int = 20) -> tuple[list[CaseInput], list[CaseInput], dict[str, CaseGold]]:
    """Build a 2-batch (2 * batch_size) clean train stream + 3-case val set where the dry-cough
    pattern (`干咳少痰`: REPLACE 杏仁->百部) holds consistently in BOTH batch 1 and batch 2 so
    cold-start proposals from batch 1 get validated & promoted strictly OOS on batch 2 (5/5 hits,
    Wilson 95% LB = 0.5655 > 0.50, base_fp_rate = 5/12 = 0.4167 < 0.5655, add base_rate = 5/20 = 0.25,
    add LB = 0.5655, lift = 2.26 >= 1.20)."""
    tr_cases: list[CaseInput] = []
    golds: dict[str, CaseGold] = {}

    for b in (1, 2):
        for i in range(1, batch_size + 1):
            cid = f"b{b}_{i:02d}"
            if i <= 5:
                txt = f"主诉：干咳少痰{i}天，咽痒，舌淡苔薄白，第{b}批。"
                gold_h = ("甘草", "茯苓", "百部", "陈皮")
            elif i <= 12:
                txt = f"主诉：胃脘胀痛{i}天，纳差，苔白腻，第{b}批。"
                gold_h = ("甘草", "茯苓", "杏仁", "白术")
            else:
                txt = f"主诉：纳呆便溏{i}天，乏力，舌淡胖，第{b}批。"
                gold_h = ("甘草", "茯苓", "白术")
            tr_cases.append(CaseInput(cid, txt, text_key(txt), "train", "doc_1", f"pg_{cid}"))
            golds[cid] = CaseGold(
                case_id=cid,
                herbs=gold_h,
                raw_herbs=gold_h,
                disease=(f"SECRET_DIS_{cid}",),
                syndrome=(f"SECRET_SYN_{cid}",),
                treatment=(f"SECRET_TRT_{cid}",),
                formula=(f"SECRET_FRM_{cid}",),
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


def _make_diffskill_mock_handler(
    *,
    ungrounded: bool = False,
    long_clause: bool = False,
    propose_only_batch1: bool = True,
):
    """Deterministic task-aware MockRSkillLLM handler for DiffSkill."""
    propose_calls = {"n": 0}

    def handler(messages: list[dict[str, str]], task: str, sample_id: str) -> dict[str, Any]:
        user = messages[-1]["content"]
        if task.endswith("_propose"):
            propose_calls["n"] += 1
            if propose_only_batch1 and propose_calls["n"] > 1:
                return {"proposals": []}
            if long_clause:
                clauses = ["干咳少痰1天,咽痒,舌淡苔薄白"]  # > 10 normalized chars, verbatim in b1_01!
            elif ungrounded:
                clauses = ["干咳少痰", "幻觉症状"]
            else:
                clauses = ["干咳少痰"]
            return {
                "proposals": [
                    {
                        "action": "CREATE",
                        "target_skill_id": "",
                        "source_case_id": "b1_01",
                        "trigger": {"logic": "all_of", "clauses": clauses},
                        "rationale": {
                            "syndrome": ["肺阴亏虚证"],
                            "treatment": ["润肺止咳"],
                            "explanation": "该医生遇干咳少痰偏好以百部替代杏仁。",
                        },
                        "base_formula": ["止嗽散"],
                        "ops": [
                            {"op": "REPLACE", "from_herb": "杏仁", "to_herb": "百部", "reason": "同为止咳平喘药"},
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


class _ReplySequenceLLM:
    """Tiny scripted JSON client used to audit retry protocol parameters offline."""

    def __init__(self, replies: list[LLMResponse]):
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def chat_json(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if not self.replies:
            raise AssertionError("unexpected extra JSON request")
        return self.replies.pop(0)


# ---------------------------------------------------------------------------
# 1. Online Anti-Leakage & Hidden Rationale Blindness Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant_name", ("diffskill", "diffskill_programmatic"))
def test_diffskill_online_anti_leakage_and_zero_hidden_rationale(variant_name: str, tmp_path: Path):
    """Counterfactually mutating current/future gold.herbs and ALL hidden rationales must yield
    byte-for-byte identical persisted predictions up to step t, and predictions must be persisted
    on disk strictly BEFORE GoldStore.reveal() is called."""
    tr_cases, _, golds = _make_two_batch_stream(batch_size=10)
    t = 12  # After batch 1 has evolved!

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

    ag_orig = build_diffskill_agent(variant_name, MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=10)
    ag_fut = build_diffskill_agent(variant_name, MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=10)
    ag_rat = build_diffskill_agent(variant_name, MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=10)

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
# 2. Fix 1 Tests: Strict Out-of-Sample Verification, Dual Stats, & Pending Pool
# ---------------------------------------------------------------------------


def test_oos_verification_eliminates_in_sample_bias_and_splits_stats(tmp_path: Path):
    """A skill that looks great ONLY in its proposal batch (in-sample) but has zero/negative
    gain on previous OOS batches MUST NEVER be accepted; `_reverify_all()` strictly excludes
    `source_batch_case_ids`; REFINE unions old & current batch IDs; and `SkillStats` accurately
    separates `out_of_sample` vs `in_sample`."""
    # Batch 1 (OOS for batch-2 proposals): "耳鸣" cases keep 杏仁 in gold (so REPLACE 杏仁->百部 hurts!).
    # Batch 2 (proposal batch): "耳鸣" cases have 百部 instead of 杏仁 (looks 100% perfect in-sample!).
    tr_cases: list[CaseInput] = []
    golds: dict[str, CaseGold] = {}
    for b in (1, 2):
        for i in range(1, 21):
            cid = f"b{b}_{i:02d}"
            if i <= 5:
                txt = f"主诉：耳鸣{i}天，头晕，第{b}批。"
                # Batch 1 (OOS): 杏仁 IS in gold, 百部 is NOT -> skill HURTS on OOS!
                # Batch 2 (in-sample): 百部 IS in gold, 杏仁 is NOT -> skill looks +0.5 in-sample!
                gold_h = ("甘草", "茯苓", "杏仁", "陈皮") if b == 1 else ("甘草", "茯苓", "百部", "陈皮")
            elif i <= 10:
                txt = f"主诉：干咳少痰{i}天，咽痒，第{b}批。"
                # Genuine pattern in BOTH batch 1 and batch 2!
                gold_h = ("甘草", "茯苓", "百部", "陈皮")
            elif i <= 16:
                txt = f"主诉：胃脘胀痛{i}天，纳差，第{b}批。"
                gold_h = ("甘草", "茯苓", "杏仁", "白术")
            else:
                txt = f"主诉：纳呆便溏{i}天，乏力，第{b}批。"
                gold_h = ("甘草", "茯苓", "白术")
            tr_cases.append(CaseInput(cid, txt, text_key(txt), "train", "doc_1", f"pg_{cid}"))
            golds[cid] = CaseGold(cid, gold_h, gold_h)

    propose_call = {"n": 0}

    def handler(messages, task, sample_id):
        user = messages[-1]["content"]
        if task.endswith("_propose"):
            propose_call["n"] += 1
            if propose_call["n"] == 1:
                return {"proposals": []}
            # Batch 2 proposes BOTH the spurious "耳鸣" skill AND the genuine "干咳少痰" skill
            return {
                "proposals": [
                    {
                        "action": "CREATE",
                        "source_case_id": "b2_01",
                        "trigger": {"logic": "all_of", "clauses": ["耳鸣"]},
                        "rationale": {"syndrome": ["虚构证"], "treatment": ["虚构法"], "explanation": "仅样本内过拟合"},
                        "ops": [{"op": "REPLACE", "from_herb": "杏仁", "to_herb": "百部"}],
                    },
                    {
                        "action": "CREATE",
                        "source_case_id": "b2_06",
                        "trigger": {"logic": "all_of", "clauses": ["干咳少痰"]},
                        "rationale": {"syndrome": ["肺阴虚"], "treatment": ["润肺"], "explanation": "跨批次稳定规律"},
                        "ops": [{"op": "REPLACE", "from_herb": "杏仁", "to_herb": "百部"}],
                    },
                ]
            }
        if "耳鸣" in user or "干咳少痰" in user:
            return {"herbs": ["甘草", "茯苓", "杏仁", "陈皮"]}
        if "胃脘胀痛" in user:
            return {"herbs": ["甘草", "茯苓", "杏仁", "白术"]}
        return {"herbs": ["甘草", "茯苓", "白术"]}

    ag = build_diffskill_agent("diffskill_programmatic", MockRSkillLLM(handler=handler), batch_size=20)
    engine = OnlineEngine(fsync=False)
    engine.run(tr_cases, GoldStore(golds), ag, MemoryState(), tmp_path / "oos.jsonl", update=True, resume=False)

    # Spurious "耳鸣" skill MUST be rejected despite 5/5 in-sample perfection; genuine "干咳少痰" accepted!
    active = ag.library.active_skills()
    assert len(active) == 1
    sk = active[0]
    assert sk.trigger.clauses == ["干咳少痰"]
    assert sk.source_batch_id == 2
    assert len(sk.source_batch_case_ids) == 20
    assert all(cid.startswith("b2_") for cid in sk.source_batch_case_ids)
    assert sk.source_case_ids == ["b2_06"]

    # Dual stats separation: OOS computed ONLY on batch 1 (5 matches), in-sample ONLY on batch 2 (5 matches)
    assert sk.stats.support == 5
    assert sk.stats.in_sample_support == 5
    assert sk.stats.trigger_precision == pytest.approx(1.0, abs=1e-9)
    assert sk.stats.in_sample_trigger_precision == pytest.approx(1.0, abs=1e-9)
    assert sk.stats.net_noncore_f1_gain > 0.0
    assert sk.stats.in_sample_net_noncore_f1_gain > 0.0
    st_dict = sk.stats.to_dict()
    assert st_dict["out_of_sample"]["support"] == 5
    assert st_dict["in_sample"]["support"] == 5

    # Verify _reverify_all strictly excludes source_batch_case_ids even when in-sample batch is corrupted
    for r in ag.revealed_records:
        if r.case_id.startswith("b2_"):
            r.gold_herbs = ("甘草", "茯苓", "杏仁", "陈皮")  # corrupt in-sample batch!
    ag._reverify_all()
    assert sk.stats.support == 5  # OOS support unchanged (still strictly batch 1!)
    assert sk.stats.net_noncore_f1_gain > 0.0  # OOS gain unaffected by in-sample corruption!
    assert sk.stats.in_sample_net_noncore_f1_gain < 0.0  # in-sample reflects batch 2 corruption!

    # Direct unit test of REFINE unioning source_batch_case_ids (old batch + current batch excluded!)
    b1_ids = [f"b1_{i:02d}" for i in range(1, 21)]
    b2_ids = [f"b2_{i:02d}" for i in range(1, 21)]
    sk.source_batch_case_ids = list(b1_ids)
    # If REFINE fires in batch 2, excluding union(b1_ids, b2_ids) leaves 0 OOS records!
    ok_ref, st_ref, _ = verify_skill_candidate(
        sk,
        ag.revealed_records,
        config=ag.verifier_config,
        exclude_case_ids=set(b1_ids) | set(b2_ids),
    )
    assert ok_ref is False and st_ref.support == 0 and st_ref.reject_reason == "low_support"


def test_cold_start_pending_validation_pool_promotion_and_expiry(tmp_path: Path):
    """Batch 1 (cold start, 0 prior OOS cases) must place grounded proposals into
    `pending_validation_pool` (NOT active library). Batch 2 validates strictly OOS (excluding
    batch 1) and promotes qualified candidates; candidates staying < min_support for
    `pending_max_wait_batches` subsequent batches expire cleanly as `rejected_low_support`."""
    tr_cases, _, golds = _make_two_batch_stream(batch_size=20)
    # Add 3 more background batches (batches 3, 4, 5) with NO "稀见症状" to test expiry
    for b in (3, 4, 5):
        for i in range(1, 21):
            cid = f"b{b}_{i:02d}"
            txt = f"主诉：纳呆便溏{i}天，乏力，第{b}批。"
            gold_h = ("甘草", "茯苓", "白术")
            tr_cases.append(CaseInput(cid, txt, text_key(txt), "train", "doc_1", f"pg_{cid}"))
            golds[cid] = CaseGold(cid, gold_h, gold_h)

    # Inject a rare symptom into b1_20 only
    tr_cases[19] = CaseInput("b1_20", "主诉：稀见奇症1天，纳呆乏力。", text_key("b1_20_rare"), "train", "doc_1", "pg_b1_20")

    propose_n = {"n": 0}

    def handler(messages, task, sample_id):
        if task.endswith("_propose"):
            propose_n["n"] += 1
            if propose_n["n"] == 1:
                return {
                    "proposals": [
                        {
                            "action": "CREATE",
                            "source_case_id": "b1_01",
                            "trigger": {"logic": "all_of", "clauses": ["干咳少痰"]},
                            "rationale": {"syndrome": ["肺阴虚"], "treatment": ["润肺"], "explanation": "百部代杏仁"},
                            "ops": [{"op": "REPLACE", "from_herb": "杏仁", "to_herb": "百部"}, {"op": "ADD", "to_herb": "石菖蒲"}],
                        },
                        {
                            "action": "CREATE",
                            "source_case_id": "b1_20",
                            "trigger": {"logic": "all_of", "clauses": ["稀见奇症"]},
                            "rationale": {"syndrome": ["奇证"], "treatment": ["奇法"], "explanation": "稀见"},
                            "ops": [{"op": "ADD", "to_herb": "百部"}],
                        },
                    ]
                }
            return {"proposals": []}
        return _make_diffskill_mock_handler()(messages, task, sample_id)

    vcfg = VerifierConfig(pending_max_wait_batches=3)
    ag = build_diffskill_agent(
        "diffskill_programmatic",
        MockRSkillLLM(handler=handler),
        batch_size=20,
        verifier_config=vcfg,
    )
    engine = OnlineEngine(fsync=False)
    mem = MemoryState()
    pfile = tmp_path / "pending.jsonl"

    # Run Batch 1 (first 20 cases) -> cold start: 0 active, 2 in pending_validation_pool!
    engine.run(tr_cases[:20], GoldStore(golds), ag, mem, pfile, update=True, resume=False)
    assert ag.memory_entry_count() == 0
    assert len(ag.pending_validation_pool) == 2
    assert ag.batch_diagnostics[0]["proposals_total"] == 2
    assert ag.batch_diagnostics[0]["proposals_deferred_to_pending"] == 2
    assert ag.batch_diagnostics[0]["accepted_total"] == 0
    assert ag.batch_diagnostics[0]["pending_pool_size"] == 2
    # Both pending candidates already have in_sample stats computed, while OOS support == 0!
    dry_cand = next(c for c in ag.pending_validation_pool if c.trigger.clauses == ["干咳少痰"])
    assert dry_cand.stats.support == 0
    assert dry_cand.stats.in_sample_support == 5

    # Run Batch 2 (cases 20..40) -> "干咳少痰" validated OOS on batch 2 (5/5) & promoted!
    # "稀见奇症" still has OOS support=0 (wait=1 < 3) -> stays in pending pool!
    engine.run(tr_cases[20:40], GoldStore(golds), ag, mem, pfile, update=True, resume=True)
    assert ag.memory_entry_count() == 1
    assert ag.library.active_skills()[0].trigger.clauses == ["干咳少痰"]
    assert ag.library.active_skills()[0].stats.support == 5
    assert [op.op for op in ag.library.active_skills()[0].ops] == ["REPLACE"]
    assert ag.library.active_skills()[0].stats.pruned_ops_count == 1
    assert len(ag.pending_validation_pool) == 1
    assert ag.pending_validation_pool[0].trigger.clauses == ["稀见奇症"]
    assert ag.batch_diagnostics[1]["accepted_from_pending"] == 1
    assert ag.batch_diagnostics[1]["accepted_total"] == 1
    assert ag.batch_diagnostics[1]["pending_pool_size"] == 1

    # Run Batches 3 & 4 (cases 40..80) -> at batch 4, wait = 4 - 1 = 3 >= pending_max_wait_batches(3) -> expired!
    engine.run(tr_cases[40:80], GoldStore(golds), ag, mem, pfile, update=True, resume=True)
    assert len(ag.pending_validation_pool) == 0
    assert ag.batch_diagnostics[3]["rejected_low_support"] == 1
    assert ag.library.audit_counters["rejected_low_support"] == 1


# ---------------------------------------------------------------------------
# 3. Fix 2 Tests: Wilson 95% Lower Bound Exact Math, Ablation Toggle & Boundaries
# ---------------------------------------------------------------------------


def test_wilson_lower_bound_exact_math_and_ablation_switch():
    """Verify exact Wilson 95% LB formula to 1e-9, small-sample rejection vs point-estimate
    ablation switch (`use_wilson_lower_bound=True` vs `False`), and `base_fp_rate == 1.0` boundary."""
    z = WILSON_Z_95
    z2 = z * z

    def _ref_wilson(k: int, n: int) -> float:
        p = k / n
        return (p + z2 / (2 * n) - z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / (1 + z2 / n)

    assert wilson_lower_bound(0, 0) == 0.0
    assert wilson_lower_bound(0, 5) == pytest.approx(0.0, abs=1e-9)
    assert wilson_lower_bound(3, 3) == pytest.approx(_ref_wilson(3, 3), abs=1e-9)
    assert wilson_lower_bound(3, 3) == pytest.approx(0.438503, abs=1e-5)
    assert wilson_lower_bound(4, 4) == pytest.approx(_ref_wilson(4, 4), abs=1e-9)
    assert wilson_lower_bound(4, 4) == pytest.approx(0.510109, abs=1e-5)
    assert wilson_lower_bound(5, 5) == pytest.approx(_ref_wilson(5, 5), abs=1e-9)
    assert wilson_lower_bound(5, 5) == pytest.approx(0.565517, abs=1e-5)
    assert wilson_lower_bound(3, 4) == pytest.approx(_ref_wilson(3, 4), abs=1e-9)
    assert wilson_lower_bound(3, 4) == pytest.approx(0.300642, abs=1e-5)

    # Construct 10-case OOS dataset with k=3/3 hits on ["干咳少痰"] and 7 background cases
    # Core herbs (>=40% -> >=4/10): 甘草 (10/10), 茯苓 (10/10), 白术 (7/10).
    # Non-core herbs (<=3/10): 杏仁 (3/10 in b4..b6 -> base_fp_rate=3/6=0.50!), 石菖蒲 (0/10 -> base_fp_rate=1.0!), 百部 (3/10).
    recs_3of3 = (
        [
            RevealedDraftRecord("c01", "干咳少痰1", "k1", ("甘草", "茯苓", "杏仁", "陈皮", "石菖蒲"), ("甘草", "茯苓", "百部", "陈皮")),
            RevealedDraftRecord("c02", "干咳少痰2", "k2", ("甘草", "茯苓", "杏仁", "陈皮", "石菖蒲"), ("甘草", "茯苓", "百部", "陈皮")),
            RevealedDraftRecord("c03", "干咳少痰3", "k3", ("甘草", "茯苓", "杏仁", "陈皮", "石菖蒲"), ("甘草", "茯苓", "百部", "陈皮")),
        ]
        + [
            RevealedDraftRecord(f"b{i}", f"胃胀{i}", f"kb{i}", ("甘草", "茯苓", "杏仁", "白术"), ("甘草", "茯苓", "杏仁", "白术"))
            for i in range(4, 7)
        ]
        + [
            RevealedDraftRecord(f"b{i}", f"纳呆{i}", f"kb{i}", ("甘草", "茯苓", "白术"), ("甘草", "茯苓", "白术"))
            for i in range(7, 11)
        ]
    )

    # (a) k=3/3 SUPPRESS(杏仁): point_prob=1.0, Wilson LB=0.4385 < min_suppress_prob(0.50)
    #     -> Wilson=True MUST REJECT; Wilson=False MUST ACCEPT!
    sk_sup_3 = DiffSkill(
        skill_id="DS_SUP3",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale([], [], "去杏仁"),
        ops=[SkillOp(op="SUPPRESS", from_herb="杏仁")],
    )
    ok_w, st_w, _ = verify_skill_candidate(sk_sup_3, recs_3of3, config=VerifierConfig(use_wilson_lower_bound=True))
    ok_p, st_p, _ = verify_skill_candidate(sk_sup_3, recs_3of3, config=VerifierConfig(use_wilson_lower_bound=False))
    assert ok_w is False and st_w.reject_reason == "wilson_threshold"
    assert st_w.op_stats[0].point_prob == pytest.approx(1.0, abs=1e-9)
    assert st_w.op_stats[0].wilson_lb == pytest.approx(wilson_lower_bound(3, 3), abs=1e-9)
    assert st_w.op_stats[0].passed is False
    assert ok_p is True and st_p.op_stats[0].passed is True

    # (b) base_fp_rate == 1.0 boundary for SUPPRESS(石菖蒲):
    #     - At k=3/3 (LB=0.4385 < 0.50) -> REJECTED under Wilson
    #     - At k=4/4 (LB=0.5101 >= 0.50) -> ACCEPTED under Wilson even though LB (0.5101) < base_fp_rate (1.0)!
    sk_sup_allfp = DiffSkill(
        skill_id="DS_ALLFP",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale([], [], "去全假阳性石菖蒲"),
        ops=[SkillOp(op="SUPPRESS", from_herb="石菖蒲")],
    )
    ok_allfp_3, st_allfp_3, _ = verify_skill_candidate(
        sk_sup_allfp, recs_3of3, config=VerifierConfig(use_wilson_lower_bound=True)
    )
    assert ok_allfp_3 is False and st_allfp_3.reject_reason == "wilson_threshold"

    recs_4of4 = recs_3of3 + [
        RevealedDraftRecord("c04", "干咳少痰4", "k4", ("甘草", "茯苓", "杏仁", "陈皮", "石菖蒲"), ("甘草", "茯苓", "百部", "陈皮"))
    ]
    ok_allfp_4, st_allfp_4, _ = verify_skill_candidate(
        sk_sup_allfp, recs_4of4, config=VerifierConfig(use_wilson_lower_bound=True)
    )
    assert ok_allfp_4 is True
    assert st_allfp_4.op_stats[0].base_rate == pytest.approx(1.0, abs=1e-9)
    assert st_allfp_4.op_stats[0].wilson_lb == pytest.approx(wilson_lower_bound(4, 4), abs=1e-9)
    assert st_allfp_4.op_stats[0].passed is True

    # (c) ADD & REPLACE under Wilson LB on recs_4of4
    #     On recs_4of4 (11 cases): 杏仁 in d0 on 7 cases (c01..c04 FP, b4..b6 TP -> sup_base = 4/7 = 0.5714).
    #     Add 2 more b-cases with 杏仁 TP in d0 so sup_base = 4/9 = 0.4444 < LB(4/4)=0.5101 (while 杏仁 5/13 < 40% stays non-core!).
    recs_rep = recs_4of4 + [
        RevealedDraftRecord("b11", "胃胀11", "kb11", ("甘草", "茯苓", "杏仁", "白术"), ("甘草", "茯苓", "杏仁", "白术")),
        RevealedDraftRecord("b12", "胃胀12", "kb12", ("甘草", "茯苓", "杏仁", "白术"), ("甘草", "茯苓", "杏仁", "白术")),
    ]
    sk_rep_4 = DiffSkill(
        skill_id="DS_REP4",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale([], [], "百部代杏仁"),
        ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
    )
    ok_r4, st_r4, _ = verify_skill_candidate(sk_rep_4, recs_rep, config=VerifierConfig(use_wilson_lower_bound=True))
    assert ok_r4 is True
    op_r4 = st_r4.op_stats[0]
    assert op_r4.suppress_wilson_lb == pytest.approx(wilson_lower_bound(4, 4), abs=1e-9)
    assert op_r4.suppress_base_rate == pytest.approx(4 / 9, abs=1e-9)
    assert op_r4.wilson_lb == pytest.approx(wilson_lower_bound(4, 4), abs=1e-9)
    assert op_r4.lift == pytest.approx(wilson_lower_bound(4, 4) / (4 / 13), abs=1e-9)
    assert op_r4.passed is True


def test_programmatic_verifier_point_estimate_exact_hand_calculations():
    """Verify point-estimate mode (`use_wilson_lower_bound=False`) exact rational metrics to 1e-9."""
    recs = _make_handcalc_records()
    cfg = VerifierConfig(
        min_support=3,
        use_wilson_lower_bound=False,
        min_add_lift=1.20,
        min_add_prob=0.30,
        min_suppress_prob=0.70,
        min_suppress_lift=1.00,
        min_suppress_applied=2,
        min_replace_applied=2,
        core_threshold=0.40,
        top_k=15,
    )

    sk_rep = DiffSkill(
        skill_id="DS001",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale(["肺阴亏虚证"], ["润肺止咳"], "百部代杏仁"),
        ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
    )
    ok_rep, st_rep, _ = verify_skill_candidate(sk_rep, recs, config=cfg, step=10)
    assert ok_rep is True
    assert st_rep.support == 4
    assert st_rep.trigger_precision == pytest.approx(0.75, abs=1e-9)
    assert st_rep.net_noncore_f1_gain == pytest.approx(0.25, abs=1e-9)
    assert st_rep.utility_score == pytest.approx(1.0, abs=1e-9)
    assert st_rep.op_stats[0].lift == pytest.approx(2.5, abs=1e-9)

    # Zero-gain SUPPRESS(杏仁) rejected by Condition 3
    sk_sup_zero = DiffSkill(
        skill_id="DS003",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale([], [], "去杏仁"),
        ops=[SkillOp(op="SUPPRESS", from_herb="杏仁")],
    )
    ok_sz, st_sz, _ = verify_skill_candidate(sk_sup_zero, recs, config=cfg, step=10)
    assert ok_sz is False and st_sz.reject_reason == "nonpositive_gain"
    assert st_sz.net_noncore_f1_gain == pytest.approx(0.0, abs=1e-9)

    # Full-15 ADD evicts tail & same-category diff pairs
    full15 = [f"药{i}" for i in range(1, 16)]
    edited15, log15 = apply_ops_programmatically(full15, [SkillOp(op="ADD", to_herb="百部")], top_k=15)
    assert len(edited15) == 15 and "百部" in edited15 and "药15" not in edited15
    assert log15[0]["effect"] == "added_evicted_tail"

    diff = compute_residual_diff(
        ["甘草", "杏仁", "石菖蒲"],
        ["甘草", "百部"],
        herb_categories={"杏仁": {"化痰止咳平喘药"}, "百部": {"化痰止咳平喘药"}, "石菖蒲": {"开窍药"}},
        core_herbs={"甘草"},
    )
    assert diff["same_category_replace_candidates"][0]["from_herb"] == "杏仁"
    assert diff["same_category_replace_candidates"][0]["to_herb"] == "百部"


# ---------------------------------------------------------------------------
# 4. Fix 3 Tests: Atomic Trigger Length Gate (>10 / <2) + Synonym Table
# ---------------------------------------------------------------------------


def test_atomic_trigger_length_gate_and_synonym_table(tmp_path: Path):
    """Verify:
    1. >10 char and <2 char clauses are rejected with exact reason codes (`clause_too_long`,
       `clause_too_short`) and increment `rejected_clause_too_long` in agent diagnostics;
    2. 2..8 char verbatim clauses pass `verify_trigger_grounding`;
    3. Source-case grounding NEVER relaxes to synonyms (e.g. `苔黄腻` fails on `黄腻苔` source);
    4. Cross-case `match_trigger(..., synonym_table=...)` matches `苔黄腻 ↔ 黄腻苔`,
       `咳 ↔ 咳嗽`, `眠差 ↔ 夜寐不安`, and deterministic word-order variants (`苔淡黄 ↔ 淡黄苔`);
    5. `expand_synonym_table_with_llm` caches to JSON (0 calls on second call).
    """
    src = "主诉：反复咳嗽伴流黄脓涕两周余，夜间眠差，舌红、黄腻苔，脉弦滑。"

    # >10 chars -> clause_too_long (even though verbatim in src!)
    ok_long, reason_long = verify_trigger_grounding(SkillTrigger("all_of", ["反复咳嗽伴流黄脓涕两周余"]), src)
    assert ok_long is False and reason_long == "clause_too_long"

    # <2 chars -> clause_too_short
    ok_short, reason_short = verify_trigger_grounding(SkillTrigger("all_of", ["咳"]), src)
    assert ok_short is False and reason_short == "clause_too_short"

    # Empty -> empty_clauses
    ok_emp, reason_emp = verify_trigger_grounding(SkillTrigger("all_of", []), src)
    assert ok_emp is False and reason_emp == "empty_clauses"

    # 2..8 char verbatim clauses -> ok
    ok_good, reason_good = verify_trigger_grounding(SkillTrigger("all_of", ["咳嗽", "眠差", "黄腻苔", "脉弦滑"]), src)
    assert ok_good is True and reason_good == "ok"

    # Source grounding STRICTLY verbatim: synonym "苔黄腻" or "夜寐不安" NOT verbatim in src -> ungrounded!
    ok_syn_src, reason_syn_src = verify_trigger_grounding(SkillTrigger("all_of", ["苔黄腻"]), src)
    assert ok_syn_src is False and reason_syn_src == "ungrounded"
    ok_syn_src2, reason_syn_src2 = verify_trigger_grounding(SkillTrigger("all_of", ["夜寐不安"]), src)
    assert ok_syn_src2 is False and reason_syn_src2 == "ungrounded"

    # Cross-case matching with kb/tcm_trigger_synonyms.json
    syn_table = TriggerSynonymTable.load(ROOT / DEFAULT_SYNONYM_TABLE_PATH)
    assert match_trigger(SkillTrigger("all_of", ["苔黄腻"]), "舌红，黄腻苔。", synonym_table=syn_table) is True
    assert match_trigger(SkillTrigger("all_of", ["黄腻苔"]), "舌红，苔黄腻。", synonym_table=syn_table) is True
    assert match_trigger(SkillTrigger("all_of", ["咳嗽"]), "患儿偶咳3天。", synonym_table=syn_table) is True
    assert match_trigger(SkillTrigger("all_of", ["咳"]), "患者反复咳嗽1周。", synonym_table=syn_table) is True
    assert match_trigger(SkillTrigger("all_of", ["眠差"]), "夜间夜寐不安，易醒。", synonym_table=syn_table) is True
    assert match_trigger(SkillTrigger("all_of", ["夜寐不安"]), "近1月眠差乏力。", synonym_table=syn_table) is True
    # Deterministic word-order variants for unseen tongue/pulse combinations
    assert match_trigger(SkillTrigger("all_of", ["苔淡黄"]), "舌淡红，淡黄苔。", synonym_table=syn_table) is True
    assert match_trigger(SkillTrigger("all_of", ["脉沉涩"]), "沉涩脉，神疲。", synonym_table=syn_table) is True

    # End-to-end agent rejection of >10 char clause & ungrounded clause
    tr_cases, _, golds = _make_two_batch_stream(batch_size=10)
    engine = OnlineEngine(fsync=False)

    ag_long = build_diffskill_agent(
        "diffskill",
        MockRSkillLLM(handler=_make_diffskill_mock_handler(long_clause=True)),
        batch_size=10,
    )
    engine.run(tr_cases[:10], GoldStore(golds), ag_long, MemoryState(), tmp_path / "long.jsonl", update=True, resume=False)
    assert ag_long.library.audit_counters["rejected_clause_too_long"] == 1
    assert ag_long.batch_diagnostics[0]["rejected_clause_too_long"] == 1
    assert ag_long.memory_entry_count() == 0

    ag_ungr = build_diffskill_agent(
        "diffskill",
        MockRSkillLLM(handler=_make_diffskill_mock_handler(ungrounded=True)),
        batch_size=10,
    )
    engine.run(tr_cases[:10], GoldStore(golds), ag_ungr, MemoryState(), tmp_path / "ungr.jsonl", update=True, resume=False)
    assert ag_ungr.library.audit_counters["rejected_ungrounded"] == 1
    assert ag_ungr.batch_diagnostics[0]["rejected_ungrounded"] == 1

    # One-shot LLM synonym table expansion with JSON caching (0 LLM calls on 2nd invocation)
    cache_json = tmp_path / "syn_cache.json"
    syn_llm = MockRSkillLLM(
        handler=lambda msgs, task, sid: {"synonyms": {"鼻鼽": ["过敏性鼻炎", "鼻痒喷嚏"]}}
    )
    t1 = expand_synonym_table_with_llm(syn_llm, ["鼻鼽"], cache_path=cache_json)
    assert len(syn_llm.calls) == 1 and cache_json.exists()
    assert match_trigger(SkillTrigger("all_of", ["鼻鼽"]), "患儿过敏性鼻炎发作。", synonym_table=t1) is True
    # Second call reloads from JSON cache -> 0 new LLM calls!
    t2 = expand_synonym_table_with_llm(syn_llm, ["鼻鼽"], cache_path=cache_json)
    assert len(syn_llm.calls) == 1
    assert match_trigger(SkillTrigger("all_of", ["鼻鼽"]), "患儿过敏性鼻炎发作。", synonym_table=t2) is True


# ---------------------------------------------------------------------------
# 5. Fix 4 Tests: Per-Batch Diagnostic Telemetry & Snapshot Persistence
# ---------------------------------------------------------------------------


def test_batch_diagnostics_telemetry_and_snapshot_persistence(tmp_path: Path):
    """Verify every required `batch_diagnostics` field is accurately accumulated across batches
    and persists losslessly across snapshot save/reload."""
    tr_cases, va_cases, golds = _make_two_batch_stream(batch_size=20)
    call_idx = {"n": 0}

    def diag_handler(messages, task, sample_id):
        if task.endswith("_propose"):
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                # Batch 1: 1 valid (deferred), 1 too-long, 1 ungrounded -> 3 proposals total
                return {
                    "proposals": [
                        {
                            "action": "CREATE",
                            "source_case_id": "b1_01",
                            "trigger": {"logic": "all_of", "clauses": ["干咳少痰"]},
                            "rationale": {"syndrome": ["肺阴虚"], "treatment": ["润肺"], "explanation": "有效技能"},
                            "ops": [{"op": "REPLACE", "from_herb": "杏仁", "to_herb": "百部"}],
                        },
                        {
                            "action": "CREATE",
                            "source_case_id": "b1_01",
                            "trigger": {"logic": "all_of", "clauses": ["干咳少痰1天,咽痒,舌淡苔薄白"]},
                            "rationale": {"syndrome": [], "treatment": [], "explanation": "超长子句"},
                            "ops": [{"op": "ADD", "to_herb": "百部"}],
                        },
                        {
                            "action": "CREATE",
                            "source_case_id": "b1_01",
                            "trigger": {"logic": "all_of", "clauses": ["不存在症状"]},
                            "rationale": {"syndrome": [], "treatment": [], "explanation": "无原文依据"},
                            "ops": [{"op": "ADD", "to_herb": "百部"}],
                        },
                    ]
                }
            # Batch 2: 1 Wilson-rejected op (ADD 石菖蒲 -> 0/5 hits on OOS)
            return {
                "proposals": [
                    {
                        "action": "CREATE",
                        "source_case_id": "b2_01",
                        "trigger": {"logic": "all_of", "clauses": ["干咳少痰"]},
                        "rationale": {"syndrome": [], "treatment": [], "explanation": "零命中"},
                        "ops": [{"op": "ADD", "to_herb": "石菖蒲"}],
                    }
                ]
            }
        return _make_diffskill_mock_handler()(messages, task, sample_id)

    ag = build_diffskill_agent("diffskill_programmatic", MockRSkillLLM(handler=diag_handler), batch_size=20)
    engine = OnlineEngine(fsync=False)
    mem = MemoryState()
    engine.run(tr_cases, GoldStore(golds), ag, mem, tmp_path / "diag.jsonl", update=True, resume=False)

    assert len(ag.batch_diagnostics) == 2
    d1, d2 = ag.batch_diagnostics[0], ag.batch_diagnostics[1]

    # Batch 1 exact diagnostics
    assert d1["batch_idx"] == 1 and d1["step"] == 20
    assert d1["proposals_total"] == 3
    assert d1["proposals_deferred_to_pending"] == 1
    assert d1["rejected_clause_too_long"] == 1
    assert d1["rejected_ungrounded"] == 1
    assert d1["accepted_total"] == 0
    assert d1["pending_pool_size"] == 1
    assert d1["active_skill_count"] == 0
    assert d1["oos_support_distribution"]["values"] == []

    # Batch 2 exact diagnostics (pending promoted + new proposal rejected by Wilson threshold)
    assert d2["batch_idx"] == 2 and d2["step"] == 40
    assert d2["proposals_total"] == 1
    assert d2["accepted_from_pending"] == 1
    assert d2["accepted_new"] == 0
    assert d2["accepted_total"] == 1
    assert d2["rejected_wilson_threshold"] == 1
    assert d2["pending_pool_size"] == 0
    assert d2["active_skill_count"] == 1
    dist = d2["oos_support_distribution"]
    assert dist["values"] == [5]
    assert dist["min"] == 5 and dist["median"] == 5.0 and dist["mean"] == 5.0 and dist["max"] == 5
    for key in ("min", "p25", "median", "mean", "p75", "max", "values"):
        assert key in dist

    # Snapshot round-trip preserves batch_diagnostics and frozen eval is byte-identical
    snap_path = tmp_path / "step40.json"
    snap = ag.save_snapshot(snap_path, step=40)
    assert snap["state"]["batch_diagnostics"] == ag.batch_diagnostics

    ag_reloaded = build_diffskill_agent("diffskill_programmatic", MockRSkillLLM(handler=diag_handler), batch_size=20)
    ag_reloaded.load_snapshot_file(snap_path)
    assert ag_reloaded.batch_diagnostics == ag.batch_diagnostics
    assert ag_reloaded.batch_count == 2

    ag.set_eval_mode(True)
    ag_reloaded.set_eval_mode(True)
    ev1, ev2 = tmp_path / "ev1.jsonl", tmp_path / "ev2.jsonl"
    preds1, _ = engine.run(va_cases, GoldStore(golds), ag, mem, ev1, update=False, resume=False)
    preds2, _ = engine.run(va_cases, GoldStore(golds), ag_reloaded, mem, ev2, update=False, resume=False)
    assert ev1.read_bytes() == ev2.read_bytes()
    assert "百部" in preds1["v01"].herbs and "杏仁" not in preds1["v01"].herbs


# ---------------------------------------------------------------------------
# 6. Token-Budget Slicing, Maintenance (Merge / Split / Prune) & All 6 Variants
# ---------------------------------------------------------------------------


def test_diffskill_token_budget_slicing_and_maintenance():
    """Verify token-budget slicing, Merge (unions source_batch_case_ids), Contrastive Split/Refine
    (with atomic trigger check & OOS verification), and Prune (retires non-positive OOS gain)."""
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

    from rskill.baselines import estimate_tokens

    tok_top2 = estimate_tokens(ordered[0].render_text()) + estimate_tokens(ordered[1].render_text())
    assert [s.skill_id for s in lib.slice_by_token_budget(tok_top2)] == ["DS002", "DS003"]
    assert lib.slice_by_token_budget(0) == []

    # --- (A) MERGE: identical ops & high cosine sim -> merges & deduplicates cleanly ---
    recs = _make_handcalc_records()
    emb = _FixedEmbedder({"干咳少痰": [1.0, 0.0], "咽痒": [0.99, 0.14]})
    ag_m = DiffSkillAgent(
        MockRSkillLLM(), embedder=emb, merge_sim_threshold=0.80,
        verifier_config=VerifierConfig(use_wilson_lower_bound=False),
    )
    ag_m.revealed_records = recs
    ag_m.steps_seen = 10

    s1 = DiffSkill(
        skill_id="DS001",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale(["肺阴虚"], ["润肺"], "干咳少痰百部代杏仁"),
        ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
        prototypes=["c01", "c02"],
        source_batch_case_ids=["old_a"],
    )
    s2 = DiffSkill(
        skill_id="DS002",
        trigger=SkillTrigger("all_of", ["干咳少痰"]),
        rationale=SkillRationale(["肺阴虚"], ["润肺"], "咽痒干咳百部代杏仁"),
        ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
        prototypes=["c02", "c03", "c04"],
        source_batch_case_ids=["old_b"],
    )
    ag_m.library.add(s1)
    ag_m.library.add(s2)
    maint = ag_m.run_maintenance()
    assert maint["merged"] == 1
    assert ag_m.memory_entry_count() == 1
    merged_sk = ag_m.library.active_skills()[0]
    assert merged_sk.source_batch_case_ids == ["old_a"]
    assert len(merged_sk.prototypes) <= 3

    # --- (B) CONTRASTIVE SPLIT/REFINE: >=2 pos & >=2 neg -> refined atomic trigger passes Wilson LB ---
    # 4 positive ("咳嗽"+"咽痒", 4/4 -> LB=0.5101>=0.50), 3 negative ("咳嗽"+"痰黄"), 8 background cases
    split_recs = [
        RevealedDraftRecord(f"p{i}", f"主诉：咳嗽伴咽痒{i}天。", text_key(f"p{i}"), ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "百部", "陈皮"))
        for i in range(1, 5)
    ] + [
        RevealedDraftRecord(f"n{i}", f"主诉：咳嗽伴痰黄{i}天。", text_key(f"n{i}"), ("甘草", "茯苓", "杏仁", "陈皮"), ("甘草", "茯苓", "杏仁", "桔梗"))
        for i in range(1, 4)
    ] + [
        RevealedDraftRecord(f"b{i}", f"主诉：纳呆乏力{i}月。", text_key(f"b{i}"), ("甘草", "茯苓", "杏仁", "白术"), ("甘草", "茯苓", "杏仁", "白术"))
        for i in range(1, 9)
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
    ag_s.steps_seen = len(split_recs)
    ag_s.library.add(
        DiffSkill(
            skill_id="DS001",
            trigger=SkillTrigger("all_of", ["咳嗽"]),
            rationale=SkillRationale(["风燥证"], ["润肺"], "百部代杏仁"),
            ops=[SkillOp(op="REPLACE", from_herb="杏仁", to_herb="百部")],
        )
    )
    m_res = ag_s.run_maintenance()
    assert m_res["split_refined"] == 1 and m_res["retired"] == 0
    refined = ag_s.library.active_skills()[0]
    assert refined.trigger.clauses == ["咳嗽", "咽痒"]
    assert refined.stats.trigger_precision == pytest.approx(1.0, abs=1e-9)

    # --- (C) PRUNE / RETIRE: negative OOS gain skill retired to retired_skills ---
    ag_p = DiffSkillAgent(MockRSkillLLM())
    ag_p.revealed_records = recs
    ag_p.steps_seen = 10
    ag_p.library.add(
        DiffSkill(
            skill_id="DS099",
            trigger=SkillTrigger("all_of", ["干咳少痰"]),
            rationale=SkillRationale([], [], "负增益退库测试"),
            ops=[SkillOp(op="ADD", to_herb="石菖蒲")],
        )
    )
    p_res = ag_p.run_maintenance()
    assert p_res["retired"] == 1 and ag_p.memory_entry_count() == 0
    assert ag_p.library.retired_skills[0].skill_id == "DS099"
    assert any(reason in ag_p.library.retired_skills[0].retire_reason for reason in ("non_positive_oos_gain", "no_oos_passing_ops"))


def test_diffskill_all_variants_and_5_ablations(tmp_path: Path):
    """Test all 6 registered DiffSkill configs (2 main variants + 5 ablations) under OOS protocol."""
    assert set(DIFFSKILL_METHODS) == {
        "diffskill",
        "diffskill_proto",
        "diffskill_add_only",
        "diffskill_no_verify",
        "diffskill_no_trigger",
        "diffskill_programmatic",
    }
    assert len(DIFFSKILL_VARIANT_CONFIGS) == 6

    tr_cases, va_cases, golds = _make_two_batch_stream(batch_size=20)
    engine = OnlineEngine(fsync=False)

    # 1. diffskill_add_only: only ADD survives from REPLACE + ADD proposal (promoted on batch 2 OOS)
    ag_add = build_evolving_method(
        "diffskill_add_only", MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=20
    )
    engine.run(tr_cases, GoldStore(golds), ag_add, MemoryState(), tmp_path / "add_only.jsonl", update=True, resume=False)
    assert ag_add.memory_entry_count() == 1
    assert all(op.op == "ADD" for op in ag_add.library.active_skills()[0].ops)

    # 2. diffskill_no_verify: accepts a grounded zero-gain proposal immediately; standard diffskill rejects on OOS
    def bad_op_proposer(messages, task, sample_id):
        if task.endswith("_propose"):
            return {
                "proposals": [
                    {
                        "action": "CREATE",
                        "source_case_id": "b1_01",
                        "trigger": {"logic": "all_of", "clauses": ["干咳少痰"]},
                        "rationale": {"syndrome": ["肺热"], "treatment": ["清肺"], "explanation": "坏技能"},
                        "ops": [{"op": "ADD", "to_herb": "石菖蒲", "reason": "无效加药"}],
                    }
                ]
            }
        return _make_diffskill_mock_handler()(messages, task, sample_id)

    ag_strict = build_diffskill_agent("diffskill", MockRSkillLLM(handler=bad_op_proposer), batch_size=20)
    ag_nover = build_diffskill_agent("diffskill_no_verify", MockRSkillLLM(handler=bad_op_proposer), batch_size=20)
    engine.run(tr_cases, GoldStore(golds), ag_strict, MemoryState(), tmp_path / "strict.jsonl", update=True, resume=False)
    engine.run(tr_cases, GoldStore(golds), ag_nover, MemoryState(), tmp_path / "nover.jsonl", update=True, resume=False)
    assert ag_strict.memory_entry_count() == 0 and ag_strict.library.audit_counters["rejected_wilson_threshold"] >= 1
    assert ag_nover.memory_entry_count() >= 1

    # 3. diffskill_no_trigger: applies active skill globally even to non-matching case v03
    ag_notrig = build_diffskill_agent(
        "diffskill_no_trigger", MockRSkillLLM(handler=_make_diffskill_mock_handler()), batch_size=20
    )
    ag_notrig.library.skills = [
        DiffSkill(
            skill_id="DS001",
            trigger=SkillTrigger("all_of", ["干咳少痰"]),
            rationale=SkillRationale(["肺阴虚"], ["润肺"], "百部"),
            ops=[SkillOp(op="ADD", to_herb="百部")],
        )
    ]
    pred_v03 = ag_notrig.predict(va_cases[2], MemoryState())
    assert pred_v03.meta["triggered_skill_ids"] == ["DS001"]

    # 4. diffskill_proto: attaches 1..3 prototypes (x, y) with ZERO hidden rationale leakage
    captured_prompts: list[str] = []
    base_proto_handler = _make_diffskill_mock_handler()

    def cap_handler(messages, task, sample_id):
        if task.endswith("_apply"):
            captured_prompts.append(messages[-1]["content"])
        return base_proto_handler(messages, task, sample_id)

    ag_proto = build_diffskill_agent("diffskill_proto", MockRSkillLLM(handler=cap_handler), batch_size=20)
    mem_tr = MemoryState()
    engine.run(tr_cases, GoldStore(golds), ag_proto, mem_tr, tmp_path / "proto_tr.jsonl", update=True, resume=False)
    assert ag_proto.memory_entry_count() == 1

    mem_adv = MemoryState()
    for c in tr_cases:
        mem_adv.add(c, golds[c.case_id], include_rationale=True)

    ag_proto.set_eval_mode(True)
    pred_p1 = ag_proto.predict(va_cases[0], mem_adv)
    assert pred_p1.ok and 1 <= len(pred_p1.meta["prototype_case_ids"]) <= 3
    prompt_txt = captured_prompts[0]
    assert "[原型病例" in prompt_txt and "百部" in prompt_txt
    for secret_prefix in ("SECRET_DIS_", "SECRET_SYN_", "SECRET_TRT_", "SECRET_FRM_"):
        assert secret_prefix not in prompt_txt

    # 5. diffskill_programmatic: 0 secondary LLM calls; with d0_cache -> 0 total LLM calls!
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

    llm_prog_cached = MockRSkillLLM(handler=_make_diffskill_mock_handler())
    ag_prog_cached = build_diffskill_agent(
        "diffskill_programmatic", llm_prog_cached, d0_cache=loaded_d0, batch_size=20
    )
    ag_prog_cached.library = ag_proto.library
    pred_cached = ag_prog_cached.predict(va_cases[0], mem_tr)
    assert pred_cached.ok and pred_cached.meta["secondary_llm_called"] is False
    assert len(llm_prog_cached.calls) == 0
    assert pred_cached.herbs == ["甘草", "茯苓", "百部", "陈皮"]


# ---------------------------------------------------------------------------
# 7. Stage 8 & Stage 9 Priority Order, Zero-Leakage, Resume & Smoke Telemetry
# ---------------------------------------------------------------------------


def _load_run_p1_module():
    spec = importlib.util.spec_from_file_location("run_p1_exp_mod", ROOT / "scripts" / "run_p1_experiment.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage8_and_stage9_priority_order_zero_leakage_and_smoke(tmp_path: Path):
    """Verify Stage 8 & Stage 9 order in RESUME_PRIORITY_STAGES, Stage 8 label-blind d0 drafts,
    and Stage 9 (`stage9_diffskill_smoke`) dual-arm evaluation + telemetry + `full_diffskill_executed=False`."""
    mod = _load_run_p1_module()

    stage_names = [s[0] for s in mod.RESUME_PRIORITY_STAGES]
    assert stage_names[-3:] == [
        "stage7_low_budget_llm",
        "stage8_train_d0_drafts",
        "stage9_diffskill_smoke",
    ]

    tr_cases, va_cases, golds = _make_two_batch_stream(batch_size=10)
    # Tag all cases with doctor_id="108635" for Stage 9 smoke doctor scoping
    tr_108 = [
        CaseInput(c.case_id, c.text, c.text_key, "train", "108635", c.patient_group_id) for c in tr_cases
    ]
    va_108 = [
        CaseInput(c.case_id, c.text, c.text_key, "val", "108635", c.patient_group_id) for c in va_cases
    ]
    train_by_id = {c.case_id: c for c in tr_108}
    val_by_id = {c.case_id: c for c in va_108}
    manifest = {
        "doctors": {
            "108635": {
                "train_case_ids": [c.case_id for c in tr_108],
                "val_case_ids": [c.case_id for c in va_108],
            }
        }
    }
    args = argparse.Namespace(
        mock=True,
        base_url="http://127.0.0.1:3425/v1",
        model="workbuddy-ai/deepseek-v4.1-flash",
            endpoint="opencode_go",
            env_file=None,
        max_tokens=1024,
        eval_workers=1,
        judge_workers=1,
        no_llm_judge=False,
    )

    out1 = tmp_path / "s89_orig"
    out2 = tmp_path / "s8_mut"
    res8 = mod._run_stage8_train_d0_drafts(
        ["108635"], 20, manifest=manifest, train_by_id=train_by_id, gc_golds=golds, out_dir=out1, norm=HerbNormalizer(), args=args
    )
    assert res8["diffskill_executed"] is False
    assert res8["total_cases"] == 20 and res8["total_ok"] == 20

    # Counterfactual mutation of ALL train gold herbs & hidden rationales -> byte-identical d0 JSONL!
    mut_golds = {
        cid: CaseGold(cid, ("附子", "乌头"), ("附子", "乌头"), ("MUT_D",), ("MUT_S",), ("MUT_T",), ("MUT_F",))
        for cid in golds
    }
    mod._run_stage8_train_d0_drafts(
        ["108635"], 20, manifest=manifest, train_by_id=train_by_id, gc_golds=mut_golds, out_dir=out2, norm=HerbNormalizer(), args=args
    )
    f1 = out1 / "d0_drafts" / "108635_train20_d0.jsonl"
    f2 = out2 / "d0_drafts" / "108635_train20_d0.jsonl"
    assert f1.exists() and f1.read_bytes() == f2.read_bytes()

    # Pre-seed val zero_shot_llm + reference predictions at step=20 for Stage 9 contrast verification
    pred_dir = out1 / "preds" / "108635"
    pred_dir.mkdir(parents=True, exist_ok=True)
    val_dummy_lines = "\n".join(
        json.dumps(
            Prediction(c.case_id, ["甘草", "茯苓", "杏仁", "陈皮"], ["风寒"], ["疏风"], ["桑杏汤"], ok=True).to_dict(),
            ensure_ascii=False,
        )
        for c in va_108
    ) + "\n"
    (pred_dir / "zero_shot_llm_val.jsonl").write_text(val_dummy_lines, encoding="utf-8")
    for ref_m in ("global_freq", "zero_shot_profile", "case_rag_k5", "expel", "knn_k10"):
        (pred_dir / f"{ref_m}_step20_val.jsonl").write_text(val_dummy_lines, encoding="utf-8")

    # Run Stage 9 smoke on 108635 (20 train, batch_size=10 -> 2 batches)
    res9 = mod._run_stage9_diffskill_smoke(
        ["108635"],
        20,
        [10, 20],
        manifest=manifest,
        train_by_id=train_by_id,
        val_by_id=val_by_id,
        canon_train=tr_108,
        gc_golds=golds,
        out_dir=out1,
        norm=HerbNormalizer(),
        shared_embedder=TfidfSVDEmbedder(n_components=16),
        args=args,
        batch_size=10,
    )
    assert res9["full_diffskill_executed"] is False
    assert res9["doctor_id"] == "108635"
    assert res9["d0_cache_stats"]["train_d0_loaded"] == 20
    assert res9["d0_cache_stats"]["val_d0_loaded"] == 3
    assert "diffskill" in res9["arms"] and "diffskill_programmatic" in res9["arms"]
    assert res9["arms"]["diffskill_programmatic"]["secondary_llm_calls"] == 0
    assert res9["arms"]["diffskill"]["judge"] is not None
    assert len(res9["batch_diagnostics"]) == 2
    assert len(res9["top_accepted_skills"]) <= 5
    for ref_name in ("zero_shot_llm", "zero_shot_profile", "case_rag_k5", "expel", "knn_k10"):
        assert f"vs_{ref_name}" in res9["contrasts"]
        assert "p_holm" in res9["contrasts"][f"vs_{ref_name}"]["f1@15"]["diffskill"]
    assert (out1 / "stage9_diffskill_smoke.json").exists()


def test_compact_retry_token_limits_for_proposal_refine_apply_and_failure_bound():
    from rskill.schema import Prediction

    truncated = lambda: LLMResponse(ok=True, data={}, finish_reason="length")
    success_empty = lambda: LLMResponse(ok=True, data={"proposals": []}, finish_reason="stop")

    tr_cases, _, golds = _make_two_batch_stream(batch_size=20)
    records = [
        RevealedDraftRecord(c.case_id, c.text, c.text_key, ("甘草", "茯苓", "杏仁"), golds[c.case_id].herbs)
        for c in tr_cases
    ]
    propose_llm = _ReplySequenceLLM([truncated(), success_empty()])
    propose_agent = DiffSkillAgent(propose_llm)
    propose_agent.revealed_records = records
    propose_diag = {"proposal_retried": 0, "proposal_truncated": 0, "proposal_failed": 0, "proposal_audit": []}
    propose_agent._propose_from_batch(records[:20], 1, propose_diag)
    assert [c["max_tokens"] for c in propose_llm.calls] == [4096, 4096]
    assert propose_llm.calls[1]["sample_id"].endswith(":retry_compact")
    assert "精简重试" in propose_llm.calls[1]["messages"][-1]["content"]
    assert propose_diag["proposal_retried"] == 1 and propose_diag["proposal_truncated"] == 1
    assert propose_diag["proposal_failed"] == 0

    p = RevealedDraftRecord("p1", "患者咳嗽鼻痒。", text_key("p1"), ("杏仁", "甘草"), ("百部", "甘草"))
    n = RevealedDraftRecord("n1", "患者咳嗽无痰。", text_key("n1"), ("杏仁", "甘草"), ("杏仁", "甘草"))
    refine_llm = _ReplySequenceLLM(
        [
            truncated(),
            LLMResponse(
                ok=True,
                data={"source_case_id": "p1", "trigger": {"logic": "all_of", "clauses": ["鼻痒"]}, "reason": "细化"},
                finish_reason="stop",
            ),
        ]
    )
    refine_agent = DiffSkillAgent(refine_llm, split_min_pos=1, split_min_neg=1, split_precision_threshold=1.1)
    refine_agent.revealed_records = [p, n]
    refine_agent.library.add(
        DiffSkill("DS001", SkillTrigger("all_of", ["咳嗽"]), SkillRationale(),
                  ops=[SkillOp("ADD", to_herb="百部")])
    )
    refine_diag = {"refine_retried": 0, "refine_truncated": 0, "refine_failed": 0, "pruned_ops_count": 0,
                   "rejected_too_many_clauses": 0}
    refine_agent._maintain_split_refine({"DS001": [(p, 0.1), (n, 0.0)]}, refine_diag)
    assert [c["max_tokens"] for c in refine_llm.calls] == [1024, 1024]
    assert refine_llm.calls[1]["sample_id"].endswith(":retry_compact")
    assert "精简重试" in refine_llm.calls[1]["messages"][-1]["content"]
    assert refine_diag["refine_retried"] == 1 and refine_diag["refine_truncated"] == 1

    val_id = "retry_val"
    d0_herbs = ["杏仁", "甘草", "茯苓", "白术", "陈皮", "桔梗", "半夏", "麦冬", "五味子", "紫苏子",
                "款冬花", "前胡", "瓜蒌", "枳壳", "生姜"]
    apply_llm = _ReplySequenceLLM(
        [
            truncated(),
            LLMResponse(
                ok=True,
                data={"syndrome": ["肺气虚"], "treatment": ["止咳"], "formula": ["方"], "herbs": d0_herbs,
                      "applied_ops": [{"op": "REPLACE", "adopted": True}]},
                finish_reason="stop",
            ),
        ]
    )
    d0 = Prediction(case_id=val_id, herbs=d0_herbs, syndrome=["肺气虚"], treatment=["止咳"], formula=["方"], ok=True)
    apply_agent = DiffSkillAgent(apply_llm, d0_cache={val_id: d0})
    apply_agent.library.add(
        DiffSkill("DS001", SkillTrigger("all_of", ["咳嗽"]), SkillRationale(),
                  ops=[SkillOp("ADD", to_herb="百部")])
    )
    apply_agent.predict(CaseInput(val_id, "患者咳嗽。", text_key("患者咳嗽。"), "val", "doc", "pg"), MemoryState())
    assert [c["max_tokens"] for c in apply_llm.calls] == [2048, 2048]
    assert apply_llm.calls[1]["sample_id"].endswith(":retry_compact")
    assert "精简重试" in apply_llm.calls[1]["messages"][-1]["content"]

    failed_llm = _ReplySequenceLLM([LLMResponse(ok=False, error="first"), LLMResponse(ok=False, error="second")])
    failed_agent = DiffSkillAgent(failed_llm)
    result, retried, truncated_count = failed_agent._chat_json_compact_retry(
        [{"role": "user", "content": "schema"}], task="audit", sample_id="sample", temperature=0,
        max_tokens=99, compact_hint="compact",
    )
    assert len(failed_llm.calls) == 2 and not result.ok
    assert retried == 1 and truncated_count == 0
    assert failed_llm.calls[1]["sample_id"] == "sample:retry_compact"


def test_hard_clause_count_rejection_and_per_operation_oos_pruning(tmp_path: Path):
    tr_cases, _, golds = _make_two_batch_stream(batch_size=20)
    records = [
        RevealedDraftRecord(c.case_id, c.text, c.text_key, ("杏仁", "甘草", "茯苓"), golds[c.case_id].herbs)
        for c in tr_cases
    ]
    overlongs = [
        {"action": "CREATE", "source_case_id": "b1_01", "trigger": {"logic": "all_of", "clauses": ["咳嗽", "咳痰", "鼻痒", "喷嚏"]},
         "ops": [{"op": "ADD", "to_herb": "百部"}]},
        {"action": "CREATE", "source_case_id": "b1_01", "trigger": {"logic": "any_of", "clauses": ["咳嗽", "咳痰", "鼻痒", "喷嚏", "哮喘"]},
         "ops": [{"op": "ADD", "to_herb": "百部"}]},
    ]
    llm = _ReplySequenceLLM([LLMResponse(ok=True, data={"proposals": overlongs})])
    agent = DiffSkillAgent(llm)
    agent.revealed_records = records
    diag = {"proposal_retried": 0, "proposal_truncated": 0, "proposal_failed": 0, "proposal_audit": [],
            "proposals_total": 0, "rejected_too_many_clauses": 0}
    agent._propose_from_batch(records[:20], 1, diag)
    assert diag["proposals_total"] == 2
    assert diag["rejected_too_many_clauses"] == 2
    assert [entry["reason"] for entry in diag["proposal_audit"]] == ["too_many_clauses", "too_many_clauses"]
    assert agent.memory_entry_count() == 0

    oos_records: list[RevealedDraftRecord] = []
    for i in range(20):
        trigger_case = i < 5
        text = f"患者干咳{i}。" if trigger_case else f"患者胃胀{i}。"
        d0 = ("杏仁", "甘草", "茯苓")
        gold = ("百部", "甘草", "茯苓") if trigger_case else ("杏仁", "甘草", "茯苓")
        oos_records.append(RevealedDraftRecord(f"op{i}", text, text_key(text), d0, gold))
    skill = DiffSkill(
        "DS001", SkillTrigger("all_of", ["干咳"]), SkillRationale(),
        ops=[SkillOp("REPLACE", from_herb="杏仁", to_herb="百部"), SkillOp("ADD", to_herb="石菖蒲")],
        source_batch_case_ids=["op0"],
    )
    accepted, stats, deltas = verify_skill_candidate(skill, oos_records, config=VerifierConfig())
    skill.stats = stats
    assert accepted
    assert [op.op for op in skill.ops] == ["REPLACE"]
    assert len(stats.op_stats) == 1 and stats.op_stats[0].passed
    assert stats.pruned_ops_count == 1 and len(stats.pruned_op_stats) == 1
    assert stats.net_noncore_f1_gain > 0
    assert all(record.case_id != "op0" for record, _ in deltas)

    single = DiffSkill("DS002", SkillTrigger("all_of", ["干咳"]), SkillRationale(),
                       ops=[SkillOp("REPLACE", from_herb="杏仁", to_herb="百部")],
                       source_batch_case_ids=["op0"])
    accepted_single, single_stats, single_deltas = verify_skill_candidate(single, oos_records, config=VerifierConfig())
    assert accepted_single and [r.case_id for r, _ in deltas] == [r.case_id for r, _ in single_deltas]
    assert stats.net_noncore_f1_gain == pytest.approx(single_stats.net_noncore_f1_gain)

    val = CaseInput("op_val", "患者干咳。", text_key("患者干咳。"), "val", "doc", "pg")
    d0_cache = {"op_val": Prediction(case_id="op_val", herbs=["杏仁", "甘草", "茯苓"], ok=True)}
    exec_agent = build_diffskill_agent("diffskill_programmatic", MockRSkillLLM(), d0_cache=d0_cache)
    exec_agent.library.add(skill)
    snap_path = tmp_path / "trimmed-snapshot.json"
    exec_agent.save_snapshot(snap_path, step=20)
    restored = build_diffskill_agent("diffskill_programmatic", MockRSkillLLM(), d0_cache=d0_cache)
    restored.load_snapshot_file(snap_path)
    restored_skill = restored.library.active_skills()[0]
    assert [op.op for op in restored_skill.ops] == ["REPLACE"]
    assert restored_skill.stats.pruned_ops_count == 1
    pred = restored.predict(val, MemoryState())
    assert "百部" in pred.herbs and "杏仁" not in pred.herbs and "石菖蒲" not in pred.herbs
    assert [op["op"] for op in pred.meta["applied_ops"]] == ["REPLACE"]
