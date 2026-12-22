from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.data import HerbNormalizer
from rskill.methods.diffskill import SkillOp, TriggerSynonymTable
from rskill.methods.diffskill_v3 import (
    CueCandidate,
    TierAProfile,
    TierBSkill,
    V3Agent,
    apply_skills_v3,
    empirical_bayes_rate,
    evaluate_op_stats,
    fit_global_profile,
    normalize_herb_values,
    normalize_terms,
    prune_passing_ops,
    split_textkey_folds,
    validate_proposal_grounding,
)
from rskill.schema import CaseInput, MemoryState, Prediction


def _case(i: int, *, split: str = "train") -> CaseInput:
    return CaseInput(f"c{i}", f"咳嗽症状{i}", f"tk{i}", split=split)


def test_five_fold_text_key_partition_is_complete_and_disjoint() -> None:
    cases = [_case(i) for i in range(100)]
    folds = split_textkey_folds(cases, n_folds=5, seed=42)
    assert [len(f.heldout) for f in folds] == [20] * 5
    for fold in folds:
        assert len(fold.fit) == 80
        assert {c.text_key for c in fold.fit}.isdisjoint(c.text_key for c in fold.heldout)
    assert sorted(c.case_id for f in folds for c in f.heldout) == sorted(c.case_id for c in cases)


def test_tier_a_profile_uses_only_supplied_fit_rows_and_eb_alpha_three() -> None:
    rows = [{"case_id": f"c{i}", "text": "症状", "d0": ["误药"], "gold": ["底药"]} for i in range(10)]
    profile, rates = fit_global_profile(rows, alpha=3)
    assert profile.global_suppress == [{
        "herb": "误药", "applied": 10, "false_positive": 10,
        "global_fp_rate": 1.0, "shrunk_fp_rate": 1.0,
    }]
    assert profile.backbone[0]["herb"] == "底药"
    assert empirical_bayes_rate(2, 4, 0.25, alpha=3) == 0.39285714285714285
    assert rates["fp_applied_by_herb"]["误药"] == 10


def test_proposal_requires_fit_source_verbatim_trigger_and_residual_op() -> None:
    normalizer = HerbNormalizer()
    synonyms = TriggerSynonymTable(groups=[])
    cue = CueCandidate("鼻痒", "鼻痒", ["fit"], 6, 0.1, 3.0,
                       [{"op": "ADD", "from_herb": "", "to_herb": "药甲"}], [])
    fit_rows = {"fit": {"case_id": "fit", "text": "患者鼻痒反复"}}
    base = {"source_case_id": "fit", "trigger": {"logic": "all_of", "clauses": ["鼻痒"]},
            "ops": [{"op": "ADD", "to_herb": "药甲"}],
            "rationale": {"syndrome": ["证候甲"], "treatment": ["治法甲"]}}
    ok, reason, skill = validate_proposal_grounding(base, fit_rows, cue, normalizer, synonyms)
    assert ok and reason == "valid" and skill is not None
    bad = {**base, "source_case_id": "heldout"}
    assert validate_proposal_grounding(bad, fit_rows, cue, normalizer, synonyms)[1] == "source_not_in_fit"
    bad = {**base, "trigger": {"logic": "all_of", "clauses": ["喷嚏"]}}
    assert validate_proposal_grounding(bad, fit_rows, cue, normalizer, synonyms)[1] == "trigger_not_verbatim_in_cited_fit_case"
    bad = {**base, "ops": [{"op": "SUPPRESS", "from_herb": "药乙"}]}
    assert validate_proposal_grounding(bad, fit_rows, cue, normalizer, synonyms)[1] == "op_not_in_fit_residual_candidates"


def test_a_b_arms_are_separate_and_backbone_cannot_displace_b_add() -> None:
    a = TierAProfile(backbone=[{"herb": "底方药", "score": 0.8}], backbone_weight=2.0)
    b = TierBSkill("b1", "all_of", ["鼻痒"], [], [], [], "", [SkillOp("ADD", to_herb="条件药")], weight=0.6)
    d0 = [f"d{i}" for i in range(15)]
    only_a, _, _ = apply_skills_v3(d0, tier_a=a, tier_b=[b], include_a=True, include_b=False)
    only_b, _, _ = apply_skills_v3(d0, tier_a=a, tier_b=[b], include_a=False, include_b=True)
    full, _, _ = apply_skills_v3(d0, tier_a=a, tier_b=[b], include_a=True, include_b=True)
    assert "条件药" not in only_a
    assert "底方药" not in only_b
    assert "条件药" in full


def test_oos_operation_thresholds_are_per_op_and_exclude_satisfied_add() -> None:
    synonyms = TriggerSynonymTable(groups=[])
    skill = {"logic": "all_of", "clauses": ["鼻痒"],
             "ops": [SkillOp("ADD", to_herb="药甲"), SkillOp("ADD", to_herb="药乙")]}
    rows = []
    for i in range(6):
        rows.append({"case_id": str(i), "text": "鼻痒", "base_herbs": ["药乙"] if i == 0 else [],
                     "gold": ["药甲"] if i < 5 else []})
    fit_rates = {"add_base_rate": {"药甲": 0.1, "药乙": 0.1}}
    stats = evaluate_op_stats(skill, rows, fit_rates, synonyms)
    assert stats[0]["applied"] == 6 and stats[0]["passed"]
    assert stats[1]["applied"] == 5 and not stats[1]["passed"]


def test_pruned_ops_keep_corresponding_passing_statistics() -> None:
    ops = [
        SkillOp("REPLACE", from_herb="a", to_herb="x"),
        SkillOp("REPLACE", from_herb="b", to_herb="y"),
        SkillOp("REPLACE", from_herb="c", to_herb="z"),
    ]
    stats = [
        {"passed": False, "add_lift": 0.0},
        {"passed": False, "add_lift": 0.0},
        {"passed": True, "add_lift": 2.0, "applied": 6},
    ]
    kept_ops, kept_stats, pruned = prune_passing_ops(ops, stats)
    assert kept_ops == [ops[2]]
    assert kept_stats == [stats[2]]
    assert pruned == 2


def test_suppress_candidate_requires_shrunk_fp_rate_at_least_point_eight() -> None:
    synonyms = TriggerSynonymTable(groups=[])
    skill = {"logic": "all_of", "clauses": ["鼻痒"], "ops": [SkillOp("SUPPRESS", from_herb="误药")]}
    rows = [{"case_id": str(i), "text": "鼻痒", "base_herbs": ["误药"],
             "gold": [] if i < 4 else ["误药"]} for i in range(5)]
    stats = evaluate_op_stats(skill, rows, {"fp_by_herb": {"误药": 0.5}, "global_fp_rate": 0.5}, synonyms)
    assert stats[0]["applied"] == 5
    assert stats[0]["fp_rate"] < 0.80
    assert not stats[0]["passed"]


def test_llm_apply_has_one_compact_retry_and_keeps_programmatic_slots() -> None:
    class FakeLLM:
        def __init__(self) -> None:
            self.calls = []

        def chat_json(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            if len(self.calls) == 1:
                return SimpleNamespace(ok=False, data={}, raw="", finish_reason="length", error="invalid_json")
            return SimpleNamespace(ok=True, data={"herbs": ["藥甲"], "syndrome": "證候甲；證候乙", "treatment": "治法甲", "formula": "方劑甲",
                                   }, raw="{}", finish_reason="stop", error="")

    fake = FakeLLM()
    case = _case(999, split="val")
    d0 = Prediction(case.case_id, [f"原药{i}" for i in range(15)])
    agent = V3Agent(fake, d0_cache={case.case_id: d0}, tier_a=TierAProfile(), tier_b=[],
                    synonyms=TriggerSynonymTable(groups=[]), llm_apply=True)
    pred = agent.predict(case, MemoryState())
    assert pred.ok and pred.herbs == ["藥甲"]
    assert pred.syndrome == ["證候甲", "證候乙"]
    assert pred.treatment == ["治法甲"] and pred.formula == ["方劑甲"]
    assert len(fake.calls) == 2
    assert fake.calls[0][1]["max_tokens"] == 2048
    assert fake.calls[1][1]["sample_id"].endswith(":retry_compact")
    assert "d_skill" in fake.calls[0][0][1]["content"]
    assert '"d0"' not in fake.calls[0][0][1]["content"]


def test_rationale_string_and_array_fields_normalize_equivalently() -> None:
    assert normalize_terms("甲證，乙證；丙證") == ["甲證", "乙證", "丙證"]
    assert normalize_terms(["甲證", "乙證", "甲證"]) == ["甲證", "乙證"]


def test_herb_normalizer_extracts_name_and_herb_fields_from_dicts() -> None:
    herbs, rejected = normalize_herb_values([
        {"name": "藥甲", "herb": "不優先"},
        {"herb": "藥乙"},
        {"name": "", "herb": "藥丙"},
    ], HerbNormalizer())
    assert herbs == ["藥甲", "藥乙", "藥丙"]
    assert rejected == 0


def test_herb_normalizer_reads_json_and_python_container_strings_safely() -> None:
    json_herbs, json_rejected = normalize_herb_values('[{"name":"藥甲"},{"herb":"藥乙"}]')
    python_herbs, python_rejected = normalize_herb_values("[{'name': '藥丙'}, {'herb': '藥丁'}]")
    assert json_herbs == ["藥甲", "藥乙"]
    assert python_herbs == ["藥丙", "藥丁"]
    assert json_rejected == python_rejected == 0


def test_herb_normalizer_recovers_only_complete_named_fields_from_truncated_text() -> None:
    herbs, rejected = normalize_herb_values(
        '[{"name":"藥甲"}, {"herb": "藥乙"}, {"unknown":"不得入藥"'
    )
    assert herbs == ["藥甲", "藥乙"]
    assert rejected == 1
    preferred, preferred_rejected = normalize_herb_values('[{"name":"藥甲","herb":"藥乙"')
    assert preferred == ["藥甲"]
    assert preferred_rejected == 0
    unrecoverable, bad_count = normalize_herb_values('[{"name":"未閉合值}')
    assert unrecoverable == []
    assert bad_count == 1


def test_herb_normalizer_handles_mixed_lists_and_rejects_dirty_objects() -> None:
    herbs, rejected = normalize_herb_values([
        "藥甲", {"name": "藥乙"}, "藥甲", {"unknown": "髒字段"}, 17,
    ])
    assert herbs == ["藥甲", "藥乙"]
    assert rejected == 2
    hostile, hostile_rejected = normalize_herb_values("{'name': __import__('os').system('echo unsafe')}")
    assert hostile == []
    assert hostile_rejected == 1


def test_v3_agent_uses_safe_herb_parser_for_actual_apply_response() -> None:
    class FakeLLM:
        def chat_json(self, messages, **kwargs):
            return SimpleNamespace(ok=True, data={"herbs": [
                {"name": "藥甲"}, {"herb": "藥乙"}, {"unknown": "不得入药"}, "藥丙",
            ]}, raw="{}", finish_reason="stop", error="")

    case = _case(1000, split="val")
    d0 = Prediction(case.case_id, [f"原药{i}" for i in range(15)])
    agent = V3Agent(FakeLLM(), d0_cache={case.case_id: d0}, tier_a=TierAProfile(), tier_b=[],
                    synonyms=TriggerSynonymTable(groups=[]), llm_apply=True)
    pred = agent.predict(case, MemoryState())
    assert pred.ok
    assert pred.herbs == ["藥甲", "藥乙", "藥丙"]
    assert pred.meta["herb_parse_rejected_items"] == 1
