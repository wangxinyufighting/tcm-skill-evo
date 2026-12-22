from __future__ import annotations

import os
import sys
from pathlib import Path

for _thread_bound in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_bound] = "2"

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rskill.methods.archskill import (  # noqa: E402
    apply_rule_scores,
    build_rule_candidates,
    clip_context,
    estimate_tokens,
    fit_prototype_model,
    merge_small_clusters,
    ranked_prediction,
    render_context,
    score_rule_candidate,
    select_rules,
    strict_clauses,
    text_folds,
)
from analyze_archskill_bound import _markdown_table, paired_bootstrap, verify_markdown, holm  # noqa: E402


def test_markdown_method_separator_cannot_break_table():
    table = _markdown_table(["方法", "分数"], [["router_centroid|card_only", 1]])
    assert "router_centroid / card_only" in table
    assert verify_markdown(table)["rows_including_headings"] == 3
    with pytest.raises(ValueError):
        verify_markdown(table + "\n| x | y | z |")
    with pytest.raises(ValueError):
        _markdown_table(["a"], [["one", "two"]])


def test_holm_stepdown_and_pairing_ids():
    rows = [{"p_value": p} for p in (.11, .02, .03)]
    holm(rows)
    assert [v["p_holm"] for v in rows] == pytest.approx([.11, .06, .06])
    a = {d: [{"case_ref": "A", "text_key_hash": "h", "m": 1}] for d in ("108635", "124126", "182")}
    b = {d: [{**x[0], "case_ref": "B"}] for d, x in a.items()}
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, ["m"], n_boot=20)


def _synthetic_training_rows():
    texts, herbs, d0 = [], [], []
    for i in range(45):
        cue = ("咳嗽", "胸闷", "鼻塞")[i % 3]
        texts.append(f"{cue}，持续不适，组别{i % 3}")
        herbs.append(("药甲", "药乙") if i % 3 == 0 else (("药丙", "药丁") if i % 3 == 1 else ("药戊", "药己")))
        d0.append(("药乙", "药丙") if i % 2 else ("药甲", "药丁"))
    return texts, herbs, d0


def test_grouped_folds_keep_text_key_together_and_cover_rows():
    keys = ["a", "a", "b", "c", "c", "d", "e", "f", "g", "h"]
    folds = text_folds(keys, n_folds=5, seed=42)
    flattened = [i for fold in folds for i in fold]
    assert sorted(flattened) == list(range(len(keys)))
    fold_of = {i: f for f, values in enumerate(folds) for i in values}
    assert fold_of[0] == fold_of[1]
    assert fold_of[3] == fold_of[4]


def test_small_clusters_merge_to_nearest_valid_center():
    labels = np.array([0] * 6 + [1] * 2 + [2] * 4)
    centers = np.array([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0]])
    merged, final_centers, audit = merge_small_clusters(labels, centers, min_size=3)
    assert audit["actual_cluster_count"] == 2
    assert audit["min_cluster_size"] >= 3
    assert len(final_centers) == 2
    assert np.count_nonzero(merged == merged[0]) == 8


def test_three_routers_return_only_prototype_probabilities_from_x():
    texts, herbs, d0 = _synthetic_training_rows()
    model = fit_prototype_model(texts, herbs, d0, requested_c=3)
    query = model.transform(["咳嗽，夜间不适"])
    for route in ("router_centroid", "router_medoid", "router_linear"):
        before = model.route_probabilities(query, route)
        assert before.shape == (1, model.cluster_count)
        assert np.isclose(before.sum(), 1.0)
        # Mutating gold-bearing fields after fit cannot change inference output.
        model.train_herbs = tuple(("changed",) for _ in model.train_herbs)
        model.cards = [{"cluster": i, "full_formula_scores": {"changed": 1.0}, "suppress_herbs": []}
                       for i in range(model.cluster_count)]
        after = model.route_probabilities(query, route)
        np.testing.assert_allclose(before, after)


def test_card_only_never_fills_from_d0():
    from rskill.methods.archskill import blend_scores

    card = {"药甲": 0.7, "药乙": 0.2}
    result = blend_scores(card, ["药丙", "药丁"], 0.0)
    assert ranked_prediction(result) == ["药甲", "药乙"]
    assert "药丙" not in result and "药丁" not in result


def test_strict_clause_and_residual_candidates_are_source_batch_only():
    assert strict_clauses("咳嗽，胸闷")[:2] == ["咳嗽", "胸闷"]
    texts = ["咳嗽"] * 6
    gold = [("药甲",), ("药甲",), ("药甲",), ("药乙",), ("药甲",), ("药乙",)]
    scores = [{"药乙": 1.0} for _ in texts]
    batches = [0, 0, 1, 1, 2, 2]
    candidates = build_rule_candidates(texts, gold, scores, batches)
    candidate = next(x for x in candidates if x["source_batches"] == [0] and x["op"]["kind"] == "ADD")
    judged = score_rule_candidate(candidate, texts, gold, scores, batches, [set()] * len(texts))
    assert judged["evidence"]["validation_support"] == 4
    assert judged["evidence"]["source_batch_excluded"] is True
    assert judged["evidence"]["eb_delta"] > 0


def test_context_budget_uses_exact_shared_estimator():
    card = {"cluster": 0, "base_formula_herbs": [{"herb": f"药{i}", "p": 0.5 - i * 0.01} for i in range(18)],
            "suppress_herbs": [], "high_frequency_cues": ["咳嗽"]}
    rules = [{"cue": "咳嗽", "op": {"kind": "ADD", "herb": f"药{i}"},
              "evidence": {"source_support": 10, "validation_support": 15, "eb_delta": 0.01}}
             for i in range(40)]
    limit = estimate_tokens(render_context([card], rules[:3]))
    text, cards, included = clip_context([card], rules, limit)
    assert estimate_tokens(text) == limit
    assert cards == [card]
    assert len(included) == 3
    assert "药3" not in apply_rule_scores({}, included, "咳嗽")
    assert clip_context([card], rules, 1) == ("", [], [])


def test_strict_matcher_full_punctuation_aliases_and_no_arbitrary_fragment():
    sentence = "晨起嗳气加重"
    assert strict_clauses("晨起 嗳气加重：薄白苔、胸闷…夜寐不安") == [sentence, "苔薄白", "胸闷", "眠差"]
    assert "苔薄白" in strict_clauses("查见舌苔薄白")
    assert "咳嗽" not in strict_clauses("干咳无痰")
    assert "嗳气加" not in strict_clauses(sentence)
    assert strict_clauses("甲" * 13) == []
    texts = [sentence, sentence, "夜间" + sentence, sentence, "嗳气加", "晨起嗳气"]
    scores = [{"药乙": 1.0} for _ in texts]
    gold = [("药甲",)] * 6
    batches = [0, 0, 1, 1, 2, 2]
    proposals = build_rule_candidates(texts, gold, scores, batches)
    r = next(x for x in proposals if x["op"]["kind"] == "ADD")
    assert r["cue"] == sentence and r["trigger_type"] == "clause"
    assert score_rule_candidate(r, texts, gold, scores, batches, set())["evidence"]["validation_support"] == 1
    selected, audit = select_rules([r], texts, gold, scores, batches, set(), 40)
    assert sentence not in str(audit)
    assert "药甲" in apply_rule_scores({}, selected, "胸闷（晨起 嗳气加重）")
    assert "药甲" not in apply_rule_scores({}, selected, "夜间" + sentence)


def test_duplicate_sources_are_unioned_before_scoring_counting_and_reading():
    texts = ["便秘", "大便干结", "排便困难", "便秘", "便秘", "便秘", "便秘", "便秘"]
    gold = [("药甲",)] * 5 + [("药乙",)] * 3
    scores = [{"药乙": 0.25} for _ in texts]
    batches = [0, 0, 1, 1, 2, 2, 3, 4]
    proposals = build_rule_candidates(texts, gold, scores, batches)
    assert sorted(p["op"]["kind"] for p in proposals) == ["ADD", "REPLACE", "SUPPRESS"]
    rule = next(p for p in proposals if p["op"]["kind"] == "ADD")
    assert rule["support_by_batch"] == {"0": 2, "1": 2}
    evidence = score_rule_candidate(rule, texts, gold, scores, batches, set())["evidence"]
    assert evidence["validation_support"] == 4
    assert evidence["validation_by_batch"] == {2: 2, 3: 1, 4: 1}
    alias = {**rule, "cue": "排便困难"}
    assert apply_rule_scores({}, [rule, alias], "便秘") == {"药甲": 0.35}
    assert render_context([], [rule, alias]) == render_context([], [rule])
    assert len(clip_context([], [rule, alias], None)[2]) == 1
    all_sources = build_rule_candidates(texts, [("药甲",)] * 8, scores, [0, 0, 1, 1, 2, 2, 3, 3])
    chosen, audit = select_rules(all_sources, texts, gold, scores, [0, 0, 1, 1, 2, 2, 3, 3], set(), 10)
    assert not chosen and all(r["reason"] == "no_complement_hits" for r in audit)


def test_paired_bootstrap_self_comparison_is_exact_zero():
    docs = {}
    for doctor in ("108635", "124126", "182"):
        docs[doctor] = [
            {"text_key_hash": f"{doctor}-a", "nc_f1@15_40": 0.2, "f1@15": 0.3},
            {"text_key_hash": f"{doctor}-b", "nc_f1@15_40": 0.5, "f1@15": 0.6},
        ]
    result = paired_bootstrap(docs, docs, ["nc_f1@15_40", "f1@15"], n_boot=100, seed=42)
    for value in result.values():
        assert value["diff_macro_equal_doctor"] == 0.0
        assert value["ci95"] == [0.0, 0.0]
        assert value["p_value"] == 1.0


def test_nested_calibration_uses_only_outer_fit_and_fold_core():
    import analyze_archskill_bound as runner

    x, y, drafts = _synthetic_training_rows()
    rows = [dict(text=t, text_key=str(i), gold=y[i], split="train") for i, t in enumerate(x)]
    fit = list(range(36))
    expected = runner._nested_config(rows, fit, drafts)
    for i in range(36, len(rows)):
        rows[i] = dict(text="留出分组", text_key=str(i), gold=("新药",))
        drafts[i] = ("新草药",)
    assert expected == runner._nested_config(rows, fit, drafts)
    assert sorted(sum(expected["inner_holdout_indexes"], [])) == fit
    assert len(expected["grid"]) == 135


def test_nested_vector_scores_match_individual_card_scoring():
    import analyze_archskill_bound as runner
    from rskill.methods.archskill import FoldSpace, card_score_map, card_suppress_union, metrics

    x, y, drafts = _synthetic_training_rows()
    fit = 30
    space = FoldSpace.fit(x[:fit])
    model = fit_prototype_model(x[:fit], y[:fit], drafts[:fit], 3, fold_space=space)
    q = model.transform(x[fit:])
    core = {"药甲", "药乙"}
    drafts[fit] = ("新药",)
    for (route, k, weight), total in runner._calibration_scores(model, q, drafts[fit:], y[fit:], core):
        order, p = model.route_rank(q, route)
        reference = 0.0
        for i, rank in enumerate(order[:, :k]):
            w = p[i, rank] / p[i, rank].sum()
            veto = card_suppress_union(model, rank, w)
            scores = runner.blend(card_score_map(model, rank, w), [h for h in drafts[fit+i] if h not in veto], weight)
            m = metrics(ranked_prediction(scores), y[fit+i], core)
            reference += (m["nc_f1@15"] + m["f1@15"]) / 2
        assert total == pytest.approx(reference)
