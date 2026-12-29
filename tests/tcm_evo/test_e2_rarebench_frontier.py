from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_e2_rarebench_scope_frontier as E2


def _synthetic_cases():
    train = [
        {"cid": "tr1", "cohort": "H1", "text_key": "k1", "hpo_codes": ["HP:1", "HP:2"], "phenotypes": ["P1", "P2"], "primary_disease": "Disease Alpha", "diseases": ["Disease Alpha"], "gold_alias_groups": [["disease alpha"]]},
        {"cid": "tr2", "cohort": "H1", "text_key": "k2", "hpo_codes": ["HP:1", "HP:3"], "phenotypes": ["P1", "P3"], "primary_disease": "Disease Alpha", "diseases": ["Disease Alpha"], "gold_alias_groups": [["disease alpha"]]},
        {"cid": "tr3", "cohort": "H2", "text_key": "k3", "hpo_codes": ["HP:4", "HP:5"], "phenotypes": ["P4", "P5"], "primary_disease": "Disease Beta", "diseases": ["Disease Beta"], "gold_alias_groups": [["disease beta"]]},
    ]
    eval_c = [
        {"cid": "ev1", "cohort": "H1", "text_key": "e1", "hpo_codes": ["HP:1", "HP:2"], "phenotypes": ["P1", "P2"], "primary_disease": "Disease Alpha", "diseases": ["Disease Alpha"], "gold_alias_groups": [["disease alpha"]], "is_seen": True},
        {"cid": "ev2", "cohort": "H2", "text_key": "e2", "hpo_codes": ["HP:9", "HP:10"], "phenotypes": ["P9", "P10"], "primary_disease": "Disease Gamma", "diseases": ["Disease Gamma"], "gold_alias_groups": [["disease gamma"]], "is_seen": False},
    ]
    ic = {"HP:1": 1.0, "HP:2": 5.0, "HP:3": 4.0, "HP:4": 5.0, "HP:5": 4.5, "HP:9": 6.0, "HP:10": 6.0}
    return train, eval_c, ic


def test_hpo_ic_baselines_and_closed_set_unseen_behavior():
    train, eval_c, ic = _synthetic_cases()
    p_prof = E2.predict_hpo_ic_disease_profile(train, eval_c, ic)
    p_knn = E2.predict_hpo_ic_case_knn(train, eval_c, ic)
    assert p_prof["ev1"][0] == "Disease Alpha"
    assert p_knn["ev1"][0] == "Disease Alpha"
    # Unseen disease with disjoint HPO codes produces empty/0-hit on closed-set matchers
    ev_prof = E2.evaluate_predictions(p_prof, eval_c, n_boot=100)
    assert ev_prof["seen_hit@1"] == 1.0
    assert ev_prof["unseen_hit@1"] == 0.0


def test_deterministic_abstention_frontier_recovers_unseen_without_losing_seen():
    _, eval_c, _ = _synthetic_cases()
    # Memory gets seen right (1.0) but hijacks unseen (0.0); S0 gets seen wrong (0.0) and unseen right (1.0)
    mem_preds = {"ev1": ["Disease Alpha"], "ev2": ["Disease Alpha"]}
    s0_preds = {"ev1": ["Disease Beta"], "ev2": ["Disease Gamma"]}
    scores = {"ev1": 0.80, "ev2": 0.15}

    fr = E2.sweep_deterministic_abstention_frontier(
        mem_preds, s0_preds, scores, eval_c, [0.0, 0.50, 0.95], s0_seen_hit1=0.0, s0_unseen_hit1=1.0, n_boot=100
    )
    by_t = {r["tau"]: r for r in fr}
    # At tau=0.0: no abstention -> unseen collapses to 0.0
    assert by_t[0.0]["seen_hit@1"] == 1.0 and by_t[0.0]["unseen_hit@1"] == 0.0
    # At tau=0.50: abstains cleanly on ev2 (unseen) -> BOTH seen=1.0 AND unseen=1.0!
    assert by_t[0.50]["seen_hit@1"] == 1.0 and by_t[0.50]["unseen_hit@1"] == 1.0
    assert by_t[0.50]["abstain_rate_seen"] == 0.0 and by_t[0.50]["abstain_rate_unseen"] == 1.0
    # At tau=0.95: abstains on all -> recovers pure S0
    assert by_t[0.95]["seen_hit@1"] == 0.0 and by_t[0.95]["unseen_hit@1"] == 1.0
