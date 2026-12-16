from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tcm_evo.caseskills.benchmark import Record, metric_rows
from tcm_evo.caseskills.evolve import roll, run
from tcm_evo.caseskills.program import Notebook, expression
from tcm_evo.io import canonical_json, read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError

VOCAB = tuple("甲乙丙丁戊己庚辛壬癸")
SKILL = {"lesson": "test", "evidence": "(C-N*P)/(N+10)", "rank": "P+A+B+X+D*0.1"}


def samples():
    return [Record(str(i), "train", ("咳",), f"{i % 2} 3", VOCAB, f"咳嗽{i}") for i in range(12)]


class Sim:
    def __init__(self, fail=False):
        self.log = []
        self.fail = fail

    def chat_json(self, messages, **kwargs):
        self.log.append(messages)
        if kwargs["task"] == "induce":
            if self.fail:
                raise LLMTransportError("offline synthetic error")
            return JSONResult({"skills": [SKILL]}, raw=json.dumps({"skills": [SKILL]}))
        if kwargs["task"] == "repair":
            card = {"lesson": "counterfactual", "evidence": "(M-F)/(N+8)", "rank": "0.1*A/sqrt(W+2)"}
            return JSONResult({"skills": [card]}, raw=json.dumps({"skills": [card]}))
        return JSONResult({"rank": list(VOCAB)})

    def map(self, fn, items):
        return list(map(fn, items))


def test_reference_selection_first_tie_and_multiplicity():
    rows = [replace(c, target=y) for c, y in zip(samples(), ["0 3", "1", "0 1 2 3"])]
    metrics = metric_rows(rows, {c.key: ["甲", "乙"] for c in rows}, ks=(1, 2))
    assert metrics[1]["row_p1"] == 0
    assert metrics[1]["sdpr_r1"] == 0.5
    assert [m["sdpr_p2"] for m in metrics] == [1, 1, 1]
    assert [m["row_p2"] for m in metrics] == [0.5, 0.5, 1.]
    assert metrics[1]["sdpr_r2"] == 0.5


def test_reference_ndcg_and_rank_mrr():
    import math

    case = replace(samples()[0], target="2 0 3")
    metric = metric_rows([case], {case.key: ["乙", "甲"]}, ks=(2,), extended=True)[0]
    assert metric["sdpr_ndcg2"] == pytest.approx(1/math.log2(3))
    assert metric["row_ndcg2"] == pytest.approx(1/(math.log2(3)+1))
    assert metric["sdpr_rmrr2"] == pytest.approx(1/3)


def test_blind_and_isolated():
    book = Notebook(VOCAB)
    for c in samples()[:4]:
        book.observe(c, c.herbs, revealed=True)
    with pytest.raises(ValueError):
        book.observe(replace(samples()[5], split="valid"), (), revealed=True)
    with pytest.raises(ValueError):
        book.observe(samples()[5], (), revealed=False)
    with pytest.raises(ValueError):
        book.evidence(samples()[0])
    a, b = Sim(), Sim()
    x = roll(samples()[4:], book, [SKILL], a, 3)
    y = roll([replace(c, target="2 6") for c in samples()[4:]], book, [SKILL], b, 3)
    assert canonical_json(x) == canonical_json(y)
    assert canonical_json(a.log) == canonical_json(b.log)


@pytest.mark.parametrize("variant", [{}, {"revised": True}, {"gated": True}, {"center": True}, {"errors": True},
                                     {"repair": True}, {"transfer": True}, {"practice": True}])
def test_resume_and_disk_guard(tmp_path, variant):
    out = tmp_path / "broken"

    class Guard:
        def __init__(self, row):
            self.row = row

        def __getattr__(self, key):
            if key == "herbs":
                artifacts = [read_json(p) for p in (out / "rollouts").glob("*.json")]
                assert any(all(self.key in arm for arm in obj["arms"] + obj.get("shadows", []) + obj.get("attempts", []))
                           and self.cid in {p["cid"] for p in obj["plan"]} for obj in artifacts)
            return getattr(self.row, key)

    cases = [Guard(c) for c in samples()]
    with pytest.raises(LLMTransportError):
        run(cases, out, Sim(True), size=4, cold=4, **variant)
    assert not (out / "state.json").exists()
    run(cases, out, Sim(), size=4, cold=4, stop=2, **variant)
    resumed, a = run(cases, out, Sim(), size=4, cold=4, **variant)
    clean, b = run(samples(), tmp_path / "clean", Sim(), size=4, cold=4, **variant)
    assert resumed == clean
    assert (out / "state.json").read_bytes() == (tmp_path / "clean/state.json").read_bytes()
    assert a.support == b.support
    assert all((a.counts(t) == b.counts(t)).all() for t in a.support)
    if variant.get("repair") or variant.get("transfer") or variant.get("practice"):
        assert a.events == b.events
        assert read_json(out / "rollouts/001.json")["shadows"]
    (out / "rollouts/000.json").write_text("{}")
    with pytest.raises(ValueError, match="modified"):
        run(cases, out, Sim(), size=4, cold=4, **variant)


@pytest.mark.parametrize("s", ["P.__class__", "open('x')", "N[0]", "P" * 351, "sum(P)", "min(P,P,P)"])
def test_dsl_rejects_non_arithmetic(s):
    with pytest.raises(ValueError):
        expression(s, True)


def test_forward_rule_gate_and_snapshot():
    from tcm_evo.caseskills.revision import assign, live_rules

    rules = {"甲": {"keep": 0.5, "also": ["乙"]}}
    state = {"rules": rules}
    a, _, b, _, c = samples()[:5]
    records = {r.key: {"without": ["乙"], "changes": {"甲": ["甲"]}} for r in (a, b)}
    assert live_rules(state) == {}
    assign(state, [a, b], records)
    assert live_rules(state) == rules
    artifact = roll([c], Notebook(VOCAB), [SKILL], Sim(), 1, rules)
    before = canonical_json(artifact)
    rules["新"] = {"keep": 0.0, "also": []}
    assert canonical_json(artifact) == before
    records[c.key] = {"without": ["甲"], "changes": {"甲": ["乙"]}}
    assign(state, [c], records)
    assign(state, [c], records)
    assert not live_rules(state)


def test_null_association_removes_prior_repetition():
    book = Notebook(VOCAB)
    for row in samples()[:6]:
        book.observe(row, row.herbs, revealed=True)
    obs = book.evidence(samples()[6])
    one = {"evidence": "C/(N+4)", "rank": "P+A+B+X", "center": True}
    biased = {**one, "evidence": "C/(N+4)+2*P"}
    assert book.execute(one, obs) == book.execute(biased, obs)


def test_trigger_error_counts_and_blind_rollout():
    from tcm_evo.caseskills.counterexample import Counterexamples

    book = Counterexamples(VOCAB)
    for c in samples()[:4]:
        book.observe(c, c.herbs, revealed=True, prediction=["乙", "丙", "OOV"])
    signals, _, _, cells = book.evidence(samples()[4])
    i = cells.index("K咳")
    assert signals["M"][i, :4].tolist() == [2, 0, 0, 4]
    assert signals["F"][i, :4].tolist() == [0, 2, 4, 0]
    skill = {**SKILL, "evidence": "(C+M-F)/(N+2)", "errors": True, "center": True}
    a, b = Sim(), Sim()
    assert roll(samples()[4:], book, [skill], a, 3) == roll(
        [replace(c, target="2 6") for c in samples()[4:]], book, [skill], b, 3)
    assert canonical_json(a.log) == canonical_json(b.log)
    with pytest.raises(ValueError):
        book.observe(replace(samples()[5], split="test"), (), revealed=True, prediction=[])
    with pytest.raises(ValueError):
        book.evidence(samples()[0])


def test_placebo_preserves_candidate_set_and_report_columns():
    import numpy as np
    from compare_case_skills import ENDPOINTS, paired_ci, report
    from eval_case_skills import freeze

    assert np.array_equal(paired_ci(["a", "b", "b"], np.ones((3, 1)), repeats=128), [[1., 1.]])
    summary = {"n": {"all": 3}, "split": "valid", "n_groups": 2, "bootstrap": 128, "primary": "A",
               "metrics": {"A": {"all": dict(zip(ENDPOINTS, [.40, .50, .20, .30, .10])),
                                  "novel_text": {"row_p5": .35}}}}
    assert "| A | 40.00 | 20.00 | 50.00 | 30.00 | 10.00 | 35.00 |" in report(summary)
    book = Notebook(tuple(str(i) for i in range(30)))
    for i, c in enumerate(samples()[:8]):
        book.observe(c, [str(i)], revealed=True)
    rows = samples()[8:]
    drafts = {r.key: ["29", "28", "27"] for r in rows}
    ranks = freeze(book, SKILL, rows, drafts, ["agent", "same_pool"])
    for row in rows:
        assert len(ranks["agent"][row.key]) == 20
        assert set(ranks["agent"][row.key]) == set(ranks["same_pool"][row.key])


def test_future_repair_admission_and_reversal():
    from tcm_evo.caseskills.repair import grade

    card = {"evidence": "M-F", "rank": "A"}
    state = {"repairs": [{"skill": card, "net": 0., "n": 0, "windows": 0, "wins": 0, "losses": 0}]}
    base = {"row_p5": .4, "row_p20": .25}
    increase = [base, {"row_p5": .5, "row_p20": .25}]
    assert grade(state, [card], increase, 100) is None
    assert grade(state, [card], increase, 100) == card
    assert grade(state, [card], [base, {"row_p5": .1, "row_p20": .15}], 100) is None
    with pytest.raises(ValueError):
        grade(state, [{"evidence": "F"}], increase, 100)


def test_offline_replay_bound_to_original_prompt(tmp_path):
    import sqlite3

    from tcm_evo.caseskills.replay import Replay, compact, request_key

    path = tmp_path / "cache.sqlite"
    messages = [{"role": "user", "content": "private text"}]
    settings = {"task": "rank", "temperature": 0, "sample_key": "deterministic"}
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE responses (key TEXT, value TEXT)")
    response = JSONResult({"rank": ["甲"]}, raw="raw transcript outside the schema")
    db.execute("INSERT INTO responses VALUES (?,?)", (request_key(messages, **settings),
                                                    canonical_json(response.to_dict())))
    db.commit()
    db.close()
    out = tmp_path / "generated.json"
    compact(path, out)
    assert "private text" not in out.read_text(encoding="utf8")
    assert "raw transcript" not in out.read_text(encoding="utf8")
    llm = Replay(out)
    assert llm.chat_json(messages, **settings).data == response.data
    with pytest.raises(LLMTransportError):
        llm.chat_json(messages + messages, **settings)
    assert llm.usage_snapshot()["requests"] == 0
