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
    client, reference = Sim(), Sim()
    run(cases, out, client, size=4, cold=4, stop=2, **variant)
    resumed, a = run(cases, out, client, size=4, cold=4, **variant)
    clean, b = run(samples(), tmp_path / "clean", reference, size=4, cold=4, **variant)
    assert client.log == reference.log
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


def test_reference_strata_and_prediction_key_validation(tmp_path):
    from compare_case_skills import compare, match

    from tcm_evo.caseskills.benchmark import publish

    rows = [replace(c, split="test", cid=f"t{c.cid}") for c in samples()[:10]]
    rows.append(replace(samples()[-1], split="test", cid="t10", cues=("异",)))
    ids = [replace(r, text="") for r in rows]
    publish(tmp_path, ids, {r.key: ["甲", "丁"] for r in ids}, score=False)
    aligned = match(tmp_path / "predictions.json", rows)
    invalid = [replace(rows[0], cid="unknown")] + rows[1:]
    with pytest.raises(ValueError, match="alignment"):
        match(tmp_path / "predictions.json", invalid)
    audit = {"seen_text": ["t1"], "ambiguous": ["t2"]}
    summary = compare(rows, {"primary": aligned, "same": aligned}, audit, samples(), "primary", 100)
    assert summary["n"]["one_ref"] == 1
    assert summary["n"]["many_refs"] == 10
    assert summary["n"]["clean_novel"] == 9
    assert summary["differences"]["same"]["row_p5"]["ci95"] == [0., 0.]
    assert summary["metrics"]["primary"]["many_refs"]["sdpr_p5"] == .4


def test_graph_report_requires_finished_selection(tmp_path):
    from report_case_skills import graph_check

    from tcm_evo.io import save_json

    history = [{"epoch": 10, "sdpr_p5": .4}, {"epoch": 20, "sdpr_p5": .25}]
    save_json(tmp_path / "selection.json", {"epoch": 10, "history": history})
    with pytest.raises(ValueError):
        graph_check(tmp_path, 5, 100)
    assert graph_check(tmp_path, 1, 100)["selected"] == 10
    save_json(tmp_path / "selection.json", {"epoch": 20, "history": history})
    with pytest.raises(ValueError):
        graph_check(tmp_path, 1, 20)


def test_contrast_excludes_self_and_unrevealed_support():
    from tcm_evo.caseskills.contrast import ContrastBook, predict

    cases = [Record(str(i), "train", ("词",), str(i % 2), VOCAB,
                    ("甲" if i % 2 else "乙")+str(i)) for i in range(64)]
    book = ContrastBook(VOCAB)
    for c in cases:
        book.observe(c, c.herbs, prediction=[], revealed=True)
    with pytest.raises(ValueError):
        book.prepare(cases[:-1])
    with pytest.raises(ValueError):
        book.prepare([replace(c, split="valid") for c in cases])
    book.prepare(cases)
    import numpy as np
    query = replace(cases[0], cid="novel", split="forward")
    obs = book.evidence(query)
    # A cue's own support must be removed from the conditional and population means.
    # Disjoint other cues still contribute a negative contrast against the population.
    assert obs[0]["Z"][obs[3].index("T乙")][0] > 0
    assert np.isfinite(obs[0]["Z"]).all()
    with pytest.raises(ValueError):
        book.evidence(cases[0])
    base = {**SKILL, "center": True}
    source = {"plan": [{"key": query.key, "cid": query.cid}], "candidates": [base],
              "arms": [{query.key: book.execute(base, obs)}], "drafts": {}, "terminology": {}}
    test = {"evidence": "(M-F-0.1*Z)/(N+8)", "rank": "0.1*A", "errors": True,
            "context": True, "center": True}
    assert canonical_json(predict([query], source, book, [test])) == canonical_json(
        predict([replace(query, target="8 9")], source, book, [test]))


@pytest.mark.parametrize("typed", [True, False])
def test_contrast_forward_order_guard_and_resume(tmp_path, typed):
    from forward_case_skills import partition

    from tcm_evo.caseskills.contrast import run as study

    class SimContrast(Sim):
        def chat_json(self, messages, **kwargs):
            if kwargs["task"] == "contrast":
                card = {"lesson": "contrast", "evidence": "(M-F-Z)/(N+8)", "rank": "0.1*A",
                        "gain": .1, "power": .5}
                return JSONResult({"skills": [card]})
            return super().chat_json(messages, **kwargs)

    src, dest = tmp_path / "original", tmp_path / "study"
    rows = [Record(str(i), "train", ("咳",), str(i % 2), VOCAB, "咳"+str(i)) for i in range(32)]
    run(rows, src, Sim(), size=4, cold=4, practice=True)
    prefix, future = partition(rows, cut=6, size=4, cold=4)
    assert len(prefix) == 24 and len(future) == 8

    class Guard:
        def __init__(self, record):
            self.record = record

        def __getattr__(self, attr):
            if attr == "herbs":
                artifacts = [read_json(p) for p in (dest / "rollouts").glob("*.json")]
                assert any(self.cid in {r["cid"] for r in obj["plan"]} and
                           all(self.key in a for a in obj["arms"] + obj["shadows"]) for obj in artifacts)
            return getattr(self.record, attr)

    cfg = {"size": 4, "cold": 4, "start": 1, "typed": typed}
    protected = [Guard(c) for c in prefix]
    study(protected, src, dest, SimContrast(), stop=3, **cfg)
    resumed, _ = study(protected, src, dest, SimContrast(), **cfg)
    clean, _ = study(prefix, src, tmp_path / "independent", SimContrast(), **cfg)
    assert resumed == clean
    assert read_json(dest / "rollouts/003.json")["shadows"]
    with pytest.raises(ValueError):
        study(prefix+future, src, dest, SimContrast(), **cfg)
    (dest / "rollouts/003.json").write_text("{}")
    with pytest.raises(ValueError, match="artifact"):
        study(prefix, src, dest, None, replay=True, **cfg)


def test_swap_guards_and_transfer(tmp_path):
    from tcm_evo.caseskills import swaps
    from tcm_evo.io import save_json

    class Select(Sim):
        def chat_json(self, messages, **kwargs):
            return JSONResult({"skills": [{"id": 0, "lesson": "test"}]})

    src = tmp_path / "simulated"
    output = tmp_path / "interrupted"
    vocab = tuple(f"词{i}" for i in range(32))
    rows = [Record(str(i), "train", ("重复",), "30", vocab, f"同证{i}") for i in range(50)]
    # Preserve 20 frequent filler words and offer a new candidate after the first block.
    rows[:10] = [replace(c, target=" ".join(map(str, range(20)))) for c in rows[:10]]
    order = list(vocab[:5]) + [vocab[30]] + list(vocab[6:20])
    for i in range(5):
        part = rows[i*10:i*10+10]
        save_json(src / "rollouts" / f"{i:03d}.json",
                  {"plan": [{"cid": c.cid, "key": c.key} for c in part],
                   "arms": [{c.key: order for c in part}]})

    class Guard:
        def __init__(self, row):
            self.row = row

        def __getattr__(self, key):
            if key == "herbs":
                file = output / "rollouts" / f"{int(self.row.cid)//10:03d}.json"
                obj = read_json(file)
                assert self.row.key in obj["deployed"] and self.row.key in obj["choices"]
            return getattr(self.row, key)

    cfg = {"cold": 10, "size": 10, "start": 1}
    protected = [Guard(c) for c in rows]
    swaps.run(protected, src, output, Select(), stop=3, **cfg)
    resume, head = swaps.run(protected, src, output, Select(), **cfg)
    full, _ = swaps.run(rows, src, tmp_path / "full", Select(), **cfg)
    assert resume == full
    with pytest.raises(ValueError):
        swaps.run([replace(rows[0], split="test")], src, output, None, **cfg)
    condition = ("6-7", vocab[30], "不限", "*")
    rules = {"bid": {"when": list(condition), "n": 10, "wins": 4, "losses": 1}}
    a = replace(rows[0], split="forward", cid="new")
    b = replace(a, target="3 4")
    rank = {a.key: order}
    left = swaps.plan([a], rank, head-{vocab[30]}, rules)
    right = swaps.plan([b], rank, head-{vocab[30]}, rules)
    assert left == right
    result = left["deployed"][a.key]
    assert result[4] == vocab[30] and set(result) == set(order)


def test_extra_ptm_rejects_overlap_and_projects_known_vocabulary():
    from extra_ptm import select

    index = {(("咳",), ("甲",)): ["同文", "另文"],
             (("咳",), ("甲", "罕")): ["标签投影碰撞"],
             (("喘",), ("甲", "罕")): ["另文"],
             (("喘",), ("乙", "罕")): ["独立主治"],
             (("未",), ("乙", "罕")): ["其他"],
             (("喘",), ("甲", "乙", "罕")): ["歧义一", "歧义二"]}
    rows, counts = select(index, {(("咳",), ("甲",))}, ("咳", "喘"), ("甲", "乙"))
    assert rows == [({"text": "独立主治", "cues": ["喘"]}, "1\t1")]
    assert counts["shared_text"] == counts["projected_overlap"] == counts["unseen_symptom"] == 1
    assert counts["ambiguous"] == 1 and counts["outside"] == 5


def test_repeated_credit_excludes_own_support_and_future():
    import numpy as np

    from tcm_evo.caseskills import credit
    from tcm_evo.caseskills.counterexample import Counterexamples

    past = [replace(c, text="声" if i % 2 else "a") for i, c in enumerate(samples())]
    book = Counterexamples(VOCAB)
    for c in past:
        book.observe(c, c.herbs, prediction=[], revealed=True)
    # With one supported cue no other cue can explain its credit.
    for _, _, levels in credit.evidence(past, book.seen, book.idx, chunk=3):
        for x in levels[1:]:
            np.testing.assert_allclose(x, levels[0], atol=1e-6)
    with pytest.raises(ValueError):
        list(credit.evidence(past[:-1], book.seen, book.idx))
    with pytest.raises(ValueError):
        list(credit.evidence([replace(c, split="test") for c in past], book.seen, book.idx))
    with pytest.raises(ValueError):
        credit.signals(book, past, past[:1], SKILL, {})
    query = replace(past[1], cid="future", split="test")
    card = {"lesson": "future", "rank": "P+B+X+Q+0.12*D"}
    left = credit.plan(book, past, [query], SKILL, {}, [card])
    right = credit.plan(book, past, [replace(query, target="7")], SKILL, {}, [card])
    assert canonical_json(left) == canonical_json(right)
    assert credit.parse(JSONResult({"skills": [card, {"rank": "X+Y", "lesson": "bad"}]})) == [card]


@pytest.mark.parametrize("mode", ["plain", "separate", "routed"])
def test_credit_guard_resume_and_counterfactual_prompts(tmp_path, mode):
    from tcm_evo.caseskills import credit
    from tcm_evo.caseskills.evolve import stream_order, windows

    class SimCredit(Sim):
        def chat_json(self, messages, **kwargs):
            if kwargs["task"] == "credit":
                self.log.append(canonical_json(messages))
                spec = {"source": "Q", "gain": 1, "power": 0, "smooth": .03, "linear": .1, "reciprocal": 0}
                return JSONResult({"skills": [{"rank": "P+Q+.1*D", "lesson": "charge",
                                               "text": "Q", "draft": ".1*D", "cut": 4,
                                               "brief": spec, "rich": {**spec, "source": "B"}}]})
            return super().chat_json(messages, **kwargs)

    original, dest = tmp_path / "original", tmp_path / "study"
    rows = [Record(str(i), "train", ("词",), str(i % 2), VOCAB, f"片段{i}") for i in range(28)]
    run(rows, original, Sim(), size=4, cold=4, practice=True)
    chunks = list(windows(stream_order(rows, 42), 4, 4))
    extra = {c.key: ["乙"] for batch in chunks[-2:] for c in batch}

    class Guard:
        def __init__(self, row):
            self.row = row

        def __getattr__(self, name):
            if name == "herbs":
                artifacts = [read_json(p) for p in (dest / "rollouts").glob("*.json")]
                assert any(self.cid in {pair["cid"] for pair in a["plan"]} and
                           all(self.key in arm for arm in a["arms"] + a["shadows"]) for a in artifacts)
            return getattr(self.row, name)

    cfg = {"size": 4, "cold": 4, "start": 1, "separate": mode == "separate", "routed": mode == "routed"}
    protected = [Guard(c) for c in rows]
    client = SimCredit()
    credit.run(protected, original, dest, client, extra, stop=3, **cfg)
    resumed = credit.run(protected, original, dest, client, extra, **cfg)[0]
    baseline = credit.run(rows, original, tmp_path / "clean", SimCredit(), extra, **cfg)[0]
    assert baseline == resumed
    assert read_json(dest / "rollouts/002.json")["shadows"]
    altered = [replace(c, target="9") if c.cid == chunks[-1][0].cid else c for c in rows]
    other, agent = tmp_path / "changed", SimCredit()
    run(altered, other, Sim(), size=4, cold=4, practice=True)
    credit.run(altered, other, tmp_path / "forward", agent, extra, **cfg)
    assert client.log == agent.log
    assert ((dest / "rollouts/006.json").read_bytes() ==
            (tmp_path / "forward/rollouts/006.json").read_bytes())
    with pytest.raises(ValueError):
        credit.run(rows, original, dest, None, {}, replay=True, **cfg)
    with pytest.raises(ValueError):
        credit.run(rows+[replace(rows[0], split="valid")], original, dest, None, extra, **cfg)


def test_credit_signed_support_and_routing_boundaries():
    import numpy as np

    from tcm_evo.caseskills.credit import route, routed_cards, separate_cards

    spec = {"source": "Q", "gain": 1, "power": 0, "smooth": .1, "linear": .1, "reciprocal": 0}
    obj = {"lesson": "test", "brief": spec, "rich": {**spec, "source": "J"}, "cut": 10}
    reply = JSONResult({"skills": [obj, {**obj, "cut": False}, {**obj, "brief": {**spec, "power": 7}}]})
    assert len(routed_cards(reply)) == 1
    env = {"W": np.array([[10], [11]]), "P": .2, "Q": -.1, "J": .3, "D": 1., "R": .2}
    np.testing.assert_allclose(route(routed_cards(reply)[0]["rank"], env), [[.2], [.4]])
    valid = {"lesson": "ok", "text": "Q", "draft": "Q+R+D*0.5"}
    cards = separate_cards(JSONResult({"skills": [valid, {**valid, "draft": "J+D"},
                                                  {**valid, "text": "D+Q"}]}))
    assert len(cards) == 1
    assert expression(cards[0]["rank"], False)({**env, "D": 0, "R": 0}) == pytest.approx(.1)


def test_clashing_training_replies_rejected(tmp_path):
    import sqlite3

    from tcm_evo.caseskills.replay import compact

    for n in (1, 2):
        with sqlite3.connect(tmp_path / f"c{n}") as con:
            con.execute("CREATE TABLE responses (key TEXT, value TEXT)")
            con.execute("INSERT INTO responses VALUES (?,?)", ("key", canonical_json(
                JSONResult({"rank": [str(n)]}).to_dict())))
    with pytest.raises(ValueError, match="conflicting"):
        compact(tmp_path / "c1", tmp_path / "out", tmp_path / "c2")


def test_attribute_program_and_memory_changes():
    import numpy as np
    from attribute_case_skills import analyze, decompose

    rows = [replace(r, split="valid", cues=(str(i),)) for i, r in enumerate(samples()[:2])]
    old = np.array([0., .4])
    early_with_late_evidence = np.array([.2, .6])
    late_with_early_evidence = np.array([.2, .2])
    final = np.array([.6, .4])
    values = {2112: {"early": old, "observed": old, "late": late_with_early_evidence},
              12352: {"routed": old},
              21755: {"early": early_with_late_evidence, "observed": final, "late": final, "static": old,
                          "fixed": old, "routed": final}}
    metrics = decompose(rows, values)["effects"]
    assert metrics["mean_evidence"]["delta"] == pytest.approx(.25)
    assert metrics["mean_program"]["delta"] == pytest.approx(.05)
    assert metrics["interaction"]["delta"] == pytest.approx(.1)
    with pytest.raises(ValueError):
        analyze(samples(), {}, None)


def test_prompt_ablation_removes_guidance_but_keeps_output_schema():
    from probe_case_skills import instructions, restore

    from tcm_evo.caseskills.credit import ROUTE

    assert "错误观察" in ROUTE and "错误观察" not in instructions()
    assert "第一条以Q为主" not in instructions()
    assert instructions().split("输出严格JSON对象")[1] == ROUTE.split("输出严格JSON对象")[1]
    with pytest.raises(ValueError):
        restore({})


def test_prompt_repeats_use_identical_requests_in_distinct_slots():
    from repeat_case_skills import CONDITIONS, collect, measure

    class Fake:
        def __init__(self):
            self.calls = []

        def chat_json(self, messages, **kwargs):
            self.calls.append((canonical_json(messages), kwargs["sample_key"]))
            return JSONResult({"skills": []})

    llm = Fake()
    slots = collect({"history": "one"}, llm, copies=3)
    assert len(set(llm.calls)) == 12
    assert len({m for m, _ in llm.calls}) == 4
    assert len({k for _, k in llm.calls}) == 3
    rows = [replace(c, split="valid", target="0", cues=(str(i),)) for i, c in enumerate(samples())]
    preds = []
    for slot in slots:
        for name in CONDITIONS:
            if name.endswith("feedback"):
                slot[name]["rank"] = {"source": "Q"}
        preds.append({name: {c.key: ["甲"] if name.endswith("feedback") else [] for c in rows}
                      for name in CONDITIONS})
    report = measure(rows, slots, preds)
    assert report["effects"]["hints"]["delta"] == 0.
    assert report["effects"]["feedback"]["ci95"] == pytest.approx([.2, .2])
    with pytest.raises(ValueError):
        measure(samples(), slots, preds)


@pytest.mark.parametrize("patching", [False, True])
def test_feedback_pairs_commit_before_reveal_and_resume(tmp_path, patching):
    from feedback_case_skills import assess, plan
    from feedback_case_skills import run as learn_pairs

    from tcm_evo.caseskills.counterexample import Counterexamples

    output = tmp_path / "paired"
    spec = {"source": "Q", "gain": 1, "power": 0, "smooth": .1, "linear": .1, "reciprocal": 0}
    group = [{"cut": i, "brief": spec, "rich": {**spec, "gain": i/2}} for i in (1, 2, 3)]
    bank = [group, list(reversed(group))]
    batches = [samples()[i:i+4] for i in (0, 4, 8)]
    drafts = {c.key: ["甲", "乙"] for batch in batches[1:] for c in batch}

    class Compare:
        def __init__(self):
            self.calls = []

        def chat_json(self, messages, **kwargs):
            self.calls.append(canonical_json(messages))
            if kwargs["task"] == "amend":
                return JSONResult({"skills": [{"lesson": "adjust", "side": "rich", "field": "power", "value": .1}]})
            feedback = "本轮反馈" in messages[-1]["content"]
            rule = {"choice": 1 if feedback else 0, "lesson": "new", "cut": 8, "brief": spec, "rich": spec}
            return JSONResult({"skills": [rule]})

    class Guard:
        def __init__(self, c, window):
            self.row, self.window = c, window

        def __getattr__(self, name):
            if name == "herbs" and self.window > 0:
                obj = read_json(output / "rollouts" / f"{self.window-1}.json")
                assert all(self.row.key in a for a in obj["ranks"].values())
                assert [self.row.cid, self.row.key] in obj["cases"]
            return getattr(self.row, name)

    def checkpoints(parts):
        book = Counterexamples(VOCAB)
        for chunk in parts:
            for c in chunk:
                book.observe(c, c.herbs, revealed=True, prediction=[])
            yield len(book.seen), book, SKILL, {}

    guarded = [[Guard(c, i) for c in chunk] for i, chunk in enumerate(batches)]
    client, uninterrupted = Compare(), Compare()
    extra = {"initial": client} if patching else {}
    learn_pairs(guarded, checkpoints(guarded), drafts, output, bank, client, stop=1, **extra)
    state, book, past, skill = learn_pairs(guarded, checkpoints(guarded), drafts, output, bank, client, **extra)
    clean = learn_pairs(batches, checkpoints(batches), drafts, tmp_path / "fresh", bank, uninterrupted,
                        initial=uninterrupted if patching else None)
    assert clean[0] == state
    assert client.calls == uninterrupted.calls
    assert all(s["feedback"]["choice"] == 1 and s["masked"]["choice"] == 0 for s in state["slots"])
    assert all(len(s["feedback"]["rules"]) == 4 for s in state["slots"])
    masked = client.calls[2 if patching else 1]
    assert "本轮反馈" in client.calls[0] and "本轮反馈" not in masked
    assert "过去反馈" not in masked
    future = [replace(c, cid=f"v{c.cid}", split="valid") for c in batches[2]]
    bare = {c.key: ["甲", "乙"] for c in future}
    left = plan(book, past, skill, future, bare, state["slots"])
    right = plan(book, past, skill, [replace(c, target="7") for c in future], bare, state["slots"])
    assert canonical_json(left) == canonical_json(right)
    assert len(assess(future, state, left)["blocks"]) == 2
    with pytest.raises(ValueError):
        learn_pairs(batches[:-1]+[future], checkpoints(batches), drafts, output, bank, client)
    with pytest.raises(ValueError):
        plan(book, past, skill, batches[2], bare, state["slots"])
    (output / "rollouts/1.json").write_text("{}")
    with pytest.raises(ValueError, match="rollout"):
        learn_pairs(guarded, checkpoints(guarded), drafts, output, bank, None, frozen=True, **extra)


def test_only_new_bounded_changes_can_alter_a_rule():
    from feedback_case_skills import changes

    spec = {"source": "Q", "gain": 1, "power": 0, "smooth": .1, "linear": .1, "reciprocal": 0}
    initial = {"cut": 10, "brief": spec, "rich": spec}
    edit = {"side": "rich", "field": "power", "value": .3, "lesson": "reason"}
    rules = changes(initial, JSONResult({"skills": [edit, edit]}))
    assert rules == [{**initial, "rich": {**spec, "power": .3}}]
    for move in ({"value": 0}, {"field": "bad"}, {"side": "rich-mismatch"}, {"value": 2}):
        assert not changes(initial, JSONResult({"skills": [{**edit, **move}]}))
    assert initial["rich"]["power"] == 0
