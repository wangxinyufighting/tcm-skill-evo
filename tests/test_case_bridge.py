from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_order_bridge import PRESENTATIONS, combined_outputs
from bridge_inputs import isolate
from guard_bridge import contributions, screen
from learn_bridge import active, inherited, mem
from order_bridge import ORDERS, Display, reorder
from test_case_readings import Checked
from test_case_repeat import example_bank
from test_case_scoped import examples

from tcm_evo.caseskills import bridge as b
from tcm_evo.caseskills import repeat_rules, slot_edits
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Voice:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **kwargs):
        self.calls.append(messages)
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("disconnected")
        one = b.base("mean2")
        two = dict(one, exceptions=[{"when": "support_high", "use": "keep"}])
        return JSONResult({"skills": [one, two]})


def example(domain):
    all_rows = examples()
    history, cases = all_rows[:16], all_rows[16:]
    isolate(history, cases)
    size = len(cases)
    ids = np.tile(np.arange(30), (size, 1))
    rand = np.random.default_rng(412)
    bank = {k: rand.normal(0, .05, ids.shape) for k in ("span", "gap", "half")}
    bank.update(score=rand.random(ids.shape), id=ids, invalid=np.zeros(size, bool),
                background=rand.random(ids.shape)*.1, prior=rand.random(ids.shape)*.2,
                support=rand.random(size)*.4 if domain == "read" else rand.integers(1, 7, size),
                size=rand.integers(3, 70, size))
    return history, cases, bank


@pytest.mark.parametrize("domain", ("read", "repeat"))
def test_transfer_prequential_guards_and_exact_resume(tmp_path, domain):
    history, rows, bank = example(domain)
    splits = schedule(rows, 8 if domain == "read" else 6)
    folder = tmp_path / "all"
    guard = {j: folder / "rollouts" / f"{i:02d}.json" for i, ids in enumerate(splits) for j in ids}
    protected = [Checked(c, guard[i]) for i, c in enumerate(rows)]
    voice = Voice()
    state = b.run(protected, bank, folder, voice, domain=domain)
    changed = list(rows)
    for j in splits[2]:
        changed[j] = replace(rows[j], target="2 4 7 10")
    other = Voice()
    b.run(changed, bank, tmp_path / "mutation", other, domain=domain)
    for i in range(3):
        name = f"rollouts/{i:02d}.json"
        assert (folder / name).read_bytes() == (tmp_path / "mutation" / name).read_bytes()
    assert other.calls[0] == voice.calls[0]
    for messages in voice.calls:
        payload = json.loads(messages[-1]["content"])
        assert payload["整体"]["keep"][0] == 0 and "换位样例" in payload
    hidden = Voice()
    b.run(rows, bank, tmp_path / "hidden", hidden, domain=domain, channel="hidden")
    for msgs in hidden.calls:
        assert set(json.loads(msgs[-1]["content"])) == {"轮次", "操作顺序", "条件", "含义", "此前自行提出", "说明"}
    failed = tmp_path / "interrupted"
    with pytest.raises(LLMTransportError):
        b.run(rows, bank, failed, Voice(True), domain=domain)
    assert len(read_json(failed / "state.json")["history"]) == 2
    retry = Voice()
    assert b.run(rows, bank, failed, retry, domain=domain) == state
    assert retry.calls == voice.calls[1:]
    assert (folder / "state.json").read_bytes() == (failed / "state.json").read_bytes()
    with pytest.raises(ValueError):
        b.run([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "bad", Voice(), domain=domain)
    for wrong in ([rows[0]], [replace(history[0], split="test")], [replace(history[0], text=rows[0].text)]):
        with pytest.raises(ValueError):
            isolate(wrong, rows)
    (failed / "rollouts/01.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="changed rollout"):
        b.run(rows, bank, failed, Voice(), domain=domain)


def test_first_matching_exception_wins_and_input_immutable():
    _, rows, bank = example("read")
    masks = b.conditions(bank, "read")
    masks["length_mid"][:] = True
    ops = b.tools(bank)
    original = ops["keep"].copy()
    rules = [{"when": "support_high", "use": "mean5"}, {"when": "length_mid", "use": "gap2"}]
    card = dict(b.base(), exceptions=rules)
    bad = [None, dict(card, default="secret"), dict(card, exceptions=rules*2), dict(card, exceptions=[rules[0]]*2)]
    assert not b.parse(JSONResult({"skills": bad}), 1)
    assert b.parse(JSONResult({"skills": [card, card]}), 1) == {"r1_1": card}
    expected = np.where(masks["support_high"][:, None], ops["mean5"], ops["gap2"])
    assert np.array_equal(b.execute(ops, masks, card), expected)
    assert np.array_equal(ops["keep"], original)
    bank["invalid"][0] = True
    assert all((v[0] == -1).all() for v in b.tools(bank).values())
    assert all(len(m) == len(rows) for m in masks.values())


def test_parent_uses_only_previous_decisions():
    spec = {"decisions": [{"selected": k} for k in ("a", "b", "c")]}
    assert [active(spec, j) for j in range(8)] == ["base", "base", "base", "a", "a", "b", "b", "c"]
    _, _, raw = example_bank()
    raw["distinct"] = np.arange(len(raw["id"]))[:, None]+1
    raw["unique"] = raw["prior"]
    for name, card in repeat_rules.PROBES.items():
        expected = repeat_rules.rank(raw, card)
        actual = slot_edits.sort_ids(raw, inherited(raw, "repeat", mem.default(name)))
        assert np.array_equal(actual, expected)


@pytest.mark.parametrize("order", ORDERS)
def test_display_changes_no_action_credit_and_is_replayable(order, tmp_path):
    _, rows, bank = example("read")
    normal = Voice()
    expected = b.run(rows, bank, tmp_path / "orig", normal, domain="read")
    spy = Voice()
    actual = b.run(rows, bank, tmp_path / "ordered", Display(spy, order), domain="read")
    assert actual == expected
    for before, after in zip(normal.calls, spy.calls, strict=True):
        one, two = [json.loads(msgs[-1]["content"]) for msgs in (before, after)]
        assert two == reorder(one, order)
        assert one["操作顺序"] != two["操作顺序"]
        assert before[0] == after[0] and one["整体"] == two["整体"]
        def credits(packet, band):
            return dict(zip(packet["操作顺序"], packet["条件实测"][band]["前五"], strict=True))
        for key in one["条件实测"]:
            assert credits(one, key) == credits(two, key)
    with pytest.raises(ValueError):
        reorder(one, "unseen")


def test_display_average_preserves_which_rows_were_edited():
    _, _, bank = example("read")
    bank["invalid"][0] = True
    original = bank["score"].copy()
    def entry(policy):
        def saved(card):
            return {"rules": {"r": card}, "offer": "r", "decisions": [{"selected": "r"}]}
        return {"shown": saved(policy), "hidden": saved(b.base()), "grid": b.base(), "partition": b.base()}
    one = dict(b.base(), exceptions=[{"when": "support_high", "use": "mean3"}])
    entries = dict(zip(PRESENTATIONS, [entry(one), entry(b.base("mean3")), entry(b.base())], strict=True))
    out = combined_outputs("read", bank, entries)
    masks, signals = b.conditions(bank, "read"), b.signals(bank)
    assert np.array_equal(out["average_hidden"], b.rank(bank, 0))
    expect = b.rank(bank, signals["mean"]*np.where(masks["support_high"][:, None], 1., .5))
    assert np.array_equal(out["average_agent"], expect)
    assert np.array_equal(original, bank["score"])
    assert all((v[0] == -1).all() for v in out.values())


def test_guard_credits_only_consumed_rows_and_preserves_priority():
    rule = dict(b.base(), exceptions=[{"when": "support_mid", "use": "mean1"},
                                      {"when": "balance_low", "use": "mean2"}])
    masks = {name: np.zeros(4, bool) for name in b.SCOPES}
    masks["support_mid"] = np.array([True, True, False, False])
    masks["balance_low"] = np.array([False, True, True, True])
    hits = {"keep": np.array([[1, 2]]*4), "mean1": np.array([[1, 3], [0, 2], [5, 9], [4, 10]]),
            "mean2": np.array([[0, 0], [5, 6], [2, 3], [2, 4]])}
    hits["card"] = b.execute(hits, masks, rule)
    history = {"effects": b.credits(hits, masks)}
    effect = contributions(history, "card", rule)
    assert effect == [[-1, 1], [2, 3]]
    revised = screen(rule, effect)
    assert rule["exceptions"][0]["use"] == "mean1"
    assert b.execute(hits, masks, revised).tolist() == [[1, 2], [1, 2], [2, 3], [2, 4]]
    assert all(r["use"] == "keep" for r in screen(rule, [[0, 7], [1, -16]])["exceptions"])
    assert contributions(history, "keep", b.base()) == []
    with pytest.raises(ValueError):
        contributions(history, "card", dict(rule, exceptions=rule["exceptions"][:1]))
    with pytest.raises(ValueError):
        screen(rule, [[1, 0]])
