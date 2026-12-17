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

from test_case_readings import Checked
from test_case_reopen import sample

from tcm_evo.caseskills import fragments, phrase
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Client:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **kwargs):
        self.calls.append(messages)
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("disconnected")
        return JSONResult({"skills": [phrase.PILOT, phrase.skill(("brief", "tail", -.6))]})


def test_constituents_and_isolation():
    cases, _ = sample()
    past = [replace(cases[j], text=v, target="0" if j < 2 else "1")
            for j, v in enumerate(("甲乙丙", "甲乙丙", "甲乙", "乙丙"))]
    rows = [replace(cases[4], text="甲乙丙。甲乙丙"), replace(cases[5], text="丁戊")]
    idx = np.array([[0, 1], [1, 0]])
    bank = fragments.measure(past, [], rows, idx)
    assert bank["phrase"][0, 0] == pytest.approx(1/52)
    assert bank["shared"][0, 0] == pytest.approx(.5/53)
    assert bank["unique"][0, 0] == pytest.approx(1/52-.5/53)
    assert bank["remaining"][0, 0] == pytest.approx(1/52-.5/53)
    assert bank["contrary"][0, 1] == pytest.approx(1/12)
    altered = [replace(c, target="7") for c in reversed(rows)]
    other = fragments.measure(past[:2], past[2:], altered, idx[::-1], block=1)
    for k, v in bank.items():
        assert not np.any(v[1])
        assert np.array_equal(v, other[k][::-1])
    for history in ([replace(past[0], split="test")], [rows[0]], past+past):
        with pytest.raises(ValueError):
            fragments.measure(history, [], rows, idx)
    with pytest.raises(ValueError):
        fragments.measure(past, [replace(cases[8], text="丁戊")], rows, idx)
    assert not any(v.any() for v in fragments.measure(past[:1], [], rows, idx).values())


def small():
    rows, _ = sample()
    rand = np.random.default_rng(791)
    shape = (len(rows), 20)
    bank = {k: rand.random(shape, dtype=np.float32) for k in (*phrase.SCALES, "uniform")}
    bank.update(id=np.tile(np.arange(20), (len(rows), 1)), head=rand.random(shape) < .35,
                repeat=np.zeros(len(rows), bool), invalid=np.zeros(len(rows), bool))
    return rows, bank


def test_predict_first_and_resume(tmp_path):
    rows, bank = small()
    windows = schedule(rows, 8)
    root, other, retry = (tmp_path / a for a in ("run", "other", "retry"))
    paths = {j: root / f"rollouts/{i:02d}.json" for i, pos in enumerate(windows) for j in pos}
    guarded = [Checked(r, paths[i]) for i, r in enumerate(rows)]
    client = Client()
    state = phrase.run(guarded, bank, root, client, "shown")
    changed = [replace(c, target="16 19") if i in windows[2] else c for i, c in enumerate(rows)]
    twin = Client()
    phrase.run(changed, bank, other, twin, "shown")
    assert twin.calls[0] == client.calls[0] and len(client.calls) == 3
    for i in range(3):
        name = f"rollouts/{i:02d}.json"
        assert (root / name).read_bytes() == (other / name).read_bytes()
    with pytest.raises(LLMTransportError):
        phrase.run(rows, bank, retry, Client(True), "shown")
    resumed = Client()
    assert phrase.run(rows, bank, retry, resumed, "shown") == state
    assert resumed.calls == client.calls[1:]
    assert (root / "state.json").read_bytes() == (retry / "state.json").read_bytes()
    (retry / "rollouts/01.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="modified submission"):
        phrase.run(rows, bank, retry, Client(), "shown")


def test_tail_gate_and_masks():
    trials = [{"active": "base", "totals": {"base": [20, 4], "a": [23, 3], "b": [21, 4], "c": [19, 6]}},
              {"active": "base", "totals": {"base": [20, 4], "a": [22, 4], "b": [20, 6], "c": [26, 8]}}]
    assert phrase.choose(trials, ["a", "b", "c"], "base")["selected"] == "b"
    assert phrase.choose(trials, ["a", "c"], "base")["selected"] == "base"
    rows, bank = small()
    bank["invalid"][-1] = True
    base = phrase.rank(bank, phrase.BASE)
    assert (base[-1] == -1).all()
    for name in phrase.CONDITIONS:
        rule = phrase.skill(("remaining", name, -.5))
        assert np.array_equal(np.sort(phrase.rank(bank, rule)), np.sort(base))
    with pytest.raises(ValueError):
        phrase.validate([replace(rows[0], split="val"), *rows[1:]], bank)


def test_hidden_and_rejected_payloads(tmp_path):
    rows, bank = small()
    client = Client()
    phrase.run(rows, bank, tmp_path, client, "hidden")
    for msg in client.calls:
        assert set(json.loads(msg[1]["content"])) == {"轮次", "单位尺度", "历史提案"}
    for action in (["brief", "all", True], ["brief", "all", 3], ["phrase", "tail", float("nan")],
                   ["brief", "test", 1], ["label", "all", 1], ["shared", "head", 0], ["unique", "all"]):
        assert not phrase.parse(JSONResult({"skills": [phrase.skill(action)]}), 1)
    assert len(phrase.parse(JSONResult({"skills": [phrase.PILOT, phrase.PILOT]}), 1)) == 1


def test_capacity_windows_and_sampling():
    import capacity_fragments as cap

    rules = cap.menu()
    assert len(rules) == 577 + 12*64 and rules[:17] == list(phrase.PROBES.values())
    assert rules == cap.menu()
    assert len({tuple(map(tuple, r["steps"])) for r in rules[:577]}) == 577
    totals = np.zeros((len(rules), 8, 2), dtype=int)
    totals[1, 7, 0] = 80
    totals[577, 1, 0] = 1
    totals[581, 3, 0] = 5
    totals[581, 4, 1] = -1
    chosen = cap.select(totals)
    assert chosen["grid"] == 1 and chosen["gated"][0] == [577]*3
    totals[:, 7] = 0
    assert chosen["uniform"] == cap.select(totals)["uniform"]
    assert chosen["gated"] == cap.select(totals)["gated"]


def test_capacity_repeated_text_inherits_full_head(tmp_path):
    import capacity_fragments as cap

    rows, bank = small()
    n = len(rows)
    bank["head"] = bank["id"] == 0
    bank["repeat"][0] = True
    fixed = bank["id"].copy()
    fixed[0, 0] = 20
    rules = [phrase.BASE, phrase.PILOT]
    rows[0] = replace(rows[0], target="20")
    guarded = [Checked(r, tmp_path / "plan.json", "chunks") for r in rows]
    stamp = cap.seal(tmp_path, guarded, bank, rules, fixed)
    freq = {rows[0].vocabulary[j] for j in (0, 20)}
    out = np.vstack(list(cap.measure(tmp_path, guarded, bank, stamp, fixed=fixed, frequent=freq)))
    assert out.shape == (2, n, 2) and np.all(out[:, 0] == [1, 0])
    with pytest.raises(ValueError, match="full training head"):
        list(cap.measure(tmp_path, guarded, bank, stamp, fixed=fixed))
    fixed[0, :2] = fixed[0, :2][::-1]
    with pytest.raises(ValueError, match="inherited rankings"):
        list(cap.measure(tmp_path, guarded, bank, stamp, fixed=fixed, frequent=freq))
