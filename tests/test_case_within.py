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

from confirm_within import screen
from test_case_readings import Checked
from test_case_reopen import sample

from tcm_evo.caseskills import reopen, within
from tcm_evo.caseskills.local_learning import partial
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Writer:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def chat_json(self, messages, **kwargs):
        self.calls.append(messages)
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("disconnect")
        return JSONResult({"skills": [within.PILOT, within.PROBES["even"]]})


def example():
    rows, bank = sample()
    rules = [(list(range(24)), reopen.BASE), (list(range(24, 48)), reopen.PILOT)]
    return rows[:16], rows[16:], partial(bank, list(range(16, 64))), rules


def test_association_and_order():
    past, rows, bank, rules = example()
    m = within.associations(past, rows)
    assert not np.any(m.diagonal())
    assert m[12, 15] == pytest.approx(0.)
    obs = sum("h1" in c.herbs and "h2" in c.herbs for c in past)
    counts = [sum(h in c.herbs for c in past) for h in ("h1", "h2")]
    assert m[1, 2] == pytest.approx((obs-counts[0]*counts[1]/len(past))/(counts[0]+10))
    bank["invalid"][-1] = True
    env = within.build(past, rows, bank, rules)
    ref = within.rank(env, within.PROBES["parent"])
    for pos, rule in rules:
        assert np.array_equal(ref[pos], reopen.rank(partial(bank, pos), rule))
    for spec in (*within.PROBES.values(), within.PILOT):
        assert np.array_equal(np.sort(ref, 1), np.sort(within.rank(env, spec), 1))
    for other in ([replace(past[0], split="test")], [rows[1]], past+past):
        with pytest.raises(ValueError):
            within.associations(other, rows)
    with pytest.raises(ValueError):
        within.build(past, rows, bank, rules[:1])


def test_blind_windows_and_crash(tmp_path):
    past, rows, bank, rules = example()
    windows = schedule(rows, 8)
    a, b, c = (tmp_path / k for k in ("a", "b", "c"))
    locations = {j: a / f"rollouts/{i:02d}.json" for i, pos in enumerate(windows) for j in pos}
    guarded = [Checked(r, locations[j]) for j, r in enumerate(rows)]
    env = within.build(past, guarded, bank, rules)
    client = Writer()
    ref = within.run(guarded, env, a, client, "shown")
    changed = [replace(r, target="2 17 49") if i in windows[2] else r for i, r in enumerate(rows)]
    new = within.build(past, changed, bank, rules)
    assert all(np.array_equal(v, new[k]) for k, v in env.items())
    second = Writer()
    within.run(changed, new, b, second, "shown")
    assert second.calls[0] == client.calls[0]
    for i in range(3):
        path = f"rollouts/{i:02d}.json"
        assert (a / path).read_bytes() == (b / path).read_bytes()
    with pytest.raises(LLMTransportError):
        within.run(rows, env, c, Writer(True), "shown")
    retry = Writer()
    assert within.run(rows, env, c, retry, "shown") == ref
    assert retry.calls == client.calls[1:]
    assert (a / "state.json").read_bytes() == (c / "state.json").read_bytes()
    (c / "rollouts/00.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="changed rollout"):
        within.run(rows, env, c, Writer(), "shown")


def test_hidden_and_invalid(tmp_path):
    past, rows, bank, rules = example()
    writer = Writer()
    within.run(rows, within.build(past, rows, bank, rules), tmp_path, writer, "hidden")
    for call in writer.calls:
        assert set(json.loads(call[-1]["content"])) == {"轮次", "探针", "历史提案"}
    for v in ({"gain": True}, {"gain": .3}, {"start": "illegal"}, {"why": ""}, {"bg": float("nan")}):
        assert not within.parse(JSONResult({"skills": [dict(within.PILOT, **v)]}), 1)


def test_confirmation_compares_with_last_retained_rule():
    decisions = [{"incumbent": a, "selected": b} for a, b in
                 (("parent", "a"), ("a", "b"), ("b", "c"))]
    # a wins twice then loses against parent. b subsequently beats a but not parent.
    counts = [{"parent": [10, 5], "a": [12, 4], "b": [13, 4], "c": [14, 5]} for _ in range(8)]
    counts[3]["a"], counts[3]["b"] = [8, 3], [9, 3]
    counts[7]["c"] = [9, 2]
    assert screen(decisions, counts, "original")["selected"] == "c"
    assert screen(decisions, counts, "tail")["selected"] == "c"
    for mode in ("confirm", "both"):
        record = screen(decisions, counts, mode)
        assert record["selected"] == "parent"
        assert record["trials"][1]["gate"][0] == [-1, -2]
    counts[7]["c"] = [10, 5]
    assert screen(decisions, counts, "both")["selected"] == "c"
    with pytest.raises(ValueError):
        screen(decisions, counts[:-1], "both")
