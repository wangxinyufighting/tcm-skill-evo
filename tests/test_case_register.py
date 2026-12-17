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

from eval_register import edits, extra
from register_evidence import support
from test_case_readings import Checked
from test_case_reopen import sample

from tcm_evo.caseskills import dispute_stream as stream
from tcm_evo.caseskills import disputes as d
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Voice:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **opts):
        self.calls.append(json.dumps(messages, ensure_ascii=False))
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("transport failure")
        return JSONResult({"skills": [dict(r, lane=k) for k, r in d.PILOT.items()]})


def example():
    rows, _ = sample()
    rng = np.random.default_rng(3322)
    bank = {f"p{p}": rng.random((len(rows), 80), dtype=np.float32) for p in (2, 4, 8)}
    counts = np.full(80, 11)
    counts[20:40] = 1
    counts[37:40] = 10
    counts[40] = 0
    bank.update(base=np.tile(np.arange(20), (len(rows), 1)), counts=counts, repeat=np.zeros(len(rows), bool))
    return rows, bank


def test_support_no_leakage_or_history_overlap():
    rows, _ = sample()
    queries = rows[6:10]
    source = rows[:6]
    right = support(source, [], queries, batch=1)
    other = support(source, [], [replace(r, target="62 63") for r in queries])
    for k in right:
        assert np.allclose(right[k], other[k])
    for history, extra_rows in (([replace(source[0], split="test")], []), (source, [queries[0]]),
                                (source, [replace(queries[0], cid="aux")]), (queries, [])):
        with pytest.raises(ValueError):
            support(history, extra_rows, queries)


def test_valid_cues_and_two_windows():
    valid = dict(d.policy(("mix", 0, "both", ["见", "喘"])), lane="front")
    invalid = [dict(d.policy(("mix", n, "any", c)), lane="front")
               for n, c in [(2, []), (False, []), (.1, ["h0"]), (0, ["123456"]), (float("nan"), [])]]
    batch = d.parse(JSONResult({"skills": invalid + [valid, valid]}), 1, {"h0"})
    assert list(batch["front"]) == ["r1_1"]
    def choose(a, b):
        return stream.choose([{"active": stream.START, "scores": {
            k: {"keep": [0]*4, "r1_1": [0, 0, 0, v]} for k in d.LANES}} for v in (a, b)],
            batch, stream.START)["selected"]["front"]
    assert choose(0, 1) == "r1_1" and choose(-1, 5) == "keep" and choose(0, 0) == "keep"


def test_three_edits_are_disjoint():
    rows, bank = example()
    rows[0] = replace(rows[0], text="用于其他", target="8 20 41 19")
    bank["repeat"][2] = True
    bank["base"][3] = -1
    for k in ("p2", "p4", "p8"):
        x = bank[k]
        x[:4] = 0
        x[:4, [8, 20, 40, 41]] = [.8, .9, 1, .8]
    block = d.prepare(rows, bank)
    m = {k: block.recipe(k, v) for k, v in d.PILOT.items()}
    combined = block.combine(m)
    assert combined[0, [4, 8, 18, 19]].tolist() == [8, 4, 20, 41]
    assert np.array_equal(combined[2:4], bank["base"][2:4])
    assert all(len(set(v)) == 20 for v in combined if v[0] >= 0)
    rule = d.policy(("broad", .2, "any", ["用于其他"]))
    assert block.recipe("front", rule)[:2].tolist() == [8, 4]
    case = rows[0]
    def names(array):
        return {case.key: [case.vocabulary[i] for i in array[0]]}
    ranks = {"base": names(bank["base"]), "agent": names(combined),
             **{"only_"+k: names(block.combine({k: v})) for k, v in m.items()}}
    stats = edits([case], ranks, {"h20"})["all"]
    assert stats["general_in"] == stats["general_out"] == stats["after"] == 1
    assert extra({"x": ["a", "ab"]}, [("x", {"a", "ab"}, {"ab"})], {"a"}).tolist() == [[1, 1, 1, .2, .05]]


def test_propose_after_reveal_resume_and_hidden(tmp_path):
    rows, bank = example()
    windows = schedule(rows, 8)
    base, twin, resumed = (tmp_path / k for k in ("base", "twin", "resumed"))
    files = {j: base / f"rollouts/{i:02d}.json" for i, w in enumerate(windows) for j in w}
    client, other, hidden = Voice(), Voice(), Voice()
    guarded = [Checked(r, files[i]) for i, r in enumerate(rows)]
    expected = stream.stream(guarded, bank, base, client, "shown")
    changed = [replace(r, target="42 43") if j in windows[3] else r for j, r in enumerate(rows)]
    stream.stream(changed, bank, twin, other, "shown")
    assert client.calls[:2] == other.calls[:2] and len(client.calls) == 3
    for i in range(4):
        name = f"rollouts/{i:02d}.json"
        assert (base / name).read_bytes() == (twin / name).read_bytes()
    stream.stream(rows, bank, tmp_path / "hidden", hidden, "hidden")
    assert all("最新窗口" in c for c in client.calls) and all("最新窗口" not in c for c in hidden.calls)
    with pytest.raises(LLMTransportError):
        stream.stream(rows, bank, resumed, Voice(True), "shown")
    assert stream.stream(rows, bank, resumed, Voice(), "shown") == expected
    assert (base / "state.json").read_bytes() == (resumed / "state.json").read_bytes()
    with pytest.raises(ValueError):
        stream.stream([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "abort", Voice(), "shown")
