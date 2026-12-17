from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_fragment_tail import partition
from recover_fragment_vocab import expand, stream_split
from test_case_readings import Checked
from test_case_reopen import sample

from tcm_evo.caseskills import coverage as cv
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.data.dataset import text_key
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Voice:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **opts):
        self.calls.append(messages)
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("transport failure")
        return JSONResult({"skills": [cv.PROBES["full"], cv.rule(cost=.25, when="positive")]})


def tiny():
    rows, _ = sample()
    rng = np.random.default_rng(1725)
    ids = np.tile(np.arange(20), (len(rows), 1))
    new = np.tile(np.arange(14, 26), (len(rows), 1))
    env = {k: rng.random(new.shape, dtype=np.float32)-.3 for k in ("direct", "joint", "bg", "basic")}
    env.update(id=ids, base=ids, new=new, where=np.where(ids < 14, -1, ids-14),
               score=(1-ids/20).astype(np.float32), invalid=np.zeros(len(rows), bool), repeat=np.zeros(len(rows), bool))
    return rows, env


def test_restore_frozen_inventory():
    rows, _ = sample()
    words = ("甲", "乙", "丙")
    texts = ["头疼" + chr(0x4e00+j) for j in range(256)]
    train = next(v for v in texts if stream_split(text_key(v)) == "train")
    held = next(v for v in texts if stream_split(text_key(v)) == "test")
    origin = replace(rows[0], vocabulary=words[:2], target="0", text=train)
    lines = [held+"\t甲乙丙", train+"\t甲丙", train+"\t甲", train+"\t乙"]
    result, conflicts = expand([origin], words, lines, ["未知"])
    assert result[0].herbs == ("甲", "丙") and conflicts == {origin.cid}
    for item in (replace(origin, split="test"), replace(origin, text=held)):
        with pytest.raises(ValueError):
            expand([item], words, lines, ["未知"])
    with pytest.raises(ValueError):
        expand([origin], words, [lines[0]], ["未知"])


def test_frequency_and_coverage_are_separate():
    rows, _ = sample()
    vocab = rows[0].vocabulary
    past = [replace(rows[0], cid=str(i), target=" ".join(map(str, range(21 if i < 10 else 20))))
            for i in range(16)]
    bands = partition(past, vocab, set(vocab[1:]))
    assert bands["absent"] == {vocab[0]}
    assert bands["1_10"] == {vocab[20]} and not bands["zero"] & bands["1_10"]
    assert bands["rare"] == set(vocab[20:])


def test_short_names_checked_per_row_without_refill():
    from changes_coverage import changes, nested_counts
    from sensitivity_coverage import readout

    rows, _ = sample()
    vocab = ("甲", "甲乙", "丙", "丁", "戊", "己", "庚")
    group = [replace(rows[0], vocabulary=vocab, target="0 1 2"), replace(rows[1], vocabulary=vocab, target="0 2")]
    a = {r.key: ["甲乙", "丁", "戊", "己", "庚", "丙"] for r in group}
    b = {r.key: ["甲乙", "丁", "戊", "己", "甲", "丙"] for r in group}
    detail = nested_counts(group, a, b, {"甲"}, 5)
    assert changes(group, a, b, {"甲"}, 5)["net"] == 2
    assert detail["short_added"] == 1 and detail["other_net"] == 1
    stats = readout([(r, set(r.herbs)) for r in group], b, {"p5": 3/10, "p20": 5/40})
    assert np.allclose(stats, [[1/5, 2/20], [1/5, 2/20]])


def test_no_shared_reordering_and_gate():
    rows, bank = tiny()
    for proposal in cv.PROBES.values():
        output = cv.rank(bank, proposal)
        for labels in output:
            keep = [v for v in labels if v < 14]
            assert len(set(labels)) == 20 and keep == list(range(len(keep)))
    bank["repeat"][-1] = True
    assert np.array_equal(cv.rank(bank, cv.PROBES["full"])[-1], bank["base"][-1])
    bank["repeat"][-1] = False
    bank["where"][0, 2] = 0
    with pytest.raises(ValueError, match="wrong inherited"):
        cv.validate(rows, bank)
    trial = [{"active": "base", "totals": {"base": [1, 1], "A": [2, 0], "B": [2, 2]}}]*2
    assert cv.choose(trial, ["A", "B"], "base")["selected"] == "B"
    assert cv.choose(trial, ["A"], "base")["selected"] == "base"
    for v in (cv.rule(when="text"), cv.rule(d=True), cv.rule(j=float("nan")), cv.rule(cost=2)):
        assert not cv.parse(JSONResult({"skills": [v]}), 1)


def test_blind_coverage_and_resume(tmp_path):
    rows, bank = tiny()
    windows = schedule(rows, 8)
    base, twin, resumed = (tmp_path / k for k in ("a", "b", "c"))
    files = {j: base / f"rollouts/{i:02d}.json" for i, w in enumerate(windows) for j in w}
    client, other = Voice(), Voice()
    guarded = [Checked(r, files[i]) for i, r in enumerate(rows)]
    expected = cv.run(guarded, bank, base, client, "shown")
    changed = [replace(r, target="42 43") if j in windows[3] else r for j, r in enumerate(rows)]
    cv.run(changed, bank, twin, other, "shown")
    assert client.calls[:2] == other.calls[:2] and len(client.calls) == 3
    for i in range(4):
        name = f"rollouts/{i:02d}.json"
        assert (base / name).read_bytes() == (twin / name).read_bytes()
    with pytest.raises(LLMTransportError):
        cv.run(rows, bank, resumed, Voice(True), "shown")
    assert cv.run(rows, bank, resumed, Voice(), "shown") == expected
    assert (base / "state.json").read_bytes() == (resumed / "state.json").read_bytes()
    with pytest.raises(ValueError):
        cv.run([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "abort", Voice(), "shown")
