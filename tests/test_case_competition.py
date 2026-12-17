"""Exercise candidate competition on synthetic training cases only."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tcm_evo.caseskills import competition as c
from tcm_evo.caseskills.benchmark import Record
from tcm_evo.caseskills.competition_stream import run
from tcm_evo.caseskills.encounters import Encounters
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError

NAMES = tuple(f"x{i}" for i in range(25))


def sample():
    rows = [Record(str(i), "train", (str(i),), str(i % 10), NAMES, f"text-{chr(0x4e00+i)}")
            for i in range(40)]
    rank = np.array([np.roll(np.arange(25), -(i % 4))[:20] for i in range(len(rows))], dtype=np.int16)
    bank = {"new": rank, "confidence": np.tile(np.linspace(1, .97, 20), (len(rows), 1)),
            "repeat": np.zeros(len(rows), bool)}
    return rows, bank, np.arange(25) % 3


class Guard:
    def __init__(self, row, path):
        self.row = row
        self.path = path

    def __getattr__(self, name):
        if name in ("target", "herbs"):
            doc = read_json(self.path)
            assert self.row.cid in {p["cid"] for p in doc["plan"]}
            assert "keep" in doc["rules"] and doc["rankings"]
        return getattr(self.row, name)


class Client:
    def __init__(self, fail=0):
        self.fail = fail
        self.prompts = []

    def chat_json(self, messages, **kwargs):
        self.prompts.append(json.dumps(messages, ensure_ascii=False).encode())
        if len(self.prompts) == self.fail:
            raise LLMTransportError("simulated transport failure")
        data = {"skills": [c.rule(("joint20", 2, "all")), c.rule(("item10", 1, "head"))]}
        return JSONResult(data, ok=True, raw="")


def test_gold_access_and_sequential_prompts(tmp_path):
    rows, bank, freq = sample()
    batches = schedule(rows, 8)
    folder = tmp_path / "observed"
    protected = rows.copy()
    for i, indices in enumerate(batches):
        for j in indices:
            protected[j] = Guard(rows[j], folder / f"rollouts/{i:02d}.json")
    a, b = Client(), Client()
    before, _ = run(protected, bank, freq, folder, a, "shown")
    changed = rows.copy()
    for j in batches[4]:
        changed[j] = replace(rows[j], target="24")
    after, _ = run(changed, bank, freq, tmp_path / "changed", b, "shown")
    assert a.prompts[:2] == b.prompts[:2] and len(a.prompts) == 3
    assert before["history"][4]["targets"] != after["history"][4]["targets"]
    for i in range(5):
        name = f"rollouts/{i:02d}.json"
        assert (folder / name).read_bytes() == (tmp_path / "changed" / name).read_bytes()
    assert before["history"][5]["submission"] != after["history"][5]["submission"]


def test_retry_rebuilds_same_competition_history(tmp_path):
    args = sample()
    ref, failed, retry = Client(), Client(2), Client()
    expected, _ = run(*args, tmp_path / "reference", ref, "shown")
    folder = tmp_path / "partial"
    with pytest.raises(LLMTransportError):
        run(*args, folder, failed, "shown")
    assert len(read_json(folder / "state.json")["history"]) == 3
    actual, memory = run(*args, folder, retry, "shown")
    assert expected == actual and len(memory.ids) == 40
    assert failed.prompts[:1]+retry.prompts == ref.prompts
    assert (folder / "state.json").read_bytes() == (tmp_path / "reference/state.json").read_bytes()


def test_encounter_ledger_guards_and_coexposure():
    rows, bank, freq = sample()
    x = bank["new"][:2]
    y = np.zeros((2, len(freq)), bool)
    y[0, 0] = 1
    y[1, 2] = 1
    book = Encounters(NAMES)
    for split in ("val", "test"):
        with pytest.raises(ValueError):
            book.add([replace(r, split=split) for r in rows[:2]], x, y)
    assert all(not v.any() for v in book.read(rows[:2], x).values())
    book.add(rows[:2], x, y)
    with pytest.raises(ValueError):
        book.add(rows[:2], x, y)
    with pytest.raises(ValueError):
        book.read(rows[:2], x)
    # Rank 1 and 2 each have mean .5. Tag zero was seen once with ranks 6-10.
    signals = book.read(rows[4:6], x, depth=10, shrink=10)
    assert signals["rival"][0, 0] == pytest.approx(.5/11)
    assert signals["duel"][0, 0] == pytest.approx(.5/11)
    data = {"new": np.vstack((x, -np.ones((1, 20), np.int16))),
            "confidence": bank["confidence"][:3], "repeat": np.array([True, False, False])}
    view = c.evidence(book, rows[4:7], data, freq)
    result = c.execute(view, c.rule(("pairs10", 5, "positive")))
    assert np.array_equal(result[[0, 2]], data["new"][[0, 2]])
    assert np.array_equal(np.sort(result), np.sort(data["new"]))


def test_invalid_and_hidden_proposals():
    response = JSONResult({"skills": [c.rule(["joint10", -7, "mid"]), c.rule(["team10/1,all"]),
                                      c.rule(["team20", 2, "mid"]), c.rule(["team20", 2, "mid"])]}, ok=True, raw="")
    assert list(c.parse(response, 2)) == ["s2_1"]
    info = c.packet("hidden", [{"stats": {"keep": [0, 0, 0]}, "examples": "secret"}], [], [])
    assert "secret" not in str(info) and set(info) == {"轮次", "先前提案"}
