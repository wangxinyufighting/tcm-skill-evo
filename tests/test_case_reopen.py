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

from reopen_auxiliary import joint
from test_case_readings import Checked
from test_case_scoped import examples

from tcm_evo.caseskills import reopen as r
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Voice:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **options):
        self.calls.append(messages)
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("disconnected")
        return JSONResult({"skills": [r.PROBES["both"], r.PILOT]})


def sample():
    vocab = tuple(f"h{i}" for i in range(80))
    rows = [replace(row, vocabulary=vocab) for row in examples()]
    rand = np.random.default_rng(634)
    shape = len(rows), r.WIDTH+r.ADD
    bank = {name: rand.random(shape, dtype=np.float32)/5 for name in
            ("score", "prior", "direct", "freq", *(a+str(b) for a in r.FIELDS[:4] for b in (3, 4)))}
    bank.update(id=np.tile(np.arange(shape[1]), (len(rows), 1)), invalid=np.zeros(len(rows), bool),
                repeat=np.zeros(len(rows), bool))
    return rows, bank


def test_blind_commitment_and_resume(tmp_path):
    rows, bank = sample()
    windows = schedule(rows, 8)
    run = tmp_path / "online"
    where = {j: run / "rollouts" / f"{i:02d}.json" for i, ids in enumerate(windows) for j in ids}
    voice = Voice()
    state = r.run([Checked(c, where[i]) for i, c in enumerate(rows)], bank, run, voice)
    assert len(voice.calls) == 3 and len(state["decisions"]) == 3
    other = list(rows)
    for j in windows[2]:
        other[j] = replace(rows[j], target="0 7 52")
    changed = Voice()
    r.run(other, bank, tmp_path / "other", changed)
    assert changed.calls[0] == voice.calls[0]
    for i in range(3):
        file = f"rollouts/{i:02d}.json"
        assert (run / file).read_bytes() == (tmp_path / "other" / file).read_bytes()
        test = read_json(run / file)
        assert test["pool"] and set(test["programs"]) == set(test["rankings"])
        assert "closed_both" in test["rankings"]
    crash = tmp_path / "crash"
    with pytest.raises(LLMTransportError):
        r.run(rows, bank, crash, Voice(fail=True))
    assert len(read_json(crash / "state.json")["history"]) == 2
    retry = Voice()
    assert r.run(rows, bank, crash, retry) == state and retry.calls == voice.calls[1:]
    assert (crash / "state.json").read_bytes() == (run / "state.json").read_bytes()
    (crash / "rollouts/02.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="changed rollout"):
        r.run(rows, bank, crash, Voice())


def test_hidden_omits_observations_and_invalid_programs(tmp_path):
    rows, bank = sample()
    client = Voice()
    r.run(rows, bank, tmp_path / "hidden", client, mode="hidden")
    for messages in client.calls:
        assert set(json.loads(messages[1]["content"])) == {"轮次", "字段", "试验程序", "此前自行拟定", "说明"}
    for changed in (dict(r.BASE, cost=True), dict(r.BASE, w=[1]*9), dict(r.BASE, w=[4]*8), dict(r.BASE, why=""),
                    dict(r.BASE, w=[float("nan")]*8), dict(r.BASE, cost=.7)):
        assert r.parse(JSONResult({"skills": [changed]}), 1) == {}
    assert len(r.parse(JSONResult({"skills": [r.PILOT]*4}), 1)) == 1
    assert not r.parse(JSONResult({"skills": [r.PILOT]}, ok=False), 1)


def test_outside_ablation_and_split_isolation():
    rows, bank = sample()
    bank["score"][:, 48] = 5.
    bank["invalid"][-1] = True
    before = bank["score"].copy()
    assert (r.rank(bank, r.PILOT)[:-1, 0] == 48).all()
    assert (r.rank(bank, r.PILOT, closed=True) < 48).all()
    assert (r.rank(bank, r.BASE) < 48).all()
    assert (r.rank(bank, r.PILOT)[-1] == -1).all()
    assert np.array_equal(before, bank["score"])
    with pytest.raises(ValueError):
        r.validate([replace(rows[0], split="valid"), *rows[1:]], bank)
    bank["id"][0, -1] = 0
    with pytest.raises(ValueError):
        r.validate(rows, bank)
    for history, incoming in (([rows[0]], [rows[0]]), ([replace(rows[0], split="test")], rows[2:]),
                              ([rows[0]], [replace(rows[2], text=rows[0].text)])):
        with pytest.raises(ValueError):
            joint(history, incoming, "near")


@pytest.mark.parametrize("view", ["near", "long"])
def test_new_readings_ignore_query_labels_and_batch_composition(view):
    rows, _ = sample()
    past = rows[:20]
    incoming = [replace(c, split="test", text=c.text+"虚气衰") for c in rows[20:26]]
    first = joint(past, incoming, view, batch=4)
    second = joint(past, [replace(c, target="47") for c in incoming[::-1]], view, batch=3)
    for k, v in first.items():
        assert v.shape == (6, 80)
        assert np.array_equal(v, second[k][::-1])
        assert np.isfinite(v).all()
