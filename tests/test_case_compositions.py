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

from bench_compositions import verify
from composition_cases import assign
from test_case_readings import Checked
from test_case_scoped import data, examples

from tcm_evo.caseskills import compositions as cp
from tcm_evo.caseskills import motifs
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.data.dataset import text_key
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Client:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **kw):
        self.calls.append(messages)
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("disconnected")
        skill = cp.card([0., 0., 1., .5, .25, 0.], .15, .5, "test")
        return JSONResult({"skills": [skill, dict(skill, conflict=1.)]})


def test_composition_group_split_and_guard(tmp_path):
    sample = examples(200)
    split = assign(sample+[replace(r, text=r.text+" ，", cid=r.cid+"b") for r in sample])
    a, b = [{text_key(c.text) for c in split[s]} for s in ("train", "test")]
    assert a and b and not a & b
    past, rows, signals, _ = data(tmp_path)
    windows = schedule(rows, 8)
    path = {j: tmp_path / "a/rollouts" / f"{i:02d}.json" for i, w in enumerate(windows) for j in w}
    guarded = [Checked(c, path[j]) for j, c in enumerate(rows)]
    bank = motifs.cached(tmp_path / "signals", past, guarded, signals, None)
    client = Client()
    state = cp.run(guarded, bank, tmp_path / "a", client)
    assert len(client.calls) == len(state["decisions"]) == 3
    changed = list(rows)
    for j in windows[2]:
        changed[j] = replace(rows[j], target="0 2 4 8 16 17")
    bank2 = motifs.cached(tmp_path / "signals", past, changed, signals, None)
    other = Client()
    cp.run(changed, bank2, tmp_path / "b", other)
    assert other.calls[0] == client.calls[0]
    for i in range(3):
        name = f"rollouts/{i:02d}.json"
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    with pytest.raises(ValueError, match="labels"):
        cp.run(changed, bank, tmp_path / "a", Client())
    for invalid in ([replace(past[0], split="valid"), *past[1:]], [rows[0], *past[1:]]):
        with pytest.raises(ValueError):
            motifs.compile_bank(invalid, rows, signals, None)
    with pytest.raises(ValueError):
        cp.run([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "bad", Client())


def test_whole_program_resume_and_masking(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    bank = motifs.compile_bank(past, rows, signals, None)
    client = Client()
    complete = cp.run(rows, bank, tmp_path / "full", client)
    assert verify(complete, "curves")["decisions"] == complete["decisions"]
    broken = tmp_path / "broken"
    with pytest.raises(LLMTransportError):
        cp.run(rows, bank, broken, Client(True))
    assert len(read_json(broken / "state.json")["history"]) == 2
    assert read_json(broken / "rollouts/02.json")["rankings"]
    retry = Client()
    assert cp.run(rows, bank, broken, retry) == complete
    assert retry.calls == client.calls[1:]
    assert (broken / "state.json").read_bytes() == (tmp_path / "full/state.json").read_bytes()
    for mode in ("unit", "hidden"):
        c = Client()
        cp.run(rows, bank, tmp_path / mode, c, mode=mode)
        for event in c.calls:
            prompt = json.loads(event[-1]["content"])
            if mode == "hidden":
                assert set(prompt) == {"轮次", "工具顺序", "此前自行提出", "说明"}
            else:
                assert set(prompt["各工具独立探测"]) == {k+"@1" for k in cp.VIEWS}
    complete["history"][1]["active"] = "r1_1"
    with pytest.raises(ValueError):
        verify(complete, "curves")


def test_program_integrity(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    bank = motifs.compile_bank(past, rows, signals, None)
    skill = cp.card([.5, .2, .7, .2, .8, 0.], -.2, .5)
    noisy = [dict(skill, conflict=float("nan")), dict(skill, weights=[True]*6), skill, skill]
    assert cp.parse(JSONResult({"skills": noisy}), 1) == {"r1_1": skill}
    assert not cp.parse(JSONResult({"skills": [skill]}, ok=False), 2)
    bank["invalid"][0] = True
    for k in cp.PROBES:
        ids = cp.rank(bank, cp.PROBES[k])
        assert (ids[0] == -1).all()
        assert all(len(set(v)) == 20 and set(v).issubset(full)
                   for v, full in zip(ids[1:], bank["id"][1:], strict=True))
    bank["direct"].fill(1.)
    bank["link"].fill(-1.)
    muted = dict(cp.PROBES["link@1"], conflict=0.)
    assert np.array_equal(cp.rank(bank, muted), cp.rank(bank, cp.PROBES["base"]))


def test_adoption_never_credits_a_previous_trial():
    windows = [{"active": "a", "totals": {"a": [7, 12], "b": [6, 18], "c": [7, 7]}},
               {"active": "a", "totals": {"a": [7, 12], "b": [12, 18], "c": [8, 10]}}]
    assert cp.choose(windows, ["b", "c"], "a")["selected"] == "c"
    assert cp.choose(windows, ["b"], "a")["selected"] == "a"
    with pytest.raises(ValueError):
        cp.choose(windows, ["c"], "b")
    with pytest.raises(ValueError):
        cp.choose(windows[:1], ["c"], "a")
