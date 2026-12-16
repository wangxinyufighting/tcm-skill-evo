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

from bench_moments import check, vote
from moment_sensitivity import subsets
from test_case_readings import Checked
from test_case_scoped import data

from tcm_evo.caseskills import compositions, moments, motifs
from tcm_evo.caseskills import moment_rules as rules
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Client:
    def __init__(self, fail=False):
        self.fail = fail
        self.events = []

    def chat_json(self, messages, **kwargs):
        self.events.append(messages)
        if self.fail and len(self.events) == 2:
            raise LLMTransportError("disconnect")
        program = dict(rules.PILOT, weak=rules.BASE["weak"], rich=rules.PROBES["cross_1"]["rich"])
        return JSONResult({"skills": [program, rules.PILOT]})


def test_moment_pre_reveal_and_split(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    windows = schedule(rows, 8)
    paths = {j: tmp_path / "a/rollouts" / f"{i:02d}.json" for i, ids in enumerate(windows) for j in ids}
    guarded = [Checked(c, paths[j]) for j, c in enumerate(rows)]
    bank = motifs.compile_bank(past, guarded, signals, None)
    bank.update(moments.cached(tmp_path / "moments", past, guarded, bank["id"]))
    client = Client()
    first = rules.run(guarded, bank, tmp_path / "a", client)
    assert check(first, "shown")["decisions"] == first["decisions"]
    changed = list(rows)
    for j in windows[2]:
        changed[j] = replace(rows[j], target="1 7 8 17 19 22")
    second = Client()
    bank.update(moments.cached(tmp_path / "moments", past, changed, bank["id"]))
    rules.run(changed, bank, tmp_path / "b", second)
    assert client.events[0] == second.events[0]
    for i in range(3):
        path = f"rollouts/{i:02d}.json"
        assert (tmp_path / "a" / path).read_bytes() == (tmp_path / "b" / path).read_bytes()
    with pytest.raises(ValueError, match="labels"):
        rules.run(changed, bank, tmp_path / "a", Client())
    for invalid in ([replace(past[0], split="test"), *past[1:]], [rows[0], *past[1:]]):
        with pytest.raises(ValueError):
            moments.compile_moments(invalid, rows, bank["id"])
    with pytest.raises(ValueError):
        rules.run([replace(rows[0], split="valid"), *rows[1:]], bank, tmp_path / "bad", Client())


def test_moment_resume_and_hidden(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    bank = motifs.compile_bank(past, rows, signals, None)
    bank.update(moments.compile_moments(past, rows, bank["id"]))
    normal = Client()
    result = rules.run(rows, bank, tmp_path / "full", normal)
    with pytest.raises(LLMTransportError):
        rules.run(rows, bank, tmp_path / "resume", Client(True))
    assert len(read_json(tmp_path / "resume/state.json")["history"]) == 2
    assert read_json(tmp_path / "resume/rollouts/02.json")["rankings"]
    retry = Client()
    assert rules.run(rows, bank, tmp_path / "resume", retry) == result
    assert normal.events[1:] == retry.events
    assert (tmp_path / "full/state.json").read_bytes() == (tmp_path / "resume/state.json").read_bytes()
    hidden = Client()
    rules.run(rows, bank, tmp_path / "hidden", hidden, mode="hidden")
    for event in hidden.events:
        assert set(json.loads(event[-1]["content"])) == {"轮次", "可选工具", "此前提案", "说明"}


def test_joint_counts_equal_dense_reference(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    ids = motifs.compile_bank(past, rows, signals, None)["id"]
    bank = moments.compile_moments(past, rows, ids, block=7)
    labels = np.asarray([[h in r.herbs for h in past[0].vocabulary] for r in past], np.float32)
    sim = {}
    for view in moments.VIEWS:
        x, z = moments.factors(past, rows, view)
        sim[view] = z.toarray() @ x.toarray().T
    for key, s in (("long3", sim["long"]**3),
                   ("cross", sim["near"]*sim["long"]*(sim["near"]+sim["long"])/2)):
        direct = np.take_along_axis(s @ (labels-labels.mean(0)), ids, 1)
        np.testing.assert_allclose(direct, bank[key], atol=2e-5)
        np.testing.assert_allclose(s.sum(1), bank[key+"_mass"][:, 0], atol=2e-5)
    x, z = moments.factors([replace(r, text="一") for r in past], rows, "long")
    assert x.shape[1] == z.shape[1] == 0


def test_branch_execution_and_untrusted_instructions(tmp_path):
    p = rules.PILOT
    candidates = [dict(p, weak=["leak", "near2", 1., .1, .5, 0.]),
                  dict(p, mid=["long2", "near2", 0., 0., float("nan"), 0.]), p, p]
    assert rules.parse(JSONResult({"skills": candidates}), 2) == {"r2_1": p}
    past, rows, signals, _ = data(tmp_path)
    bank = motifs.compile_bank(past, rows, signals, None)
    bank.update(moments.compile_moments(past, rows, bank["id"]))
    bank["long3_mass"][:3, 0] = [0., .02, .2]
    bank["invalid"][-1] = True
    skill = dict(p, weak=rules.BASE["weak"], rich=rules.PROBES["cross_1"]["rich"])
    ids = rules.rank(bank, skill)
    for i, (k, mask) in enumerate(rules.bands(bank).items()):
        assert mask[i]
        assert np.array_equal(ids[mask], rules.rank(bank, rules.uniform(skill[k]))[mask])
    assert np.array_equal(rules.rank(bank, rules.BASE), compositions.rank(bank, compositions.PROBES["half"]))
    assert (ids[-1] == -1).all() and (vote(bank)[-1] == -1).all()
    assert all(len(set(v)) == 20 and set(v) <= set(src)
               for v, src in zip(ids[:-1], bank["id"][:-1], strict=True))


def test_novelty_filters_do_not_require_targets(tmp_path):
    past, rows, _, _ = data(tmp_path)
    txt = ("气短", past[0].text, "标签1", "无力", "陌生", past[0].text+"外")
    blind = [replace(r, split="test", target="", text=t) for r, t in zip(rows[:6], txt, strict=True)]
    blind[4] = replace(blind[4], cues=("new",))
    flags = subsets(past, blind, {blind[3].cid})
    assert flags["clean"].tolist() == [True, False, False, False, True, True]
    assert flags["unseen_symptoms"].tolist() == [False, False, False, False, True, False]
    assert flags["distant"].tolist() == [True, False, False, False, True, False]
    with pytest.raises(ValueError):
        subsets(past, [past[0]], set())
