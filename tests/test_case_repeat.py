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

from bench_repeat import check
from repeat_cases import evidence, exercise
from repeat_inputs import remove_equal, scores
from test_case_readings import Checked
from test_case_scoped import examples

from tcm_evo.caseskills import moment_rules, moments
from tcm_evo.caseskills import repeat_rules as rules
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.data.dataset import text_key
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
        return JSONResult({"skills": [rules.PROBES[k] for k in ("mask", "reset", "soft")]})


def example_bank():
    past = examples(9)
    rows = [replace(c, cid="new"+c.cid, target="2 3 4 7") for c in past]
    size = len(rows)
    index = np.tile(np.arange(30), (size, 1))
    rng = np.random.default_rng(100)
    start, current, masked = rng.random((3, size, 30))
    bank = {"id": index, "start": start, "current": current, "masked": masked,
            "prior": np.full_like(start, .12), "invalid": np.zeros(size, bool)}
    return past, rows, bank


def test_leave_entire_reference_and_same_text_only():
    past, rows, raw = example_bank()
    duplicates = [replace(c, cid="copy"+c.cid) for c in past]
    a, b = exercise(past+rows+duplicates)
    assert a and b
    assert not {(text_key(c.text), frozenset(c.herbs)) for c in a}.intersection(
        (text_key(c.text), frozenset(c.herbs)) for c in b)
    assert {text_key(c.text) for c in b}.issubset({text_key(c.text) for c in a})
    with pytest.raises(ValueError):
        exercise([replace(past[0], split="test")])
    for invalid in ([rows[0], *past[1:]], [replace(past[0], split="valid"), *past[1:]]):
        with pytest.raises(ValueError):
            evidence(invalid, rows, raw)
    past = past+duplicates
    bank = evidence(past, rows, raw)
    assert (bank["count"] == 2).all() and (bank["distinct"] == 1).all()
    assert (bank["unique"] == bank["votes"]).all()
    rows[0] = replace(rows[0], text="未曾见过的主治")
    bank = evidence(past, rows, raw)
    assert not bank["count"][0] and not bank["unique"][0].any()
    assert np.array_equal(rules.rank(bank, rules.PROBES["mask"])[0], rules.rank(bank, rules.PROBES["base"])[0])


def test_mask_removes_only_equal_text():
    past, rows, raw = example_bank()
    ids = raw["id"]
    data = moments.compile_moments(past, rows, ids)
    data.update({"id": ids, "score": raw["start"], "invalid": raw["invalid"], "prior": raw["prior"]})
    for k in ("edge", "shape", "link"):
        data[k] = np.zeros_like(raw["start"])
    skill = moment_rules.PROBES["cross_1"]
    altered = remove_equal(past, rows, data, skill)
    scores(altered, skill)
    near, long = [moments.factors(past, rows, k) for k in ("near", "long")]
    x, z = [(b @ a.T).toarray() for a, b in (near, long)]
    weight = x*z*(x+z)/2
    for i, row in enumerate(rows):
        for j, query in enumerate(past):
            if text_key(query.text) == text_key(row.text):
                weight[i, j] = 0.
    y = np.array([[h in p.herbs for h in p.vocabulary] for p in past])
    np.testing.assert_allclose(altered["cross_mass"][:, 0], weight.sum(1), atol=1e-5)
    np.testing.assert_allclose(altered["cross"], weight @ (y-y.mean(0)), atol=1e-5)


def test_repeated_case_blindness_and_recovery(tmp_path):
    past, rows, bank = example_bank()
    batches = schedule(rows, 6)
    paths = {j: tmp_path / "full/rollouts" / f"{i:02d}.json" for i, ids in enumerate(batches) for j in ids}
    checked = [Checked(r, paths[i]) for i, r in enumerate(rows)]
    client = Voice()
    env = evidence(past, checked, bank)
    full = rules.run(checked, env, tmp_path / "full", client)
    assert check(full, "shown")["decisions"] == full["decisions"]
    altered = rows.copy()
    for j in batches[2]:
        altered[j] = replace(rows[j], target="1 4 9")
    other = Voice()
    rules.run(altered, evidence(past, altered, bank), tmp_path / "changed", other)
    assert client.calls[0] == other.calls[0]
    for i in range(3):
        name = f"rollouts/{i:02d}.json"
        assert (tmp_path / "full" / name).read_bytes() == (tmp_path / "changed" / name).read_bytes()
    with pytest.raises(LLMTransportError):
        rules.run(rows, env, tmp_path / "retry", Voice(True))
    assert len(read_json(tmp_path / "retry/state.json")["history"]) == 2
    assert rules.run(rows, env, tmp_path / "retry", Voice()) == full
    assert (tmp_path / "retry/state.json").read_bytes() == (tmp_path / "full/state.json").read_bytes()
    hidden = Voice()
    rules.run(rows, env, tmp_path / "hidden", hidden, mode="hidden")
    for event in hidden.calls:
        assert set(json.loads(event[-1]["content"])) == {"轮次", "探测操作", "自己此前提出", "说明"}
    with pytest.raises(ValueError):
        rules.run([replace(rows[0], split="test"), *rows[1:]], env, tmp_path / "bad", Voice())
    noise = rules.uniform([True, 0., 0., .2])
    assert not rules.parse(JSONResult({"skills": [noise, rules.uniform([0., 2., -.5, 0.])]}), 1)
