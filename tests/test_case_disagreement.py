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
from test_case_register import example

from tcm_evo.caseskills import disagreement as d
from tcm_evo.caseskills import disagreement_stream as stream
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
        return JSONResult({"skills": [d.probes()["joint0.2_agree"]]})


def test_two_comparators_required():
    def choose(a, b):
        pair = [{"active": "keep", "baseline": {"v": x}, "relative": {"v": y}}
                for x, y in zip(a, b, strict=True)]
        return d.choose(pair, ["v"], "keep")["selected"]
    strong, weak, loss = [6, 5, 1, 4], [8, 4, 3, 1], [3, 1, 2, -1]
    assert choose([strong]*2, [strong]*2) == "v"
    assert choose([strong]*2, [weak]*2) == "keep"
    assert choose([strong, loss], [strong]*2) == "keep"
    assert d.credit([weak]) < 0 < d.credit([strong])


def test_conflict_support_and_invalid_actions():
    rows, bank = example()
    for k in ("p2", "p4", "p8"):
        v = bank[k]
        v[:4] = 0.
        v[:4, 6] = .9
    bank["p2"][0, 4] = 1.
    bank["base"][2] = -1
    bank["repeat"][3] = True
    env = d.features(rows, bank)
    assert d.apply(env, d.probes()["strict0.4_agree"])[:4, 4].tolist() == [4, 6, -1, 4]
    assert d.apply(env, d.probes()["strict0.4"])[:4, 4].tolist() == [6, 6, -1, 4]
    for skill in d.probes().values():
        out = d.apply(env, skill)
        assert np.array_equal(np.sort(out, axis=1), np.sort(bank["base"], axis=1))
        assert np.array_equal(out[:, :4], bank["base"][:, :4])
    invalid = [d.skill(("joint", x, 0., 0., "any")) for x in (-2., True, float("nan"), "0.1")]
    assert not d.parse(JSONResult({"skills": invalid}), 1)
    assert not d.parse(JSONResult({"skills": [d.skill(("broad", 0., 0., 0., "upwards"))]}), 1)


def test_propose_after_reveal_resume_and_hidden(tmp_path):
    rows, bank = example()
    windows = schedule(rows, 8)
    base, twin, resumed = (tmp_path / k for k in ("base", "twin", "resumed"))
    files = {j: base / f"rollouts/{i:02d}.json" for i, w in enumerate(windows) for j in w}
    client, other, hidden = Voice(), Voice(), Voice()
    guarded = [Checked(r, files[i]) for i, r in enumerate(rows)]
    expected = stream.run(guarded, bank, base, client, "shown")
    changed = [replace(r, target="42 43") if j in windows[3] else r for j, r in enumerate(rows)]
    stream.run(changed, bank, twin, other, "shown")
    assert client.calls[:2] == other.calls[:2] and len(client.calls) == 3
    for i in range(4):
        name = f"rollouts/{i:02d}.json"
        assert (base / name).read_bytes() == (twin / name).read_bytes()
    stream.run(rows, bank, tmp_path / "hidden", hidden, "hidden")
    assert all("逐窗对原判" in c for c in client.calls) and all("逐窗对原判" not in c for c in hidden.calls)
    with pytest.raises(LLMTransportError):
        stream.run(rows, bank, resumed, Voice(True), "shown")
    assert stream.run(rows, bank, resumed, Voice(), "shown") == expected
    assert (base / "state.json").read_bytes() == (resumed / "state.json").read_bytes()
    with pytest.raises(ValueError):
        stream.run([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "abort", Voice(), "shown")
