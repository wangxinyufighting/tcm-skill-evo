from __future__ import annotations

import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_hba import metric
from hba_cases import align_names, cases, freeze, seed_cases
from test_case_readings import Checked, dataset

from tcm_evo.caseskills import exchange
from tcm_evo.io import digest, read_json, save_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


def features(rows):
    p = np.arange(len(rows[0].vocabulary), dtype=float)[::-1]/40
    s = np.random.default_rng(42).normal(0, .1, (len(rows), len(p)))
    return {"original_prior": p, "original_width": np.ones((len(rows), 1)),
            "original_span": s, "original_half": -s, "original_gap": np.roll(s, 2, axis=1)}


class Learner:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **kw):
        self.calls.append(messages)
        i = json.loads(messages[1]["content"])["轮次"]
        if i == 2 and self.fail:
            raise LLMTransportError("network down")
        rule = dict(exchange.fixed([i, 1, 1]), lesson="test")
        return JSONResult({"skills": [rule, rule]})


def test_label_blind_commitment_and_future_reveal(tmp_path):
    _, rows = dataset()
    env = features(rows)
    folder = tmp_path / "run"
    groups = exchange.schedule(rows, 6)
    paths = {j: folder / "rollouts" / f"{i:02d}.json" for i, batch in enumerate(groups) for j in batch}
    guarded = [Checked(c, paths[i]) for i, c in enumerate(rows)]
    learner = Learner()
    exchange.run(guarded, env, folder, learner)
    changed = list(rows)
    for j in groups[2]:
        changed[j] = replace(rows[j], target="11")
    b = Learner()
    exchange.run(changed, env, tmp_path / "mutated", b)
    for i in range(3):
        file = Path("rollouts") / f"{i:02d}.json"
        assert (folder / file).read_bytes() == (tmp_path / "mutated" / file).read_bytes()
    assert learner.calls[:2] == b.calls[:2]
    assert learner.calls[2] != b.calls[2]
    with pytest.raises(ValueError, match="training outcomes"):
        exchange.run(changed, env, folder, Learner())
    for bad in ([replace(rows[0], split="test"), *rows[1:]], rows + rows[:1]):
        with pytest.raises(ValueError):
            exchange.run(bad, env, tmp_path / "bad", Learner())


def test_transport_resume_and_hidden_control(tmp_path):
    _, rows = dataset()
    env = features(rows)
    full = exchange.run(rows, env, tmp_path / "full", Learner())
    with pytest.raises(LLMTransportError):
        exchange.run(rows, env, tmp_path / "reset", Learner(True))
    assert len(read_json(tmp_path / "reset/state.json")["history"]) == 1
    assert full == exchange.run(rows, env, tmp_path / "reset", Learner())
    assert (tmp_path / "full/state.json").read_bytes() == (tmp_path / "reset/state.json").read_bytes()
    hidden = Learner()
    exchange.run(rows, env, tmp_path / "hidden", hidden, masked=True)
    assert len(hidden.calls) == 4
    for messages in hidden.calls:
        assert "本次成绩" not in str(messages)
        assert all(row.text not in str(messages) for row in rows)


def test_exchange_guard_handles_tradeoffs_and_invalid_programs():
    history = [{"totals": {"start": [7, 20, 4], "v01": [9, 19, 3]}, "n": 8}]*2
    assert exchange.choose(history, "start") == "start"
    assert exchange.choose(history, "start", protect=False) == "v01"
    for scores in ([9, 21, 3], [9, 19, 4], [9, 21, 4]):
        history = [{"totals": {"start": [7, 20, 4], "v01": scores}, "n": 8}]*2
        assert exchange.choose(history, "start") == ("v01" if scores == [9, 21, 4] else "start")
    rule = dict(exchange.fixed([0, 0, 0]), lesson="test")
    with pytest.raises(ValueError):
        exchange.parse(rule)
    broken = deepcopy(exchange.PROBES["uniform"])
    broken["rich"]["contrast"] = float("nan")
    with pytest.raises(ValueError):
        exchange.parse(dict(broken, lesson="invalid"))


def test_relabeling_and_hba_row_metric():
    src = [{"herb": ["B", "A"]}, {"herb": ["B"]}]
    assert align_names(src, [[0, 1], [0]], ["A", "B"], "herb")["same"] == 0
    with pytest.raises(ValueError):
        align_names(src, [[0, 1], [1]], ["A", "B"], "herb")
    a = dataset()[0][0]
    b = replace(a, cid="new", target="0")
    scores = metric([a, b], {a.key: list(a.vocabulary[:5])}, set())
    assert scores["p5"] == .2 and scores["r5"] == .75
    assert scores["f5"] == pytest.approx((2/7+2/6)/2)
    with pytest.raises(ValueError):
        metric([a], {a.key: ["a", "a"]}, set())


def test_experiment_separates_input_and_label_files(tmp_path):
    inputs = [[str(i), ["a"], "病例"+str(i)] for i in range(4300)]
    ids, labels = list(range(len(inputs))), ["0"]*len(inputs)
    save_json(tmp_path / "inputs.json", inputs)
    save_json(tmp_path / "vocab.json", ["甲"])
    audit = {"ids": digest(ids), "labels": digest(labels)}
    save_json(tmp_path / "dataset.json", {"inputs": digest(inputs), "vocab": digest(["甲"]),
                                          "seeds": {"42": {"train": audit}}})
    save_json(tmp_path / "42/train_ids.json", ids)
    assert not cases(tmp_path, 42, "train")[0].target
    with pytest.raises(FileNotFoundError):
        seed_cases(tmp_path, 42, ["甲"])
    assert (tmp_path / "42/prior.json").exists()
    save_json(tmp_path / "42/train_labels.json", labels)
    evidence, practice = seed_cases(tmp_path, 42, ["甲"])
    assert not {c.key for c in evidence}.intersection(c.key for c in practice)
    with pytest.raises(ValueError, match="conflicting"):
        freeze(tmp_path / "42/prior.json", {"other": "ranking"})
