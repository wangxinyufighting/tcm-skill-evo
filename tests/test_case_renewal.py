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

from tcm_evo.caseskills import renewal as d
from tcm_evo.caseskills import renewal_stream as stream
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.llm.client import JSONResult, LLMTransportError


def test_release_frequency_definition_and_train_isolation():
    from check_hba_release import describe

    from tcm_evo.caseskills.benchmark import Record

    rows = [Record(str(i), "train", cues, "0", ("herb",)) for i, cues in
            enumerate([("a", "b"), ("b", "a"), ("a", "c"), ("c", "b"), ("a", "c"), ("c", "b"), ("c", "b")])]
    audit = describe(rows)
    assert audit["mean"] == pytest.approx(7/3)
    assert audit["definition1"] == pytest.approx(2/3)
    assert audit["drop_one"] == 0
    with pytest.raises(ValueError, match="invalid training"):
        describe([*rows, replace(rows[0], split="test")])


def test_same_id_shuffle_exact_expectation_and_two_finite_sample_limits():
    from itertools import permutations

    from case_specificity import allocation, analyze

    from tcm_evo.caseskills.benchmark import Record

    vocab = tuple("abcdefghij")
    rows = [Record(str(i), "test", ("shared",), gt, vocab, text)
            for i, (gt, text) in enumerate([("0 1 2 3 4", "first"), ("5 6 7 8 9", "second"),
                                            ("0 1 2 3 4", "first")])]
    blind = [replace(row, target="") for row in rows]
    pred = {row.key: list(vocab[5:] if i == 1 else vocab[:5]) for i, row in enumerate(blind)}
    controls = allocation(blind, pred, [True, False, False])
    assert controls["novel"][0]["ix"] == [1, 2]
    block = controls["2-9"][0]
    values = analyze(block, rows, 5)
    assert values.sum(0) == pytest.approx([15, 25/3, 10, 15])
    exact = [[len(set(p) & set(row.herbs)) for p, row in zip(ranks, rows, strict=True)]
             for ranks in permutations(block["rankings"])]
    np.testing.assert_allclose(values[:, 1], np.mean(exact, axis=0))
    with pytest.raises(ValueError, match="unblinded"):
        allocation(rows, pred, [False]*3)


def test_crossover_preserves_positions_and_imports_only_within_group_order():
    from allocation_renewal import cross

    head = np.array([True, True, False, False, False])
    before = np.array([[0, 2, 1, 3, 4], [4, 1, 3, 0, 2]])
    after = np.array([[3, 4, 1, 0, 2], [0, 1, 2, 3, 4]])
    assert cross(before, after, head).tolist() == [[1, 3, 0, 4, 2], [2, 0, 3, 1, 4]]
    assert cross(after, before, head).tolist() == [[2, 3, 0, 1, 4], [1, 0, 4, 3, 2]]
    for mask in (np.zeros(5, bool), np.ones(5, bool)):
        np.testing.assert_array_equal(cross(before, after, mask), after)
    with pytest.raises(ValueError, match="mismatched"):
        cross(before[:, :4], after[:, :4], head)


class Voice:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **opts):
        self.calls.append(json.dumps(messages, ensure_ascii=False))
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("transport failure")
        return JSONResult({"skills": [d.probes()[d.PILOT]]})


def training():
    rows, env = example()
    first = env["base"].astype(np.int16)
    rng = np.random.default_rng(6131)
    other = np.stack([rng.permutation(v) for v in first])
    return rows, {"new": first, "old": other, "confidence": d.ordinal(len(rows))}


def test_ledger_has_only_revealed_distinct_training_rows():
    rows, data = training()
    labels = np.zeros((2, 80), bool)
    labels[0, 0] = True
    ids = data["new"][:2].copy()
    ids[1, 0], ids[1, 1] = 1, 0
    rows = rows[:2]
    ledger = d.Ledger(rows[0].vocabulary)
    with pytest.raises(ValueError):
        ledger.add([replace(rows[0], split="valid"), rows[1]], ids, d.ordinal(2), labels)
    ledger.add(rows, ids, d.ordinal(2), labels)
    with pytest.raises(ValueError):
        ledger.add(rows, ids, d.ordinal(2), labels)
    record = ledger.summarize()
    assert record["count"].sum() == 40 and record["rank0"][0] == .5
    for key in ("rank0", "rank1", "score0", "score1"):
        assert abs(record[key].sum()) < 1e-10


def test_revision_retention_and_retirement():
    def trial(a, b):
        return {"keep": [0, 0, 0], "old": [0, 0, a], "next": [0, 0, b]}

    for gaps, expected in [([(2, 1), (2, 1)], "old"), ([(-1, 1), (2, -1)], "keep"), ([(0, 1), (2, 3)], "next")]:
        assert d.decide([trial(*v) for v in gaps], ["next"], "old")["selected"] == expected
    proposed = JSONResult({"skills": [d.rule(("score", 1, 100, 2., "agree"))]})
    assert not d.parse(proposed, 2, False) and d.parse(proposed, 2, True)
    bad = JSONResult({"skills": [d.rule(("rank", 1, x, 1., "all")) for x in (0, 1001, True, 20.5)]})
    assert not d.parse(bad, 1, True)


def test_stale_and_current_evidence_are_separable():
    rows, data = training()
    score, base = data["confidence"][:3], data["new"][:3].copy()
    base[2] = -1
    live = d.Ledger(rows[0].vocabulary).summarize()
    past = d.Ledger(rows[0].vocabulary).summarize()
    live["score0"][8] = 30
    past["score0"][8] = -20
    live["count"][8] = past["count"][8] = 30
    for gate in ("all", "old", "agree", "disagree"):
        rule = d.rule(("score", 0, 10, 2., gate))
        new = d.rank(base, score, np.array([False, True, False]), live, past, rule)
        assert (8 in new[0, :5]) == (gate in ("all", "disagree"))
        assert np.array_equal(new[1:], base[1:])
        assert np.array_equal(np.sort(new), np.sort(base))


def test_propose_after_reveal_resume_and_hidden(tmp_path):
    rows, bank = training()
    windows = schedule(rows, 8)
    base, twin, resumed = (tmp_path / k for k in ("base", "twin", "resumed"))
    files = {j: base / f"rollouts/{i:02d}.json" for i, w in enumerate(windows) for j in w}
    client, other, hidden = Voice(), Voice(), Voice()
    guarded = [Checked(r, files[i]) for i, r in enumerate(rows)]
    expected = stream.run(guarded, bank, base, client, "shown")
    changed = [replace(r, target="42 43") if j in windows[4] else r for j, r in enumerate(rows)]
    stream.run(changed, bank, twin, other, "shown")
    assert client.calls[:2] == other.calls[:2] and len(client.calls) == 3
    for i in range(5):
        name = f"rollouts/{i:02d}.json"
        assert (base / name).read_bytes() == (twin / name).read_bytes()
    stream.run(rows, bank, tmp_path / "hidden", hidden, "hidden")
    assert all("当前试验" in c for c in client.calls) and all("当前试验" not in c for c in hidden.calls)
    restart = Voice()
    stream.run(rows, bank, tmp_path / "restart", restart, "restart")
    assert restart.calls[0] == client.calls[0]
    assert all("旧版同例净增" not in message for message in restart.calls)
    assert all("旧版同例净增" in message for message in client.calls[1:])
    with pytest.raises(LLMTransportError):
        stream.run(rows, bank, resumed, Voice(True), "shown")
    assert stream.run(rows, bank, resumed, Voice(), "shown") == expected
    assert (base / "state.json").read_bytes() == (resumed / "state.json").read_bytes()
    assert (base / "memory.json").read_bytes() == (resumed / "memory.json").read_bytes()
    with pytest.raises(ValueError):
        stream.run([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "abort", Voice(), "shown")
