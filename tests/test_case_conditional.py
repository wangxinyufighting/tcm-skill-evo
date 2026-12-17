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

from tcm_evo.caseskills import differential as d
from tcm_evo.caseskills import differential_stream as stream
from tcm_evo.caseskills.benchmark import Record
from tcm_evo.caseskills.conditional import contrast
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.renewal import ordinal, rule
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Writer:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **opts):
        self.calls.append(json.dumps(messages, ensure_ascii=False))
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("interrupted")
        return JSONResult({"skills": [rule(("within_peak_2", 1, "close"))]})


def dataset():
    names = tuple(f"h{i}" for i in range(21))
    past, rows = [], []
    for i in range(16):
        for j, text in enumerate(("甲", "乙")):
            cue = (f"s{i}",)
            y = "5 6" if not j else "3 4"
            other = chr(0x6000+i)
            past.append(Record(f"p{i}/{j}", "train", cue, y, names, other+text))
            rows.append(Record(f"q{i}/{j}", "train", cue, y, names, other+"丙"+text))
    ids = np.tile(np.arange(20, dtype=np.int16), (len(rows), 1))
    return past, rows, ids


def test_conditioning_uses_only_prior_case_labels():
    past, rows, ids = dataset()
    blind = [replace(r, target="") for r in rows]
    first = contrast(past, rows, ids)
    second = contrast(past, blind, ids)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert first["within_peak_2"][0, 5] == pytest.approx(.5/3)
    assert first["within_valley_2"][0, 4] == pytest.approx(-.5/3)
    assert first["global_peak_2"][0, 5] == pytest.approx(8/18)
    assert first["n"].min() == 2
    assert not first["repeat"].any()
    for bad in ([replace(past[0], split="valid")], [rows[1]], [past[0], past[0]]):
        with pytest.raises(ValueError):
            contrast(bad, rows, ids)
    same = contrast(past, [replace(rows[0], text=past[0].text)], ids[:1])
    assert same["repeat"].all() and not same["within_mean_2"].any()


def test_pair_criterion_and_interpreter():
    past, rows, ids = dataset()
    bank = dict(contrast(past, rows, ids), new=ids, confidence=ordinal(len(rows)))
    a = rule(("difference_peak_2", -1, "small"))
    assert d.parse(JSONResult({"skills": [a, a]}), 1) == {"r1_1": a}
    invalid = [rule((k, w, g)) for k, w, g in [("target", 1, "all"), ("within_mean_2", True, "far"),
                                             ("within_valley_20", 4, "small"), ("within_single_2", 1, "bad")]]
    assert not d.parse(JSONResult({"skills": invalid}), 1)
    np.testing.assert_array_equal(d.execute(bank, a, ablate=True), ids)
    assert 5 in d.execute(bank, rule(("within_peak_2", 2, "large"), ("within_peak_2", 2, "small")))[0, :5]
    history = [{"stats": {"keep": [0]*4, "a": [1, 0, 1, -1], "b": [1, 1, 0, 1]}} for _ in range(2)]
    assert d.decide(history, ["a", "b"], "keep")["selected"] == "keep"
    assert d.decide(history, ["a", "b"], "keep", paired=False)["selected"] == "a"


@pytest.mark.parametrize("scale", [2, 20])
def test_aggregate_differences_before_taking_maximum(scale):
    _, rows, ids = dataset()
    bank = {"new": ids, "confidence": ordinal(len(rows)), "repeat": np.zeros(len(rows), bool),
            "n": np.full((len(rows), 1), 10),
            f"within_peak_{scale}": np.zeros(ids.shape), f"global_peak_{scale}": np.zeros(ids.shape),
            f"difference_peak_{scale}": np.zeros(ids.shape)}
    # Two phrases have local scores .30 and .10 and global scores .40 and .00.
    # Their largest positive contrast is .10 even though .30 - .40 is negative.
    bank[f"within_peak_{scale}"][:, 5] = .30
    bank[f"global_peak_{scale}"][:, 5] = .40
    bank[f"difference_peak_{scale}"][:, 5] = .10
    action = rule((f"difference_peak_{scale}", 1., "all"))
    assert 5 in d.execute(bank, action)[0, :5]
    np.testing.assert_array_equal(d.execute(bank, action, ablate=True), ids)


def test_matching_within_the_same_label_and_symptom_only():
    from exchange_conditional import measure, movements

    _, rows, ids = dataset()
    # One group adds h5 twice and drops it once. The same tag in a separate group cannot match.
    blind = [replace(r, target="", cues=("g1" if i < 3 else "g2",)) for i, r in enumerate(rows[:4])]
    base = ids[:4].copy()
    base[2:, 4:6] = [5, 4]
    changed = base.copy()
    changed[:, 4:6] = changed[:, 4:6][:, ::-1]
    groups = movements(blind, base, changed)
    counts, vals = measure(groups, [{5}, set(), set(), {5}])
    assert counts["pairs"] == 2 and counts["mixed"] == 2
    assert counts["positive_in"] == counts["positive_out"] == 1
    np.testing.assert_allclose(vals.sum(0), [0., .5, -.5])
    assert counts["low"] == 0 and counts["high"] == 1
    with pytest.raises(ValueError, match="open inputs"):
        movements(rows[:4], base, changed)


def test_all_fixed_readings_apply_to_their_direct_phrase_evidence():
    past, rows, ids = dataset()
    bank = dict(contrast(past, rows, ids), new=ids, confidence=ordinal(len(rows)))
    for k, card in d.probes().items():
        if k == "keep":
            continue
        (key, weight, _), = card["steps"]
        order = np.argsort(-(bank["confidence"]+weight*bank[key]), axis=1, kind="stable")
        np.testing.assert_array_equal(d.execute(bank, card), np.take_along_axis(ids, order, axis=1))


def test_resumption_and_guarded_blind_plans(tmp_path):
    past, rows, ids = dataset()
    bank = dict(contrast(past, rows, ids), new=ids, confidence=ordinal(len(rows)))
    windows = schedule(rows, 8)
    first, second, third = (tmp_path / v for v in ("a", "b", "c"))
    paths = {j: first / f"rollouts/{i:02d}.json" for i, pos in enumerate(windows) for j in pos}
    guarded = [Checked(r, paths[i]) for i, r in enumerate(rows)]
    a, b, hidden = Writer(), Writer(), Writer()
    expected = stream.run(guarded, bank, first, a, "shown")
    changed = [replace(r, target="18") if i in windows[4] else r for i, r in enumerate(rows)]
    stream.run(changed, bank, second, b, "shown")
    assert a.calls[:2] == b.calls[:2] and len(a.calls) == 3
    assert all("正例" in json.loads(m)[1]["content"] for m in a.calls)
    for i in range(5):
        file = f"rollouts/{i:02d}.json"
        assert (first / file).read_bytes() == (second / file).read_bytes()
    stream.run(rows, bank, tmp_path / "hidden", hidden, "hidden")
    assert all("成对病例" not in json.loads(m)[1]["content"] for m in hidden.calls)
    with pytest.raises(LLMTransportError):
        stream.run(rows, bank, third, Writer(True), "shown")
    assert stream.run(rows, bank, third, Writer(), "shown") == expected
    assert (first / "state.json").read_bytes() == (third / "state.json").read_bytes()
    with pytest.raises(ValueError):
        stream.run([replace(r, split="test") for r in rows], bank, tmp_path / "invalid", Writer(), "shown")
