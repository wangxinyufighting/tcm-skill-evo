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

from audit_scoped import recount, switching
from eval_scoped import ROW, local_effect, row_scores
from scoped_policy import decision, ids_to_names, predictions, transfer_scale
from test_case_readings import Checked

from tcm_evo.caseskills import local_actions as ops
from tcm_evo.caseskills import local_learning as study
from tcm_evo.caseskills import readings
from tcm_evo.caseskills.benchmark import Record
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError

VOCAB = tuple(f"标签{j}" for j in range(30))


def examples(n=32):
    return [Record(f"c{i}", "train", (f"g{i%12}",), f"{i%10} {(i+1)%10} 12 15 18 {20+i%5}",
                   VOCAB, "头痛气虚" + ("腹痛" if i % 2 else "呕吐") + str(i)) for i in range(2*n)]


def data(tmp_path):
    rows = examples()
    past, future = rows[:32], rows[32:]
    signals = readings.hydrate(readings.compile_books(tmp_path / "signals", past, [], future), slice(None))
    return past, future, signals, ops.environment(past, future, signals)


def card(key="all"):
    return {"scope": key, "lesson": "test", "front": [.3, .1, 1.2, .25], "back": [.1, .5, 1.3, .32]}


class Client:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **kwargs):
        self.calls.append(messages)
        event = json.loads(messages[-1]["content"])
        if self.fail and event["阶段"] == 2:
            raise LLMTransportError("mock timeout")
        return JSONResult({"skills": [card(event["可选条件"][0])]})


def test_no_reveal_before_submission_or_self_evidence(tmp_path):
    past, future, signals, env = data(tmp_path)
    batches = schedule(future, 8)
    # The synthetic texts otherwise tie across all actions. Force a real observable swap.
    signals["original_gap"] = np.random.default_rng(42).normal(0, .4, signals["original_gap"].shape)
    env = ops.environment(past, future, signals)
    out = tmp_path / "blind"
    paths = {j: out / "rollouts" / f"{i:02d}.json" for i, group in enumerate(batches) for j in group}
    guarded = [Checked(c, paths[i]) for i, c in enumerate(future)]
    guarded_env = ops.environment(past, guarded, signals)
    a = Client()
    study.run(guarded, guarded_env, out, a)
    rankings = read_json(out / "rollouts/02.json")["rankings"]
    changed = list(future)
    for pos, j in enumerate(batches[2]):
        target = " ".join(map(str, rankings["uniform"][pos][:5]))
        changed[j] = replace(future[j], target=target)
    b = Client()
    study.run(changed, ops.environment(past, changed, signals), tmp_path / "other", b)
    assert a.calls[0] == b.calls[0] and a.calls[1] != b.calls[1]
    for i in range(3):
        key = f"rollouts/{i:02d}.json"
        assert (out / key).read_bytes() == (tmp_path / "other" / key).read_bytes()
    with pytest.raises(ValueError, match="corrupt training"):
        study.run(changed, env, out, a)
    for invalid in ([replace(past[0], split="valid"), *past[1:]], [future[0], *past[1:]]):
        with pytest.raises(ValueError):
            ops.environment(invalid, future, signals)
    with pytest.raises(ValueError):
        study.run([replace(future[0], split="test"), *future[1:]], env, tmp_path / "bad", Client())


def test_atomic_replay_and_masked_prompt(tmp_path):
    _, rows, _, env = data(tmp_path)
    full = study.run(rows, env, tmp_path / "full", Client())
    reset = tmp_path / "reset"
    with pytest.raises(LLMTransportError):
        study.run(rows, env, reset, Client(True))
    assert len(read_json(reset / "state.json")["history"]) == 2
    assert read_json(reset / "rollouts/02.json")["rankings"]
    second = study.run(rows, env, reset, Client())
    assert second == full
    assert (reset / "state.json").read_bytes() == (tmp_path / "full/state.json").read_bytes()
    m = Client()
    study.run(rows, env, tmp_path / "hidden", m, masked=True)
    assert len(m.calls) == 3
    for messages in m.calls:
        event = json.loads(messages[-1]["content"])
        assert "当前已启用" not in event and "全窗探测相对现任净增" not in event
        assert all(c.text not in str(event) for c in rows)


def test_locality_single_list_and_no_sibling_queries(tmp_path):
    past, rows, raw, env = data(tmp_path)
    sample = 11
    subset = {k: (v if k.endswith("prior") else v[sample:sample+1]) for k, v in raw.items()}
    isolated = ops.environment(past, [rows[sample]], subset)
    for k in ("x", "one", "two"):
        np.testing.assert_allclose(env[k][sample], isolated[k][0], atol=1e-6)
    root = ops.order(env, ops.ROOT)
    env["head"] = np.arange(len(rows)) % 5
    step = {"card": dict(card("head_low"), front=None), "stage": 2, "rate": .4}
    revised, masks = ops.enact(env, root, [step], [r.key for r in rows])
    mask = masks[0]
    assert 0 < mask.sum() < len(rows)
    assert np.array_equal(revised[~mask], root[~mask])
    assert np.array_equal(revised[:, :5], root[:, :5])
    assert all(len(set(r)) == 20 for r in revised)
    assert np.array_equal(ops.replace_ranks(env, root, dict(card("head_low"), back=None))[:, :5],
                          ops.order(env, card()["front"])[:, :5])


def test_local_benefit_must_transfer_and_exceed_the_complement():
    cards = {"s2_1": card("mass_low")}
    trial = {"inside": 40, "outside": 60, "in_gain": [2, 1], "out_gain": [0, 3]}

    def evidence(**kw):
        return {"candidates": {"s2_1": dict(trial, **kw)}}

    assert study.choose([evidence(), evidence()], cards, 2)["rate"] == .4
    assert study.choose([evidence(), evidence(in_gain=[-1, 0])], cards, 2) is None
    assert study.choose([evidence(out_gain=[5, 0]), evidence(out_gain=[5, 0])], cards, 2) is None
    assert study.choose([evidence(inside=20), evidence()], cards, 2) is None
    with pytest.raises(ValueError):
        study.choose([evidence()], cards, 2)


def test_bounded_rules_and_invalid_rankings():
    with pytest.raises(ValueError):
        ops.parse(card("all"), True)
    for extra in ({"back": [.7, .8, 1, .3]}, {"front": [0., .2, float("nan"), .6]},
                  {"scope": "head_unknown"}, {"front": None, "back": None}, {"bad": 2}):
        with pytest.raises(ValueError):
            ops.parse(dict(card("clues_high"), **extra), True)
    one = card("head_low")
    assert ops.proposals(JSONResult({"skills": [one, dict(one, lesson="another")]}), True) == [one]
    _, hits = study.reveal(examples(1), {"failed": np.full((2, 20), -1, int)})
    assert not hits["failed"].any()


def test_scoped_metrics_and_hit_columns():
    # 2/6 hits by position five, then 4/6, then 5/6. Distinguish each P, R and F1.
    row = replace(examples(1)[0], target="0 4 5 9 15 20")
    rank = list(VOCAB[:20])
    values = row_scores([row], {row.key: rank}, {VOCAB[0]})
    observed = dict(zip(ROW, values[0], strict=True))
    assert observed == pytest.approx({
        "p5": 2/5, "r5": 2/6, "f5": 4/11, "p10": 4/10, "r10": 4/6, "f10": 8/16,
        "p20": 5/20, "r20": 5/6, "f20": 10/26, "tail5": 1/5,
    })
    assert values[0, [0, 2]].tolist() == [2/5, 5/20]
    crosscheck, hits = recount({row.key: rank}, [(row.key, set(row.herbs))], {VOCAB[0]})
    assert observed == pytest.approx(crosscheck)
    assert hits.tolist() == [[2, 5]]


def test_activated_and_forced_edits_are_distinct():
    active = np.array([True, True, False])
    counts = {"first": np.array([[1, 2], [1, 3], [2, 5]]), "always": np.array([[2, 2], [0, 4], [0, 4]]),
              "agent": np.array([[2, 2], [0, 4], [2, 5]])}
    result = switching(counts, active)
    assert result["5"]["inside"]["added_hits"] == result["5"]["inside"]["lost_hits"] == 1
    assert result["5"]["outside"]["net_hits"] == -2
    assert result["20"]["inside"]["net_hits"] == 1
    with pytest.raises(ValueError):
        switching(counts, ~active)


def test_query_masks_and_stage_ablation_use_same_inputs(tmp_path):
    _, rows, _, env = data(tmp_path)
    env["head"] = np.arange(len(rows)) % 5
    env["draft"] = np.random.default_rng(17).normal(0, .1, size=env["x"].shape)
    env["invalid"] = np.arange(len(rows)) == 0
    first = {"key": "x", "card": card(), "stage": 1, "rate": 1.}
    last = {"key": "y", "card": dict(card("head_low"), front=[.7, .1, 1.8, .1]), "stage": 3, "rate": .5}
    entry = {"shown": [first, last], "masked": [], "first_proposal": first["card"], "probe_best": "mix"}
    output = dict(predictions(env, entry, [r.key for r in rows]))
    assert np.array_equal(output["first"], output["second"])
    assert np.array_equal(output["masked"], output["uniform"])
    mask = ops.scope(env, "head_low")
    assert np.array_equal(output["agent"][~mask], output["first"][~mask])
    assert np.array_equal(output["agent"][mask], output["always"][mask])
    original = transfer_scale(env, output["uniform"])
    revised = transfer_scale(env, output["agent"])
    np.testing.assert_array_equal(np.sort(original), np.sort(revised))
    np.testing.assert_array_equal(np.argsort(-revised)[:, :20], output["agent"])
    ranks = {k: ids_to_names(rows, values, env["invalid"]) for k, values in output.items()}
    values = {k: row_scores(rows, v, set()) for k, v in ranks.items()}
    assert not values["agent"][0].any()
    check = local_effect(rows, ranks, [mask], values)
    assert check["changed_outside"] == 0
    assert check["agent"]["outside"]["delta_hits"] == [0, 0]
    ranks["agent"][rows[3].key] = []
    with pytest.raises(ValueError, match="inactive"):
        local_effect(rows, ranks, [mask], values)


def test_reject_retroactive_promotion(tmp_path):
    _, rows, _, env = data(tmp_path)
    state = study.run(rows, env, tmp_path / "test", Client())
    assert decision(state, False) == state["adopted"]
    state["history"][2]["adopt"] = "unknown"
    with pytest.raises(ValueError, match="promotion"):
        decision(state, False)
