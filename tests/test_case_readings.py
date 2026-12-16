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

from bench_readings import ranks
from diagnose_updates import ambiguity, slot_changes, transitions
from mlknn_reference import closest, fit, posterior, predict

from tcm_evo.caseskills import consensus, reading_stream, readings, recipes, transfer
from tcm_evo.caseskills.benchmark import Record
from tcm_evo.caseskills.unmapped import prepare, unmapped
from tcm_evo.io import digest, read_json, save_json
from tcm_evo.llm.client import JSONResult, LLMTransportError

VOCAB = tuple("甲乙丙丁戊己庚辛壬癸子丑")
BRANCH = {"source": "Q", "gain": 1., "power": .2, "smooth": .04, "linear": .08, "reciprocal": .06}
RULE = {"brief": BRANCH, "rich": BRANCH, "cut": 16}


def dataset():
    train = [Record(f"a{i}", "train", (f"证{i%6}",), f"{i%8} 9", VOCAB,
                    ("腹痛咳喘" if i%2 else "风急不安")+str(i)) for i in range(24)]
    later = [replace(c, cid=f"b{i}", text=c.text+"以夜为甚") for i, c in enumerate(train)]
    return train, later


class Checked:
    def __init__(self, case, path, arm="rankings"):
        self.case, self.path, self.arm = case, path, arm

    def __getattr__(self, name):
        if name in ("herbs", "target"):
            obj = read_json(self.path)
            assert self.case.cid in [c["cid"] for c in obj["plan"]]
            assert obj[self.arm]
        return getattr(self.case, name)


class Client:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def chat_json(self, messages, **kw):
        self.calls.append(messages)
        info = json.loads(messages[1]["content"])
        n = info.get("轮次", info.get("本轮"))
        if self.fail and n == 2:
            raise LLMTransportError("simulated transport failure")
        if kw["task"] == "reading":
            skill = dict(recipes.fixed({"original_gap": n, "original_span": 1}), lesson="test")
        else:
            skill = dict(consensus.PROBES["weak"], amount=n/4, lesson="test")
        return JSONResult({"skills": [skill, skill]})


def prepare_env(base, future, parent):
    files = readings.compile_books(parent, base, [], future)
    drafts = {c.key: [VOCAB[1], VOCAB[7]] for c in future}
    return reading_stream.environment(files, base, future, drafts, RULE, "original", slice(None))


def guards(later, where):
    folds = reading_stream.schedule(later)
    dest = {idx: where / "rollouts" / f"{i:02d}.json" for i, fold in enumerate(folds) for idx in fold}
    return [Checked(c, dest[j]) for j, c in enumerate(later)]


def test_raw_indication_partition_is_blind_and_deduplicated(tmp_path):
    (tmp_path / "herb_mapping.txt").write_text("甲 0\n乙 1\n", encoding="utf8")
    (tmp_path / "symptom_contains.txt").write_text("咳喘\n", encoding="utf8")
    raw = ["咳喘\t甲", "咳，喘\t乙", "甲证。\t乙", "甲证\t乙", "甲证\t甲", "热\t丙"]
    raw.extend(f"病案{i}\t乙" for i in range(80))
    (tmp_path / "prescriptions.txt").write_text("\n".join(raw), encoding="utf8")
    audit = prepare(tmp_path, tmp_path, tmp_path)
    assert audit["excluded"] == {"recognized": 1, "overlap": 1, "duplicate": 1, "unscorable": 1}
    train, test = [unmapped(tmp_path, ("甲", "乙"), s) for s in ("train", "test")]
    assert len(train)+len(test) == 82 and test
    assert not {r.group for r in train} & {r.group for r in test}
    (tmp_path / "test_labels.txt").unlink()
    blind = unmapped(tmp_path, ("甲", "乙"), "test", blind=True)
    assert all(not row.cues and not row.target for row in blind)
    assert transfer.plan(blind) == transfer.plan(test)


def test_auxiliary_rollout_and_prefix_integrity(tmp_path):
    past, rows = dataset()
    blind = [Checked(c, tmp_path / "raw_plan.json", "predictions") for c in rows]
    result = transfer.initialize(past, blind, RULE, tmp_path)
    assert transfer.initialize(past, rows, RULE, tmp_path) == result
    altered = [replace(r, target="1 2") for r in rows]
    transfer.initialize(past, altered, RULE, tmp_path / "different")
    assert (tmp_path / "raw_plan.json").read_bytes() == (tmp_path / "different/raw_plan.json").read_bytes()
    with pytest.raises(ValueError, match="label"):
        transfer.initialize(past, altered, RULE, tmp_path)
    with pytest.raises(ValueError, match="duplicate normalized"):
        transfer.warm_scores(past, [replace(past[0], cid="fresh")], RULE)
    with pytest.raises(ValueError, match="must be train"):
        transfer.initialize(past, [replace(rows[0], split="test")], RULE, tmp_path)


def test_views_pair_counts_and_no_self(tmp_path):
    past, rows = dataset()
    assert "咳喘" in readings.cues("咳而微喘", "gap")
    assert "咳喘" not in readings.cues("咳而更微喘", "gap")
    assert {"0咳", "1咳"} <= set(readings.cues("咳喘干咳", "half"))
    env = prepare_env(past, rows, tmp_path)
    assert np.allclose(env["start"]-.08*env["linear"]-.06*env["reciprocal"],
                       transfer.warm_scores(past, rows, RULE), atol=1e-6)
    assert np.all(env["support"] == 4)
    for mode in readings.MODES:
        with pytest.raises(ValueError, match="self exposure"):
            readings.read(past, past[:1], mode)
        with pytest.raises(ValueError, match="training"):
            readings.read([replace(past[0], split="test")], rows, mode)
    with pytest.raises(ValueError, match="self exposure"):
        readings.associations(past, past[:1], env["start"][:1])
    with pytest.raises(ValueError, match="training"):
        readings.associations([replace(past[0], split="valid")], rows, env["start"])
    with pytest.raises(ValueError, match="changed evidence"):
        readings.prepare(tmp_path, "original", past, list(reversed(rows)), "span")


def test_schedule_isolates_both_normalized_texts_and_symptom_groups():
    _, rows = dataset()
    rows.append(replace(rows[0], cid="more", cues=("new",), text=rows[0].text+"！"))
    batches = reading_stream.schedule(rows)
    order = {j: k for k, part in enumerate(batches) for j in part}
    assert len(order) == len(rows)
    assert order[0] == order[6] == order[len(rows)-1]


@pytest.mark.parametrize("joint", [False, True])
def test_forecast_before_reveal_resume_and_tamper(tmp_path, joint):
    past, rows = dataset()
    env = prepare_env(past, rows, tmp_path / "cache")
    source = tmp_path / "prior"
    if joint:
        reading_stream.run(rows, env, RULE, "original", source, Client())

    def invoke(out, client, stop=None):
        checked = guards(rows, out)
        if joint:
            return consensus.run(past, checked, env, source, out, client, stop=stop)
        return reading_stream.run(checked, env, RULE, "original", out, client, stop=stop)

    whole, resume = tmp_path / "whole", tmp_path / "resume"
    uninterrupted = invoke(whole, Client())
    with pytest.raises(LLMTransportError):
        invoke(resume, Client(fail=True))
    assert len(read_json(resume / "state.json")["history"]) == 1
    assert (resume / "rollouts/01.json").exists()
    invoke(resume, Client(), 4)
    assert invoke(resume, Client()) == uninterrupted
    for file in whole.rglob("*.json"):
        assert file.read_bytes() == (resume / file.relative_to(whole)).read_bytes()
    file = resume / "rollouts/00.json"
    save_json(file, {})
    with pytest.raises(ValueError, match="changed"):
        invoke(resume, Client())


@pytest.mark.parametrize("joint", [False, True])
def test_counterfactual_all_predictions_and_messages_before_last_reveal(tmp_path, joint):
    past, rows = dataset()
    last = reading_stream.schedule(rows)[-1]
    mutated = [replace(c, target="2 6") if i in last else c for i, c in enumerate(rows)]
    logs = []
    for name, future in (("a", rows), ("b", mutated)):
        folder = tmp_path / name
        env = prepare_env(past, future, folder / "cache")
        first, second = Client(), Client()
        reading_stream.run(future, env, RULE, "original", folder / "orig", first)
        if joint:
            consensus.run(past, future, env, folder / "orig", folder / "joint", second)
        logs.append([first.calls, second.calls])
    sub = "joint" if joint else "orig"
    for i in range(6):
        path = f"{sub}/rollouts/{i:02d}.json"
        assert (tmp_path / "a" / path).read_bytes() == (tmp_path / "b" / path).read_bytes()
    assert logs[0] == logs[1]
    assert read_json(tmp_path / "a" / sub / "state.json") != read_json(tmp_path / "b" / sub / "state.json")


def test_scope_limits_and_approval():
    card = dict(recipes.fixed({"original_span": 4, "original_gap": 2}), lesson="ok")
    valid = recipes.parse_skill(card, "original")
    assert valid["read"] == {"original_span": 2, "original_gap": 1}
    bad = [dict(card, read={"outside_span": 1}), dict(card, read={"original_gap": True}),
           dict(card, first=float("nan")), dict(card, read={}), dict(card, cut=3)]
    assert not recipes.parse(JSONResult({"skills": bad[:3]}), "original", set())
    assert not recipes.parse(JSONResult({"skills": bad[3:]}), "original", set())
    assert not consensus.proposals(JSONResult({"skills": [dict(consensus.PROBES["weak"], lesson="?", margin=-1)]}), set())
    trial = {"n": 100, "totals": {"start": [30, 50, 40], "v01": [32, 50, 39], "v02": [31, 50, 39]}}
    assert reading_stream.promote([trial], "start", "original") == "start"
    assert reading_stream.promote([trial]*2, "v02", "original") == "v01"
    # Can beat the current reader and still lose to the frozen version.
    trial["totals"]["start"][0] = 33
    assert reading_stream.promote([trial]*2, "v02", "original") == "v02"
    trial = {"n": 100, "totals": {"reader": [30, 50, 40], "g01": [26, 50, 55]}}
    assert consensus.choose([trial]*2, "reader") == "reader"
    trial["totals"]["g01"][0] = 27
    assert consensus.choose([trial]*2, "reader") == "g01"


def test_margin_and_invalid_draft():
    s = np.array([[.5, .43, .25], [.5, .43, .25], [.5, .43, .25]], np.float32)
    weight = np.array([[0., .4, 1.]]*3, np.float32)
    evidence = {"support": np.array([[100], [1], [100]]), "average": weight, "conditioned": weight}
    rule = dict(consensus.PROBES["average"], minimum=5, margin=.1)
    assert consensus.order(s, evidence, rule, [False, False, True]) == [[1, 0, 2], [0, 1, 2], []]


def test_masked_no_outcome_in_messages_and_frozen_ablations(tmp_path):
    past, rows = dataset()
    env = prepare_env(past, rows, tmp_path / "cache")
    client = Client()
    state = reading_stream.run(rows, env, RULE, "original", tmp_path / "blind", client, masked=True)
    for call in client.calls:
        packet = json.loads(call[1]["content"])
        assert "本次部署" not in packet and "本次各程序得分依次为R5和R20和M5" not in packet
        assert not any(c.text in str(packet) for c in rows)
    trained = state["cards"]["v01"]
    programs = {"reader": trained, "start": None, "joint": None, "joint_hidden": None, "joint_first": None,
                **recipes.controls("original")}
    outputs = dict(ranks(env, past, rows, RULE, programs))
    assert digest(outputs["joint"]) == digest(outputs["reader"])
    assert len(outputs["span_only"]) == len(rows)
    with pytest.raises(ValueError, match="ineligible"):
        reading_stream.run([replace(rows[0], split="test")], env, RULE, "original", tmp_path, Client())


def test_count_posterior_and_knn_self_exclusion():
    assert closest(np.array([1., .5, .5, .5]), 0, 2).tolist() == [1, 2]
    probs = posterior(np.array([[1, 2]]), np.array([[2, 0]]))
    # P(H1) = 4/7, P(E1|H1) = 3/5, P(E1|H0) = 1/4.
    assert probs[0, 1] == pytest.approx((4*3/5) / (4*3/5 + 3/4))
    past, rows = dataset()
    model = fit(past, k=3)
    assert predict(model, rows) == predict(model, [replace(r, target="") for r in rows])
    with pytest.raises(ValueError, match="train"):
        fit([replace(past[0], split="valid")], 3)


def test_rotation_changes_cohort_order_only(tmp_path):
    past, rows = dataset()
    env = prepare_env(past, rows, tmp_path / "cache")
    a = reading_stream.run(rows, env, RULE, "original", tmp_path / "a", Client())
    b = reading_stream.run(rows, env, RULE, "original", tmp_path / "b", Client(), rotation=2)
    assert a["config"]["evidence"] == b["config"]["evidence"]
    assert a["history"][2]["reveal"] == b["history"][0]["reveal"]
    with pytest.raises(ValueError, match="changed skill"):
        reading_stream.run(rows, env, RULE, "original", tmp_path / "b", Client())
    consensus.run(past, rows, env, tmp_path / "b", tmp_path / "joint", Client())


def test_posthoc_ambiguity_bound_requires_the_same_ranking_for_the_same_input():
    a = Record("t1", "test", ("one",), "0 1 2 3 4", VOCAB, "短文")
    b = replace(a, cid="t2", target="5 6 7 8 9")
    c = replace(a, cid="t3", text="新主治", target="10")
    bound = ambiguity([a, b, c])
    assert bound["inputs"] == 2 and bound["under_five"] == 1
    assert bound["max_row_p5"] == {"individual": 11/15, "same_input": 6/15, "same_ordered_ids": 5/15}
    assert bound["max_row_p20"]["same_ordered_ids"] == 11/60
    assert "same_ordered_ids" not in ambiguity([replace(a, cues=())])["max_row_p5"]


def test_changed_slots_separate_head_loss_from_existing_candidates():
    row = Record("t1", "test", (), "0 1 5", VOCAB, "短文")
    old = {row.key: list(VOCAB)}
    new = {row.key: list("己甲丙丁戊乙")}
    changes = slot_changes([row], old, new, {VOCAB[1]})["all"]
    assert changes["changed"] == 1 and changes["worse"] == changes["better"] == 0
    assert changes["net_head"] == -1 and changes["net_tail"] == 1
    assert changes["dropped_to_6_20"] == changes["rose_from_6_20"] == 1
    assert changes["net"] == changes["net20"] == 0


def test_adoption_does_not_use_future_or_preproposal_outcomes():
    def window(a, b, who, chosen):
        totals = {"start": [a, a, 0]}
        if b is not None:
            totals["v01"] = [b, b, 0]
        return {"active": who, "selected": chosen, "totals": totals, "n": 11}

    early = window(10, None, "start", "start")
    first = window(10, 11, "start", "start")
    accept = window(10, 12, "start", "v01")
    future = window(20, 11, "v01", "v01")
    step, = transitions({"history": [early, first, accept, future]}, "unmapped")
    assert [x["window"] for x in step["paired"]] == [2, 3]
    assert step["future_delta_hits5_20"] == [[-9, -9]]
    with pytest.raises(ValueError, match="prospective"):
        transitions({"history": [early, accept, future]}, "unmapped")
