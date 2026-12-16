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

from bench_interventions import diagnoses
from bench_motifs import check
from eval_motifs import edit_effect, pool_audit
from motif_cases import split_by_text
from test_case_readings import Checked
from test_case_scoped import data, examples

from tcm_evo.caseskills import interventions, motifs, slot_edits
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.data.dataset import text_key
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Voice:
    def __init__(self, error=False):
        self.events = []
        self.error = error

    def chat_json(self, messages, **kwargs):
        self.events.append(messages)
        if self.error and len(self.events) == 2:
            raise LLMTransportError("disconnected")
        return JSONResult({"skills": [slot_edits.single("link"), slot_edits.single("shape", .7)]})


def test_motif_cues_and_split():
    assert motifs.cues("头疼，腹痛。", "edge") == {"^头", "疼$", "^腹", "痛$", "@头疼"}
    assert "疼腹" in motifs.cues("头疼，腹痛。", "seam")
    assert "头痛" in motifs.cues("头疼，心腹痛。", "link")
    assert not motifs.cues("头疼，腹痛。", "link")
    with pytest.raises(ValueError):
        motifs.cues("头疼", "drug")
    sample = examples(200)
    extra = [replace(r, text=r.text+" ，", cid=r.cid+"b") for r in sample]
    split = split_by_text(sample+extra)
    a, b = [{text_key(c.text) for c in split[name]} for name in ("train", "test")]
    assert a and b and not a & b


def test_motif_blindness_and_isolation(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    grouped = schedule(rows, 8)
    out = tmp_path / "training"
    path = {j: out / "rollouts" / f"{i:02d}.json" for i, ids in enumerate(grouped) for j in ids}
    guarded = [Checked(r, path[i]) for i, r in enumerate(rows)]
    bank = motifs.cached(tmp_path / "signals", past, guarded, signals, None)
    voice = Voice()
    state = slot_edits.run(guarded, bank, out, voice)
    assert len(voice.events) == len(state["decisions"]) == 3
    altered = list(rows)
    for j in grouped[2]:
        altered[j] = replace(rows[j], target="0 1 2 3 4 5 21 22 25")
    bank2 = motifs.cached(tmp_path / "signals", past, altered, signals, None)
    second = Voice()
    slot_edits.run(altered, bank2, tmp_path / "other", second)
    assert second.events[0] == voice.events[0]
    for i in range(3):
        rel = f"rollouts/{i:02d}.json"
        assert (out / rel).read_bytes() == (tmp_path / "other" / rel).read_bytes()
    with pytest.raises(ValueError, match="labels"):
        slot_edits.run(altered, bank, out, Voice())
    for invalid in ([replace(past[0], split="valid"), *past[1:]], [rows[0], *past[1:]]):
        with pytest.raises(ValueError):
            motifs.compile_bank(invalid, rows, signals, None)
    with pytest.raises(ValueError):
        slot_edits.run([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "bad", Voice())


def test_slot_resume_and_replay_isolation(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    bank = motifs.compile_bank(past, rows, signals, None)
    complete = slot_edits.run(rows, bank, tmp_path / "full", Voice())
    assert check(complete, False) == complete["decisions"]
    broken = tmp_path / "broken"
    with pytest.raises(LLMTransportError):
        slot_edits.run(rows, bank, broken, Voice(True))
    assert len(read_json(broken / "state.json")["history"]) == 2
    assert read_json(broken / "rollouts/02.json")["rankings"]
    assert slot_edits.run(rows, bank, broken, Voice()) == complete
    assert (tmp_path / "full/state.json").read_bytes() == (broken / "state.json").read_bytes()
    masked = Voice()
    slot_edits.run(rows, bank, tmp_path / "mask", masked, hidden=True)
    for messages in masked.events:
        prompt = json.loads(messages[-1]["content"])
        assert set(prompt) == {"轮次", "工具单位", "可选条件", "此前自行提出", "说明"}


def test_two_independent_decisions_use_joint_outcome():
    candidates = {"a": slot_edits.single("shape"), "b": slot_edits.single("seam")}
    trial = {"totals": {"_/_": [5, 10], "a/_": [8, 9], "b/_": [4, 14], "a/a": [8, 11], "a/b": [8, 13]}}
    selection = slot_edits.choose([trial, trial], candidates, 1)
    assert selection["selected"] == {"front": "a", "back": "b"}
    assert selection["evidence"]["back"]["b"] == [4, 4]
    with pytest.raises(ValueError):
        slot_edits.choose([trial], candidates, 1)


def test_per_item_scope_and_rank_integrity(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    bank = motifs.compile_bank(past, rows, signals, None)
    card = dict(slot_edits.single("edge"), when="push")
    assert (slot_edits.shift(bank, card) >= 0).all()
    noisy = [dict(card, front=float("nan")), dict(card, view="target"), card, card]
    candidate = slot_edits.parse(JSONResult({"skills": noisy}), 1)
    assert candidate == {"p1_1": card}
    reordered = json.loads(json.dumps(noisy, sort_keys=True))
    assert json.dumps(slot_edits.parse(JSONResult({"skills": reordered}), 1)) == json.dumps(candidate)
    bank["invalid"][0] = True
    orders = slot_edits.trials(bank, [], candidate)
    assert all((x[0] == -1).all() for x in orders.values())
    assert all(len(set(r)) == 20 for x in orders.values() for r in x[1:])
    assert np.array_equal(orders["_/p1_1"][:, :5], orders["base"][:, :5])
    assert np.array_equal(orders["p1_1/p1_1"],
                          slot_edits.rank(bank, [{"rules": {"front": card, "back": card}}]))


def test_candidate_ceiling_and_displacements():
    rows = examples(1)
    vocab = rows[0].vocabulary
    old = {r.key: list(vocab[:20]) for r in rows}
    new = {r.key: list(vocab[10:]) for r in rows}
    effects = edit_effect(rows, old, new)
    assert effects["5"]["added"] == 2 and effects["5"]["removed"] == 4
    assert effects["20"]["added"] == 2 and effects["20"]["net"] == -2
    pool = np.tile(np.arange(30), (2, 1))
    stats = pool_audit(rows, [], pool, old)
    assert stats["oracle_precision"] == {"5": 1., "20": .3}
    pool[0, 0] = 1
    with pytest.raises(ValueError):
        pool_audit(rows, [], pool, new)


def test_contrast_replay_guards_and_full_intervention_accounting(tmp_path):
    past, rows, signals, _ = data(tmp_path)
    groups = schedule(rows, 8)
    out = tmp_path / "conditional"
    paths = {j: out / "rollouts" / f"{i:02d}.json" for i, ids in enumerate(groups) for j in ids}
    guarded = [Checked(r, paths[j]) for j, r in enumerate(rows)]
    bank = motifs.compile_bank(past, guarded, signals, None)
    bank["edge"] = np.random.default_rng(117).normal(0, .1, bank["score"].shape)
    primary = Voice()
    state = interventions.run(guarded, bank, out, primary)
    assert check(state, False) == state["decisions"]
    diag = diagnoses({"synthetic": state})
    assert diag["initial"]["5"]["n"] == 24 and diag["all"]["20"]["n"] == 72
    for step, entry in zip(slot_edits.ASK, primary.events, strict=True):
        assert interventions.evidence(json.loads(entry[-1]["content"])) == state["history"][step]["comparison"]["execution"]
    for i in slot_edits.ASK:
        h = state["history"][i]
        assert len(h["comparison"]["execution"]) == 6
        for view, budgets in h["comparison"]["execution"].items():
            for k, key in enumerate(("5", "20")):
                assert budgets[key]["all"] == h["comparison"]["accounting"][view][key]["all"]
                for role in interventions.ROLES:
                    assert budgets[key][role] == h["totals"][view+"/"+role][k] - h["totals"]["_/_"][k]
    reset = tmp_path / "reset"
    with pytest.raises(LLMTransportError):
        interventions.run(rows, bank, reset, Voice(True))
    assert len(read_json(reset / "state.json")["history"]) == 2
    assert interventions.run(rows, bank, reset, Voice()) == state
    assert (reset / "state.json").read_bytes() == (out / "state.json").read_bytes()
    other = list(rows)
    for j in groups[2]:
        other[j] = replace(rows[j], target="0 2 5 6 10 14 21")
    second = Voice()
    interventions.run(other, bank, tmp_path / "altered", second)
    assert primary.events[0] == second.events[0]
    for i in range(3):
        part = f"rollouts/{i:02d}.json"
        assert (out / part).read_bytes() == (tmp_path / "altered" / part).read_bytes()
    with pytest.raises(ValueError):
        interventions.run([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "bad", Voice())


def test_condition_must_charge_for_displaced_hits_in_another_class():
    before = np.asarray([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
    after = np.asarray([[0, 1, 2, 3, 5], [0, 1, 2, 3, 5]])
    assert interventions.count([{5}, {4}], before, after, 5) == [1, 1, 0]
