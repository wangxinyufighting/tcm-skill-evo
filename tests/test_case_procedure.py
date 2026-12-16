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

from audit_procedure import retention
from bench_procedure import check
from repeat_cases import evidence
from test_case_readings import Checked
from test_case_repeat import example_bank
from test_case_scoped import data

from tcm_evo.caseskills import moments, motifs
from tcm_evo.caseskills import procedure_memory as mem
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Clerk:
    def __init__(self, domain, fail=False):
        self.calls = []
        self.fail = fail
        self.a, self.b = ("mask", "reset") if domain == "repeat" else ("cross_1", "long3_1")
        self.band = mem.DOMAINS[domain].BANDS[0]

    def chat_json(self, messages, **kwargs):
        self.calls.append(messages)
        if self.fail and len(self.calls) == 2:
            raise LLMTransportError("disconnect")
        return JSONResult({"skills": [mem.default(self.a), dict(mem.default(self.b), exceptions={self.band: self.a})]})


@pytest.mark.parametrize("domain", ["read", "repeat"])
def test_named_skill_stream_and_resume(tmp_path, domain):
    special = domain == "repeat"
    if special:
        past, rows, raw = example_bank()

        def make(group, source=past):
            return evidence(source, group, raw)
    else:
        past, rows, signals, _ = data(tmp_path)

        def make(group, source=past):
            bank = motifs.compile_bank(source, group, signals, None)
            return dict(bank, **moments.compile_moments(source, group, bank["id"]))

    batches = schedule(rows, 6 if special else 8)
    paths = {j: tmp_path / "full/rollouts" / f"{i:02d}.json" for i, ids in enumerate(batches) for j in ids}
    guarded = [Checked(r, paths[i]) for i, r in enumerate(rows)]
    bank = make(guarded)
    client = Clerk(domain)
    full = mem.run(guarded, bank, tmp_path / "full", client, domain=domain)
    assert check(full, domain, "shown")["decisions"] == full["decisions"]
    assert len(retention(full, domain, True)) == len(client.calls)
    changed = rows.copy()
    for i in batches[2]:
        changed[i] = replace(rows[i], target="1 4 9 13")
    counterfactual = Clerk(domain)
    mem.run(changed, make(changed), tmp_path / "changed", counterfactual, domain=domain)
    assert counterfactual.calls[0] == client.calls[0]
    for i in range(3):
        name = f"rollouts/{i:02d}.json"
        assert (tmp_path / "changed" / name).read_bytes() == (tmp_path / "full" / name).read_bytes()
    with pytest.raises(LLMTransportError):
        mem.run(rows, bank, tmp_path / "retry", Clerk(domain, True), domain=domain)
    assert len(read_json(tmp_path / "retry/state.json")["history"]) == 2
    retry = Clerk(domain)
    assert mem.run(rows, bank, tmp_path / "retry", retry, domain=domain) == full
    assert retry.calls == client.calls[1:]
    assert (tmp_path / "retry/state.json").read_bytes() == (tmp_path / "full/state.json").read_bytes()
    hidden = Clerk(domain)
    mem.run(rows, bank, tmp_path / "blind", hidden, domain=domain, mode="hidden")
    for event in hidden.calls:
        assert set(json.loads(event[-1]["content"])) == {"任务", "情形", "可选操作", "轮次", "以往自行提出", "说明"}
    with pytest.raises(ValueError):
        mem.run([replace(rows[0], split="test"), *rows[1:]], bank, tmp_path / "bad", Clerk(domain), domain=domain)
    for wrong in ([rows[0], *past[1:]], [replace(past[0], split="valid"), *past[1:]]):
        with pytest.raises(ValueError):
            make(rows, wrong)


def test_references_are_local_bounded_and_deduplicated():
    card = dict(mem.default("mask"), exceptions={"few": "reset"})
    dirty = [mem.default("target"), dict(card, exceptions={"bad": "reset"}), card]
    assert mem.parse(JSONResult({"skills": dirty}), "repeat", 2) == {"r2_1": card}
    assert not mem.parse(JSONResult({"skills": [mem.default("pilot")]}), "read", 1)
    assert mem.parse(JSONResult({"skills": [card, card]}), "repeat", 1) == {"r1_1": card}
    masks = {k: np.arange(3) == i for i, k in enumerate(("one", "few", "many"))}
    output = {"mask": np.ones((3, 20), int), "reset": np.zeros((3, 20), int)}
    assert mem.execute(output, masks, card)[:, 0].tolist() == [1, 0, 1]
    assert output["mask"].all()
