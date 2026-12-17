"""Synthetic fixtures only. No access to patient records, network or a model key."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from tcm_evo.caseskills import outpatient as o
from tcm_evo.caseskills import outpatient_errors as err
from tcm_evo.caseskills import outpatient_memory as mem
from tcm_evo.caseskills import outpatient_rules as rules
from tcm_evo.caseskills import outpatient_stream as stream
from tcm_evo.io import digest
from tcm_evo.llm.client import JSONResult, LLMTransportError


def example(i):
    return {"rid": i, "pid": f"owner{i}", "cc": f"INPUT{i}", "hpi": f"PRIVATE{i}", "wm_dx": ["class"],
            "prev_rx": ["excluded"], "tcm_dx": "excluded", "rx": [f"label{i % 5}"]}


def visit(i, split="train"):
    return o.Visit.project(example(i), split)


def signals(rows, i):
    table = {k: np.zeros((len(rows), 462), np.float32) for k in rules.TOOLS}
    table["history"][:, :5] = 1.
    table["context"][:, 5:10] = 1.
    for k in ("length", "similarity", "echo", "concentration", "context_size"):
        table[k] = np.zeros((len(rows), 1))
    return table, digest([i, o.plan(rows)])


class Model:
    def __init__(self, fail=None):
        self.prompts = []
        self.fail = fail

    def chat_json(self, messages, **kwargs):
        self.prompts.append(json.dumps(messages, ensure_ascii=False).encode())
        if self.fail == len(self.prompts):
            raise LLMTransportError("offline failure")
        return JSONResult({"skills": [rules.card("history")]}, ok=True, raw="")


@pytest.fixture
def fake(monkeypatch):
    raw = [example(i) for i in range(8)]
    monkeypatch.setattr(o, "vocabulary", lambda: tuple(f"label{i}" for i in range(462)))
    monkeypatch.setattr(o, "readfile", lambda name: "\n".join(json.dumps(v) for v in raw))
    return raw


def test_visit_split_and_self_retrieval():
    row = visit(0)
    for query in (row, replace(row, cid=1), replace(row, patient="other")):
        with pytest.raises(ValueError):
            mem.read([row], np.ones((1, 462)), [query])
    for split in ("test", "val"):
        with pytest.raises(ValueError):
            err.correction([visit(1, split)], np.ones((1, 462)), [row], 462)
        with pytest.raises(ValueError):
            o.schedule([row, visit(1, split)], 1, 1)
    rows = [replace(visit(i), patient=str(i//3)) for i in range(33)]
    head, batches = o.schedule(rows, 7, 8)
    assert len(head) == 9
    for batch in batches:
        o.patient_check(head, batch)
        head.extend(batch)


def test_seal_and_counterfactual(tmp_path, fake, monkeypatch):
    # Block the reference reader until all projected rows and policies have been committed.
    windows = [[visit(i)] for i in range(8)]
    real = o.reveal
    events = []

    def guarded(folder, rows, stamp):
        assert (folder / "predictions.npz").exists() and (folder / "receipt.json").exists()
        assert set(o.opened(folder, rows, stamp)) >= {"g0_1", "context", "error_history"}
        events.append(rows[0].cid)
        return real(folder, rows, stamp)

    monkeypatch.setattr(o, "reveal", guarded)
    a, b = Model(), Model()
    before = stream.run(windows, signals, tmp_path / "a", a, "shown")
    fake[4].update(rx=["label8"], prev_rx=["noise"], tcm_dx="noise")
    other = [[o.Visit.project(row, "train")] for row in fake]
    assert windows == other and not hasattr(other[4][0], "rx") and not hasattr(other[4][0], "herbs")
    after = stream.run(other, signals, tmp_path / "b", b, "shown")
    assert events == list(range(8))*2
    assert a.prompts[:3] == b.prompts[:3] and a.prompts[3] != b.prompts[3]
    assert before["history"][4]["answers"] != after["history"][4]["answers"]
    for index in range(5):
        assert before["history"][index]["receipt"] == after["history"][index]["receipt"]
        left, right = [tmp_path / k / f"windows/{index}/predictions.npz" for k in "ab"]
        with np.load(left) as ldata, np.load(right) as rdata:
            assert all(ldata[k].tobytes() == rdata[k].tobytes() for k in ldata)
    prompt = b"".join(a.prompts)
    assert all(k not in prompt for k in (b"owner", b"INPUT", b"PRIVATE", b"label", b"excluded"))
    path = tmp_path / "a/windows/0"
    np.savez(path / "predictions.npz", broken=np.zeros(5))
    with pytest.raises(ValueError, match="changed predictions"):
        real(path, windows[0], before["history"][0]["receipt"])


def test_resume_preserves_prompts_and_policy(tmp_path, fake):
    rows = [[visit(i)] for i in range(8)]
    ref, failed, retry = Model(), Model(3), Model()
    expected = stream.run(rows, signals, tmp_path / "full", ref, "shown")
    path = tmp_path / "paused"
    with pytest.raises(LLMTransportError):
        stream.run(rows, signals, path, failed, "shown")
    assert len(o.read_json(path / "state.json")["history"]) == 4
    assert not (path / "windows/4").exists()
    actual = stream.run(rows, signals, path, retry, "shown")
    assert actual == expected
    assert failed.prompts[:2]+retry.prompts == ref.prompts
    assert (path / "state.json").read_bytes() == (tmp_path / "full/state.json").read_bytes()
    assert [x["active"] for x in actual["history"][:3]] == ["context", "context", "g0_1"]


def test_private_groups_and_admission():
    rows = [visit(i) for i in range(102)]
    table, _ = signals(rows, 1)
    table["length"][100:] = 60
    y = table["history"].astype(bool)
    ranks = {k: mem.top(table[k]) for k in ("history", "context")}
    result = rules.evaluate(rows, y, ranks, table)
    assert result["history"]["groups"]["short"] == 500 and "long" not in result["history"]["groups"]
    row = {"results": result, "private": "secret"}
    assert set(rules.packet("hidden", [row], [], [])) == {"轮次", "旧提案"}
    msg = rules.packet("shown", [row], [], [])
    assert set(msg) == {"轮次", "旧提案", "累计", "分组", "采用"} and "secret" not in str(msg)
    assert rules.approve([row], ["history"])["selected"] == "context"
    assert rules.approve([row, row], ["history"])["selected"] == "history"
    result["history"]["wide"] = -1
    assert rules.approve([row, row], ["history"])["selected"] == "context"


def test_reader_and_rank_counterfactual():
    rows = [visit(i) for i in range(8)]
    y = np.eye(8, 462, dtype=bool)
    query = example(8)
    initial = [o.Visit.project(query, "val")]
    query["rx"] = ["other"]
    changed = [o.Visit.project(query, "val")]
    a, b = [mem.read(rows, y, q) for q in (initial, changed)]
    assert all(v.tobytes() == b[k].tobytes() for k, v in a.items())
    assert np.isfinite(a["balanced"]).all()
    assert mem.top(a["history"]).shape == (1, 20)
    from eval_outpatient import recount
    scores, _, _ = recount(y, {"agent": mem.top(y.astype(float)), "B1": mem.top(y.astype(float))[:, :15]})
    assert scores["agent"]["5"]["p"] == .2 and scores["agent"]["15"] == scores["B1"]["15"]
