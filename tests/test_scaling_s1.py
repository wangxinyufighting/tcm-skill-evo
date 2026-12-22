"""S1 offline synthetic tests. No shared data or old runs are used."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scaling_s1_guard import AUDIT, offline

offline("test")
import pytest
import prepare_scaling_s1_zero_api as prep


def test_ptm_header_only():
    f = io.BytesIO(b'{"cid":"te1",INVALID FROZEN\n{"cid":"tr1","split":"val","desc":"x","herbs":[]}\n')
    assert list(prep.ptm_projection(f, {"te1": "test", "tr1": "val"}))[0]["cid"] == "tr1"
    with pytest.raises(ValueError):
        list(prep.ptm_projection(io.BytesIO(b'{"cid":"other",bad'), {"te1": "test"}))


def test_arrow_whitelist():
    import pyarrow as pa
    m = {"gc_train_00000": "test", "gc_train_00001": "val"}
    records = [{"data_source": "doc_" + skill, "extra_info": {"index": str(i)},
                "ability": skill, "prompt": [{"role": "system", "content": "ignore"},
                                             {"role": "user", "content": "case" + str(i)}],
                "reward_model": {"ground_truth": "allowed" if i else "FORBIDDEN"}}
               for i in range(2) for skill in prep.TASKS]
    keys = {}
    out = list(prep.project(pa.RecordBatch.from_pylist(records), "train", 0, m, keys, {}))
    assert len(out) == 1 and out[0][2] == "case1" and out[0][3] == ["allowed"]*5
    assert len(keys) == 2 and all(len(x) == 64 for x in keys["gc_train_00000"])
    records[-1]["ability"] = "wrong"
    with pytest.raises(ValueError):
        list(prep.project(pa.RecordBatch.from_pylist(records), "train", 0, m, {}, {}))


def test_overlap_and_nested_fail_closed():
    keys = {"a": ("P", "q", "R"), "b": ("Z", "q", "X"), "c": ("Y", "w", "X")}
    assert set(prep.patient_groups(keys).values()) == {"pg_a"}
    r = dict(case_id="c", split="train", text_key="t", patient_group_id="g")
    for j in range(3):
        f = [set(), set(), set()]
        f[j].add(prep.sha(r[prep.KEYS[j]]))
        with pytest.raises(ValueError):
            prep.isolation([r], f)
    with pytest.raises(ValueError):
        prep.check_schema({"herbs": [{"syndrome": "nested"}]}, {"herbs"})


def test_offline_gate():
    import socket
    before = AUDIT["blocked_network_attempts"]
    with pytest.raises(PermissionError):
        socket.socket()
    assert AUDIT["blocked_network_attempts"] > before
    assert AUDIT["network_calls"] == AUDIT["api_calls"] == 0


from archskill_scaling import Node, Online, Policy, ROUTERS, retrieve, text_index


def evolve():
    p = Policy(backbone=2, overload=12, min_child=2, split_below=.95, split_interval=4,
               tau_assign=.25, tau_new=.2, tau_drift=.9, refresh_wait=1)
    state = Online(4, 1, p)
    audit = []
    for i, herbs in enumerate([["a", "b", "c"]]*4 + [["a", "c", "d"]]*8 + [["z", "x"]]*4):
        state.observe("earlier" if i < 12 else "new disease", herbs)
        if i >= 3:
            audit.append(state.audit())
    return state, audit


def test_evolution():
    state, audit = evolve()
    other, audit2 = evolve()
    assert state.events == other.events and audit == audit2
    assert [e["op"] for e in state.events] == ["refine", "split", "add"]
    assert state.events[-1]["members"] == [12, 13, 14, 15]
    assert audit[-1]["including_init"] == 5 and audit[-1]["cumulative"]["split_llm_trigger"] == 2
    for old, curr in zip(audit, audit[1:]):
        for k in curr["stage"]:
            assert curr["cumulative"][k]-old["cumulative"][k] == curr["stage"][k] >= 0
    with pytest.raises(ValueError):
        state.observe("held out", ["x"], split="val")


def test_no_add_without_support_or_cohesion():
    state = Online(3, 1)
    for i in range(3):
        state.observe("initial", ["common"])
    for h in "abcde":
        state.observe("different", [h])
    assert state.audit()["pool"] == 5 and not state.events


def test_large_c_label_blind():
    state = Online(500, 500)
    for i in range(500):
        state.observe(f"病类{i}", [f"h{i}"])
    val = [{"text": f"病类{i}", "herbs": ["A"], "id": i} for i in range(8)]
    def route():
        return Node(state, [r["text"] for r in val]).arch()["routers"]
    a = route()
    for v in val:
        v.update(herbs=["Y"], id=33, syndrome=["Z"])
    b = route()
    assert set(a) == set(ROUTERS)
    for key in a:
        assert a[key]["indices"] == b[key]["indices"] and a[key]["pred"] == b[key]["pred"]
    with pytest.raises(TypeError):
        Node(state, val)
    tm, tq = text_index(["aa", "bb"], ["aa", "bb"])
    assert retrieve(tq, None, ROUTERS[1], tq, tm)[0][:, 0].tolist() == [0, 1]



def test_counterfactual_replay_and_incremental_counts():
    from copy import deepcopy
    state = Online(5, 2)
    for i in range(7):
        state.observe("initial"+str(i), ["q", str(i % 2)])
    state.audit()
    resumed = deepcopy(state)
    for stream in (state, resumed):
        for i in range(21):
            stream.observe("additional"+str(i), ["x", "z"] if i % 2 else ["r", "q"])
    assert state.events == resumed.events
    assert state.audit() == resumed.audit()
    assert len(state.cards) == len(resumed.cards)
    for c, d in zip(state.cards, resumed.cards):
        assert vars(c) == vars(d)
        from collections import Counter
        assert c.y == Counter(h for i in c.ids for h in state.herbs[i])
        assert c.x == Counter(h for i in c.ids for h in state.features[i])


def test_p1_metrics_boundaries_and_oracle():
    from scaling_s1_report import core, scores, oracle, evaluate
    from rskill.metrics import f1_at_k, precision_at_k
    common = core([{"herbs": ["a"]}]*2+[{"herbs": []}]*3)
    assert common == {"a"}
    assert scores(["a", "a"], ["a"], common)[:3] == (
        f1_at_k(["a", "a"], ["a"], 15), 1., precision_at_k(["a"], ["a"]))
    assert scores(["a"], ["a", "b"], common)[1] == 0
    labels = [{"a"}, {"unknown"}]
    j = oracle([[0], [0], [1]], labels, {"a": 0, "b": 1})
    result = {"indices": [[2, 1], [0, 2]], "pred": [[0], [1]], "estimates": [200, 200]}
    row = evaluate(result, labels, ["a", "b"], j, {"all": [0, 1], "none": []}, set(), None, True)
    assert row["metrics"]["none"] == {"n": 0}
    assert row["metrics"]["all"]["hit1"] == 0 and row["metrics"]["all"]["hit2"] == .5


def test_no_rationale_before_seal(monkeypatch):
    import run_scaling_s1_zero_api as runner
    class Forbidden:
        def open(self, *args):
            raise AssertionError("unsealed access")
    monkeypatch.setattr(runner, "GOLD", Forbidden())
    with pytest.raises(ValueError):
        runner.reveal({"model": "invalid"})
    monkeypatch.setattr(runner, "digest", lambda path: "expected" if path == runner.MODEL else "changed")
    with pytest.raises(ValueError):
        runner.reveal({"model": "expected", "flows": {"f": {"events_sha256": "different"}}})


def test_query_fields_and_train_isolation(monkeypatch):
    import run_scaling_s1_zero_api as runner
    def fake(_):
        yield {"case_id": "v", "doctor_id": "d", "split": "val", "text": "input",
               "herbs": ["secret"], "syndrome": ["secret"], "metadata": {"treatment": "secret"}}
    monkeypatch.setattr(runner, "rows", fake)
    assert runner.dataset(False)[1] == [dict(case_id="v", doctor_id="d", text="input")]
    with pytest.raises(ValueError):
        prep.manifest({"train": ["same"], "val": [], "test": ["same"]}, [1, 0, 1])


def test_isolated_caches():
    from scaling_s1_guard import WORK, GOLD, UNIQUE, ORDER, digest, read, rows
    from rskill.data import text_key
    from run_scaling_s1_zero_api import source
    if not all(p.is_file() for p in (WORK, GOLD, UNIQUE, ORDER, prep.OUT / "predictions.json")):
        pytest.skip("requires sealed S1 inputs")
    audit = source()
    assert digest(GOLD) == audit["materialization"]["sha256"][GOLD.name]
    split = {"train": [], "val": []}
    for r in rows(WORK):
        assert r["text_key"] == text_key(r["text"])
        if r["split"] == "val":
            prep.check_schema(r, prep.BASE)
        split[r["split"]].append(r)
    assert list(map(len, split.values())) == [18000, 2000]
    for k in prep.KEYS:
        assert not ({r[k] for r in split["train"]} & {r[k] for r in split["val"]})
    allowed = {r["case_id"] for r in split["val"]}
    for r in rows(GOLD):
        prep.check_schema(r, prep.RATIONALE)
        allowed.remove(r["case_id"])
    assert not allowed
    order = read(ORDER)
    for doc in prep.DOCS:
        assert sorted(r["case_id"] for r in split["train"] if r["doctor_id"] == doc)[:500] == order[doc]["train"]
    keys = {"train": set(), "val": set()}
    for r in rows(UNIQUE):
        keys[r["split"]].add(text_key(r["desc"]))
    assert keys["train"].isdisjoint(keys["val"])


def test_budget_and_report():
    from scaling_s1_report import SUMMARY, REPORT, check, render
    if not SUMMARY.is_file() or not REPORT.is_file():
        pytest.skip("requires S1 report")
    summary = prep.read(SUMMARY)
    assert check(summary)["main"] == 23
    assert REPORT.read_bytes() == render(summary).encode()
    assert summary["s2"]["overall"]["total"] == sum(summary["s2"]["overall"][k] for k in ("train","infer","judge"))
