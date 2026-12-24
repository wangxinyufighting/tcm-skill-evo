from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_s3_1_controls as stats
import check_s3_1_edits as edits
import compare_s3_1_policies as policies
import replay_s3_1_routes as replay
import run_scaling_s3_1_llm as base

from rskill.llm import BudgetExceededError
from rskill.methods.archskill_v3 import (
    ArchSkillV3Stream,
    IncrementalPrefixNodeCache,
    V3Config,
)
from rskill.s2 import engine
from rskill.s2.archskill_v2 import TIER2_PARETO_POLICY
from rskill.s3.archskill_v3_llm import PrefixRunner, digest, read, seal


def blinded(n=114):
    return [
        {"case_id": f"ID{i}", "text": f"咳嗽气虚乏力{i % 11}", "text_key": f"K{i}", "split": "train"}
        for i in range(n)
    ]


def run_tiny(folder, *, mutate=False, interrupt=False):
    config = V3Config(residual_mode="g1", b_norm_secondary=True, eta_neg_boundary=0.35, replay_block=7)
    runner = PrefixRunner("tier1", "108635", config, None, folder)
    runner.stream = ArchSkillV3Stream(n0=100, policy=TIER2_PARETO_POLICY, v3_cfg=config)
    runner.state = runner.stream.state
    runner.nodes = IncrementalPrefixNodeCache(runner.state)
    rows = blinded()

    def reveal(batch):
        start = int(batch[0]["case_id"][2:])
        if start:
            path = folder / "pre_reveal" / f"{start}_{start + len(batch)}.jsonl"
            saved = engine.read_jsonl(path)
            assert [p["case_id"] for p in saved] == [r["case_id"] for r in batch]
            assert all(p["ok"] and len(p["states"]) == 4 for p in saved)
            assert len(runner.cases) == start
            assert not {r["case_id"] for r in batch} & {c.case_id for c in runner.cases}
            if interrupt and start == 107:
                raise InterruptedError
        return [
            {
                **r,
                "herbs": ("未来标签",)
                if mutate and start == 107
                else ("黄芪", "白术", f"药{int(r['case_id'][2:]) % 37}"),
            }
            for r in batch
        ]

    policies.train_compact(runner, rows, reveal, (100, 114), folder)
    return (
        runner.stream.prequential_sums,
        [tuple(c.ids) for c in runner.state.cards],
        runner.stream.export_growth_ledgers(),
        read(folder / "barriers.json"),
    )


def test_train_seals_blind_and_restart(tmp_path):
    clean = run_tiny(tmp_path / "full")
    mutated = run_tiny(tmp_path / "mutated", mutate=True)
    assert clean[-1] == mutated[-1]
    with pytest.raises(InterruptedError):
        run_tiny(tmp_path / "resumed", interrupt=True)
    assert run_tiny(tmp_path / "resumed") == clean


def test_blinded_partitions_and_mismatched_seal(tmp_path):
    tr = blinded(3)
    with pytest.raises(ValueError, match="Train-only"):
        policies.train_compact(None, [dict(tr[0], split="val")], None, (1,), tmp_path)
    with pytest.raises(ValueError, match="in validation"):
        policies.check_validation(tr, [dict(tr[0], split="val")])
    with pytest.raises(ValueError, match="Blinded"):
        policies.check_validation([], [dict(tr[0], split="val", herbs=["药"])])
    path = tmp_path / "single.jsonl"
    receipt = seal(path, [{"case_id": "a", "ok": True}], ["a"])
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed numeric"):
        stats.seal_check(path, receipt, ["a"])


def test_four_state_mismatch_is_fatal(tmp_path):
    plans = [{"case_id": "a", "ok": True, "pairs": [], "weights": [0.1, 0.9]}]
    path = tmp_path / "pre_reveal" / "1_2.jsonl"
    rec = seal(path, plans, ["a"])
    rec.update(t0=1, t1=2, core=digest([3]))
    replay.verify_block(tmp_path, rec, plans, 1, 2, [3])
    plans[0]["weights"] = [0.5, 0.5]
    with pytest.raises(ValueError, match="Route"):
        replay.verify_block(tmp_path, rec, plans, 1, 2, [3])


def test_leave_one_physician_not_patient():
    x = np.array([[2.0, 1, 0], [4, 1, 0], [-1, 1, 0]])
    result = stats.doctor_check(x, ["a", "a", "b"])
    assert result["assignments"] == 4
    assert result["p"] == [1, 0.5, 1]
    assert result["macro"] == [1, 1, 0]
    assert result["delete_min"] == [-1, 1, 0]
    assert result["delete_max"] == [3, 1, 0]
    with pytest.raises(ValueError):
        stats.doctor_check(x, ["a"] * 3)


def test_split_window_uses_rejected_cards_and_omits_incomplete_pairs():
    def rev(a, b, status):
        return {
            "status": status,
            "gate_history": [{"delta_nc": d, "prefix": i // 4} for i, d in enumerate([a] * 4 + [b] * 4)],
        }

    records = [rev(0.02, -0.04, "rejected"), rev(0.02, 0.01, "accepted"), {"gate_history": []}]
    summary = stats.split_window(records, 0.002)
    assert (summary["complete"], summary["pass_first"], summary["pass_both"]) == (2, 2, 1)
    assert summary["mean_later_given_first_pp"] == pytest.approx(-1.5)
    assert stats.split_window([], 0.002)["mean_later_given_first_pp"] is None


def test_rollback_exact_inputs_and_partner():
    old = {"uid": 1, "version": 8, "edit": 0, "card_id": "U0001", "title": "原卡"}
    new = {**old, "edit": 1, "title": "修订"}
    other = {**old, "uid": 2, "card_id": "U0002"}
    rev = {
        "active": True,
        "status": "accepted",
        "champion": old,
        "challenger": new,
        "deployed_sha256": digest(new),
    }
    selected = [other, new]
    assert edits.rollback(selected, {1: rev}) == [other, old]
    assert selected == [other, new]
    val = {"case_id": "a", "text": "头晕咽干", "split": "val"}
    actual = replay.reader_args("182", 1800, val, selected, [1.0, 2.0])
    control = replay.reader_args("182", 1800, val, [other, old], [1.0, 2.0])
    edits.check_material(actual, control)
    assert replay.original_request(actual) != replay.original_request(control)
    with pytest.raises(ValueError, match="Only the card"):
        edits.check_material(actual, replay.reader_args("182", 1800, val, [other, old], [2.0, 1.0]))
    with pytest.raises(ValueError, match="blinded"):
        replay.reader_args("182", 1800, {**val, "herbs": ["药"]}, selected, [1.0, 2.0])
    with pytest.raises(ValueError, match="Unverified"):
        edits.rollback(selected, {1: {**rev, "active": False}})
    with pytest.raises(ValueError, match="identity"):
        edits.rollback(selected, {1: {**rev, "champion": {**old, "version": 7}}})


def test_budget_covers_failures_and_restarts(tmp_path):
    path = tmp_path / "budget.json"
    called = []

    def fake(payload, api_key):
        called.append(payload)
        raise ConnectionError

    with pytest.raises(ConnectionError):
        edits.budgeted(fake, path, 1)("one", "")
    with pytest.raises(BudgetExceededError):
        edits.budgeted(fake, path, 1)("two", "")
    assert called == ["one"]


def test_edit_pair_offline_cache_and_retry_guard(tmp_path, monkeypatch):
    sent = []

    def mock_wrap(self, url, **kwargs):
        def fake(payload, api_key):
            sent.append(payload)
            answer = {"syndrome": ["甲"], "treatment": ["乙"], "formula": "测试", "herbs": ["白术"]}
            return {
                "choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}],
                "model": payload["model"],
                "usage": {},
            }

        return fake

    monkeypatch.setattr(engine.AdaptiveTrafficController, "wrap", mock_wrap)
    monkeypatch.setattr(edits, "EXPECTED", {"tier1": 1})
    a = {"uid": 1, "version": 8, "edit": 0, "card_id": "U0001", "title": "原卡"}
    b = {**a, "edit": 1, "title": "变化"}
    partner = {**a, "uid": 2, "card_id": "U0002"}
    v = {"case_id": "toy", "split": "val", "text": "人工合成输入"}
    jobs = {
        ("tier1", "toy"): {
            k: replay.reader_args("182", 1800, v, [c, partner], [0.6, 0.4])
            for k, c in (("rollback", a), ("repeat", b))
        }
    }
    for _ in range(2):
        answers = edits.submit(jobs, "offline", ["rollback", "repeat"], tmp_path)
        assert len(answers) == 2 and all(r["ok"] for r in answers.values())
    snap = read(tmp_path / "attempts.json")
    assert len(sent) == len(snap["starts"]) == snap["cap"] == snap["attempts"] == 2
    clock = edits.timing(jobs, tmp_path)
    assert clock["attempts"] == 2 and clock["start_gap_max"] >= 0
    assert sent[0]["messages"] != sent[1]["messages"]
    assert all(p["temperature"] == 0 and p["max_tokens"] == 1024 for p in sent)
    assert "人工合成输入" not in (tmp_path / "requests.jsonl").read_text(encoding="utf-8")


def test_substitutions_ignore_order_and_require_full_lists():
    src = {"herbs": list(range(15))}
    altered = [{"herbs": list(reversed(range(i, i + 15)))} for i in (0, 1, 1, 2, 4)]
    result = stats.substitutions([src] * 5, altered)
    assert result == {"n": 5, "median": 1, "unchanged": 1, "one": 2, "two": 1, "three_or_more": 1}
    with pytest.raises(ValueError, match="15 unique"):
        stats.substitutions([src], [{"herbs": ["a"] * 15}])
    with pytest.raises(ValueError):
        stats.substitutions([src], altered)


def test_order_and_score_stability():
    a = [{"herbs": ["a", "b"]}, {"herbs": ["d"]}]
    b = [{"herbs": ["b", "a"]}, {"herbs": ["d"]}]
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    y = np.zeros((2, 3))
    out = edits.outcome_summary(a, b, x, y)
    assert out["same_order"] == 1 and out["same_set"] == 2
    assert out["nc_win_tie_loss"] == [1, 1, 0]
    assert out["mean_abs_pp"] == [0.5, 0.0, 0.5]
    assert out["jaccard"] == 1
    repeated = edits.outcome_summary([{"herbs": ["a", "a", "b"]}], a[:1], x[:1], y[:1])
    assert repeated["same_order"] == 1


def test_verify_is_offline_and_rejects_partial_run(tmp_path, monkeypatch):
    monkeypatch.setattr(edits, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_s3_1_edits.py", "--mode", "verify"])
    monkeypatch.setattr(replay, "verified_inputs", lambda: (None, None, None))
    monkeypatch.setattr(edits, "submit", lambda *_: pytest.fail("Unexpected API dispatch"))
    monkeypatch.setattr(engine, "make_workbuddy_client", lambda *_a, **_kw: pytest.fail("Unexpected client"))
    monkeypatch.setattr(edits, "prepare", lambda *_: ({"job": {}}, "fixed"))
    with pytest.raises(ValueError, match="saved plan"):
        edits.main()
    assert not list(tmp_path.iterdir())
    folder = tmp_path / "paired"
    folder.mkdir()
    for file in (tmp_path / "plan.json", folder / "sealed.json"):
        engine.atomic_write_json(file, {})
    calls = []
    monkeypatch.setattr(edits, "verify_paired", lambda _data, jobs, out: calls.append((jobs, out)))
    edits.main()
    assert calls == [({"job": {}}, folder)]


def test_verify_rejects_changed_scores_or_counters(tmp_path, monkeypatch):
    n = sum(edits.EXPECTED.values()) * 2
    clock = {"attempts": n, "tokens": 7, "returned_models": [edits.WORK_MODEL]}
    totals = {
        "total_tokens": 7,
        "http_attempts": n,
        "live_calls": n,
        "cache_hits": 0,
        "errors": 0,
        "truncated_calls": 0,
        "retries": 0,
    }
    usage = {"ledger": {"totals": totals}, "traffic": {"status_counts": {"200": n}}}
    monkeypatch.setattr(edits, "timing", lambda *_: clock)
    monkeypatch.setattr(edits, "evaluate", lambda *_: {"result": 1})
    engine.atomic_write_json(tmp_path / "timing.json", clock)
    engine.atomic_write_json(tmp_path / "usage.json", usage)
    engine.atomic_write_json(tmp_path / "edit_results.json", {"result": 1})
    assert edits.verify_paired(None, {}, tmp_path) == clock
    engine.atomic_write_json(tmp_path / "edit_results.json", {"result": 2})
    with pytest.raises(ValueError, match="scores"):
        edits.verify_paired(None, {}, tmp_path)
    totals["retries"] = 1
    engine.atomic_write_json(tmp_path / "usage.json", usage)
    with pytest.raises(ValueError, match="usage"):
        edits.verify_paired(None, {}, tmp_path)


def test_edits_reuse_and_incomplete_answer_guard(tmp_path, monkeypatch):
    ids = ["a", "b"]
    source = [{"case_id": i, "herbs": ["原方"], "ok": True} for i in ids]
    monkeypatch.setattr(base, "TIERS", {"t": ("d",)})
    monkeypatch.setattr(base, "verify_seal", lambda *_args: source)
    data = SimpleNamespace(splits={"d": ([], source)})
    job = ("t", digest("a"))
    answers = {(job, "rollback"): {"ok": True, "herbs": ["对照"]}}
    with pytest.raises(KeyError):
        edits.seal_variants(data, {job: {}}, answers, ["rollback", "repeat"], tmp_path)
    assert not (tmp_path / "sealed.json").exists()
    receipts = edits.seal_variants(data, {job: {}}, answers, ["rollback"], tmp_path)
    rows = stats.seal_check(tmp_path / "t_rollback.jsonl", receipts["t_rollback.jsonl"], ids)
    assert [r["herbs"] for r in rows] == [["对照"], ["原方"]]
    assert [r["affected"] for r in rows] == [True, False]
