from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/rskill/methods"))

from rskill.methods.archskill_scaling import Node, unit
from rskill.methods.archskill_scaling_v2 import IncrementalV2, PolicyV2
from rskill.methods.archskill_v3 import (
    ArchSkillV3Stream,
    ExactSubprototypeCache,
    IncrementalPrefixNodeCache,
    PrefixResidualAdapter,
    SkillGrowthLedger,
    V3Config,
    _b_norm_secondary_scores,
    _build_calibrated_top30,
    _build_eb_damr_4_operator,
    build_subprototypes_exact_cached,
    compile_v3_inference_router,
    exact_two_player_shapley,
    route_and_predict_v3,
)


def _rows(n: int, *, split: str = "train") -> list[dict]:
    patterns = (
        ("咳嗽气虚纳差", ("黄芪", "甘草", "白术")),
        ("寒湿腹痛畏寒", ("干姜", "桂枝", "甘草")),
        ("肝郁胸闷胁痛", ("柴胡", "香附", "白芍")),
        ("热象口渴烦躁", ("石膏", "知母", "甘草")),
    )
    return [
        {"case_id": f"c{i:04d}", "text": patterns[i % len(patterns)][0],
         "herbs": patterns[i % len(patterns)][1], "split": split}
        for i in range(n)
    ]


def _stream(cfg: V3Config | None = None) -> ArchSkillV3Stream:
    rows = _rows(110)
    stream = ArchSkillV3Stream(
        n0=100,
        policy=PolicyV2(),
        v3_cfg=cfg or V3Config(replay_block=5),
        k=30,
    )
    stream.advance_to(rows, 100)
    stream.state.flush_pool()
    stream._sync_lineage_events()
    return stream


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def test_exact_shapley_efficiency_and_interaction() -> None:
    out = exact_two_player_shapley(0.35, 0.50, 0.32, 0.46)
    assert out["phi_a"] == pytest.approx(0.145)
    assert out["phi_b"] == pytest.approx(-0.035)
    assert out["delta_b_given_a"] == pytest.approx(-0.040)
    assert out["delta_a_given_b"] == pytest.approx(0.14)
    assert out["interaction"] == pytest.approx(-0.01)
    assert out["phi_a"] + out["phi_b"] == pytest.approx(0.46 - 0.35)


def test_negative_symptom_cues_enrich_heat_cue() -> None:
    ledger = SkillGrowthLedger(V3Config())
    for _ in range(3):
        ledger.record_attribution(
            uid_a=1, uid_b=2, u_empty=0.4, u_a=0.3, u_b=0.4, u_ab=0.3,
            f1_empty=0.4, f1_a=0.3, f1_b=0.4, f1_ab=0.3,
            case_tokens=[11], pred_a_codes=[], pred_b_codes=[], gold_codes=set(),
        )
    for _ in range(3):
        ledger.record_attribution(
            uid_a=1, uid_b=2, u_empty=0.4, u_a=0.6, u_b=0.4, u_ab=0.6,
            f1_empty=0.4, f1_a=0.6, f1_b=0.4, f1_ab=0.6,
            case_tokens=[22], pred_a_codes=[], pred_b_codes=[], gold_codes=set(),
        )
    cues = ledger.get(1).failure_symptom_cues({11: "热象", 22: "寒象"})
    assert cues and cues[0]["cue"] == "热象"
    assert cues[0]["lift"] > 1.0


def test_gate_waits_for_unseen_window_then_accepts_or_rolls_back() -> None:
    ledger = SkillGrowthLedger(V3Config())
    rec = ledger.get(1)
    ledger.propose_revision(1, {5: 0.8}, trigger_n=20, description="candidate A")
    assert rec.validation_status == "pending"
    assert ledger.gate_observe(
        1, champion_utility=0.2, challenger_utility=0.4,
        decision_n=21, window=3, min_gain=0.01,
    ) is None
    assert ledger.gate_observe(
        1, champion_utility=0.2, challenger_utility=0.4,
        decision_n=22, window=3, min_gain=0.01,
    ) is None
    accepted = ledger.gate_observe(
        1, champion_utility=0.2, challenger_utility=0.4,
        decision_n=23, window=3, min_gain=0.01,
    )
    assert accepted["trigger_n"] == 20 and accepted["decision_n"] == 23
    assert accepted["decision"] == "accepted"
    assert rec.version == 2 and rec.accepted_profile == {5: 0.8}

    ledger.propose_revision(2, {7: 0.1}, trigger_n=30, description="candidate B")
    rejected = ledger.gate_observe(
        2, champion_utility=0.5, challenger_utility=0.4,
        decision_n=31, window=1, min_gain=0.0,
    )
    rec2 = ledger.get(2)
    assert rejected["decision"] == "rejected"
    assert rec2.version == 1 and rec2.accepted_profile is None
    assert rec2.pending_profile is None


def test_non_train_observe_is_rejected() -> None:
    state = IncrementalV2(n0=100, arm="v2A", k=30, policy=PolicyV2())
    with pytest.raises(ValueError):
        state.observe("咳嗽气虚", ("甘草",), "val")


def test_batch_and_single_prediction_agree_and_val_is_read_only() -> None:
    stream = _stream()
    queries = ["咳嗽气虚", "热象口渴", "寒湿腹痛"]
    node = Node(stream.state, queries)
    bundle = _build_eb_damr_4_operator(node, stream.state.cards, gamma=0.5, max_k=4, min_sub_size=8)
    batch = route_and_predict_v3(node, stream.state.cards, stream.ledger, stream.cfg, bundle=bundle)
    compiled = route_and_predict_v3(
        node, stream.state.cards, stream.ledger, stream.cfg,
        bundle=compile_v3_inference_router(bundle),
    )
    assert compiled["pred"] == batch["pred"]
    singles = [
        route_and_predict_v3(
            node, stream.state.cards, stream.ledger, stream.cfg,
            q_sparse=node.q[i], bundle=bundle,
        )["pred"][0]
        for i in range(len(queries))
    ]
    assert batch["pred"] == singles
    before = _json_bytes(stream.export_growth_ledgers())
    # Labels are consumed only by the scoring loop; changing them cannot update the ledger.
    vals_a = [{"text": q, "herbs": ("甘草",), "split": "val"} for q in queries]
    vals_b = [{"text": q, "herbs": ("黄芪",), "split": "val"} for q in queries]
    pred_bytes_a = _json_bytes(batch["pred"])
    pred_bytes_b = _json_bytes(route_and_predict_v3(node, stream.state.cards, stream.ledger, stream.cfg, bundle=bundle)["pred"])
    assert pred_bytes_a == pred_bytes_b
    assert vals_a != vals_b
    records_before = dict(stream.ledger.records)
    stream.evaluate_val(vals_a)
    stream.evaluate_val(vals_b)
    assert stream.ledger.records == records_before
    assert _json_bytes(stream.export_growth_ledgers()) == before


def test_future_train_labels_leave_prefix_serialization_unchanged() -> None:
    rows_a = _rows(120)
    rows_b = _rows(120)
    for i in range(110, 120):
        rows_b[i]["herbs"] = ("石膏", "知母")
    a = ArchSkillV3Stream(n0=100, policy=PolicyV2(), v3_cfg=V3Config(replay_block=5), k=30)
    b = ArchSkillV3Stream(n0=100, policy=PolicyV2(), v3_cfg=V3Config(replay_block=5), k=30)
    audit_a = a.advance_to(rows_a, 110)
    audit_b = b.advance_to(rows_b, 110)
    snap_a = {"audit": audit_a, "ledger": a.export_growth_ledgers(), "prequential": a.prequential_sums}
    snap_b = {"audit": audit_b, "ledger": b.export_growth_ledgers(), "prequential": b.prequential_sums}
    assert _json_bytes(snap_a) == _json_bytes(snap_b)


def test_replay_routes_whole_block_before_first_gold_read(monkeypatch) -> None:
    stream = ArchSkillV3Stream(
        n0=100, policy=PolicyV2(), v3_cfg=V3Config(replay_block=5, residual_mode="g1"), k=30,
    )
    rows_prefix = _rows(100)
    stream.advance_to(rows_prefix, 100)
    stream.state.flush_pool()
    stream._sync_lineage_events()
    rows = _rows(3)
    gold_reads = 0
    route_done = False

    class GuardRow:
        def __init__(self, row):
            self._row = row

        def __getitem__(self, key):
            nonlocal gold_reads
            if key == "herbs":
                assert route_done, "gold was accessed before full-block routing"
                gold_reads += 1
            return self._row[key]

        def get(self, key, default=None):
            return self._row.get(key, default)

    guarded = [GuardRow(r) for r in rows]
    import rskill.methods.archskill_v3 as module
    original = module.route_and_predict_v3

    def route_then_mark(*args, **kwargs):
        nonlocal route_done
        assert gold_reads == 0
        result = original(*args, **kwargs)
        route_done = True
        return result

    monkeypatch.setattr(module, "route_and_predict_v3", route_then_mark)
    original_update = stream.residual_adapter.update_block

    def update_after_reveal(**kwargs):
        assert route_done and gold_reads >= len(guarded)
        return original_update(**kwargs)

    monkeypatch.setattr(stream.residual_adapter, "update_block", update_after_reveal)
    stream._replay_unseen_block(guarded)
    assert gold_reads >= len(guarded)


def test_residual_pa_rule_cap_uid_alignment_and_split_zeroing() -> None:
    from types import SimpleNamespace
    from scipy import sparse

    g1 = PrefixResidualAdapter("g1", max_features_per_card=2)
    cards = [SimpleNamespace(uid=5), SimpleNamespace(uid=9)]
    g1.sync(cards)
    q = sparse.csr_matrix(([1.0, 1.0, 1.0], ([0, 0, 0], [0, 1, 2])), shape=(1, 4))
    tau = g1.update_one(
        q_sparse=q, z=np.zeros(2), uid_a=5, uid_star=9, regret=0.2, diff=0.0,
    )
    assert tau == pytest.approx(0.2 * 0.05 / (2.0 * 3.0 + 1e-6), abs=1e-7)
    assert len(g1.g1_live[5]) <= 2 and len(g1.g1_live[9]) <= 2
    assert all(value <= 0 for value in g1.g1_avg[5].values())
    assert any(value > 0 for value in g1.g1_avg[9].values())
    assert g1.audit_summary()["g1_live_feature_cap_respected"]
    assert g1.update_one(
        q_sparse=q, z=np.zeros(2), uid_a=5, uid_star=9, regret=0.02, diff=0.0,
    ) == 0.0
    assert g1.update_one(
        q_sparse=q, z=np.zeros(2), uid_a=5, uid_star=9, regret=0.2, diff=0.05,
    ) == 0.0

    g2 = PrefixResidualAdapter("g2")
    g2.sync(cards)
    z = np.asarray([0.6, 0.8], dtype=np.float64)
    g2.update_one(q_sparse=q, z=z, uid_a=5, uid_star=9, regret=0.2, diff=0.0)
    before = g2.g2_avg.copy()
    g2.sync([cards[1], cards[0]])
    assert np.allclose(g2.g2_avg, before[::-1, ::-1])
    g2.sync([SimpleNamespace(uid=11), cards[1]])
    assert g2.g2_avg.shape == (2, 2)
    assert np.allclose(g2.g2_avg[0], 0.0) and np.allclose(g2.g2_avg[:, 0], 0.0)


def test_b_norm_uses_unit_utility_and_clips_secondary_evidence() -> None:
    scores = _b_norm_secondary_scores(
        np.asarray([0.2, 0.3]), np.asarray([0.8, -0.8]), np.asarray([0.1, -0.1]), 0.4,
    )
    assert np.allclose(scores, [0.34, 0.16])


def test_e_noncore_calibration_preserves_card_noncore_mass() -> None:
    stream = _stream()
    queries = ["鍜冲椊姘旇櫄", "鐑薄鍙ｆ复"]
    node = Node(stream.state, queries)
    bundle = _build_eb_damr_4_operator(node, stream.state.cards, gamma=0.5, max_k=4, min_sub_size=8)
    ledger = SkillGrowthLedger(V3Config(oos_herb_weight=8.0, e_noncore_only=True))
    for card in stream.state.cards:
        rec = ledger.get(card.uid)
        rec.oos_eval_cases = 20
        for code in range(min(3, len(stream.state.hvocab))):
            rec.oos_herb_tp[code] = code + 1
            rec.oos_herb_fp[code] = 7
    cfg = V3Config(oos_herb_weight=8.0, e_noncore_only=True)
    before = bundle["top30"]
    after = _build_calibrated_top30(
        node, stream.state.cards, bundle["top30"], bundle["cy_raw"], bundle["sizes"], ledger, cfg,
    )
    noncore = np.ones(len(node.vocab), dtype=bool)
    for col, herb in enumerate(node.vocab):
        code = stream.state.hmap.get(herb)
        if code is not None:
            noncore[col] = stream.state.df[code] / float(len(stream.state.herbs)) < 0.4
    assert np.allclose(after[:, ~noncore], before[:, ~noncore])
    assert np.allclose(after[:, noncore].sum(axis=1), before[:, noncore].sum(axis=1))


def test_batch_and_single_residual_predictions_match() -> None:
    stream = _stream()
    queries = ["鍜冲椊姘旇櫄", "鐑薄鍙ｆ复", "瀵掓箍鑵圭棝"]
    node = Node(stream.state, queries)
    bundle = _build_eb_damr_4_operator(node, stream.state.cards, gamma=0.5, max_k=4, min_sub_size=8)
    adapter = PrefixResidualAdapter("g3")
    adapter.sync(stream.state.cards)
    adapter.update_one(
        q_sparse=node.q[0], z=np.ones(len(stream.state.cards)) / np.sqrt(len(stream.state.cards)),
        uid_a=int(stream.state.cards[0].uid), uid_star=int(stream.state.cards[1].uid),
        regret=0.2, diff=0.0,
    )
    batch = route_and_predict_v3(
        node, stream.state.cards, stream.ledger, stream.cfg, bundle=bundle, residual_adapter=adapter,
    )
    singles = [
        route_and_predict_v3(
            node, stream.state.cards, stream.ledger, stream.cfg, q_sparse=node.q[i],
            bundle=bundle, residual_adapter=adapter,
        )["pred"][0]
        for i in range(len(queries))
    ]
    assert batch["pred"] == singles


def _tiny_prefix_state(rows: list[dict]) -> IncrementalV2:
    state = IncrementalV2(n0=100, arm="v2A", k=30, policy=PolicyV2())
    for row in rows:
        state.observe(row["text"], row["herbs"], row["split"])
    state.flush_pool()
    return state


def _assert_csr_bitwise(left, right) -> None:
    assert left.shape == right.shape
    assert left.dtype == right.dtype
    assert np.array_equal(left.indptr, right.indptr)
    assert np.array_equal(left.indices, right.indices)
    assert np.array_equal(left.data, right.data)


def test_incremental_prefix_node_matches_uncached_node_bitwise_across_appends() -> None:
    rows = _rows(140)
    state = _tiny_prefix_state(rows[:100])
    cache = IncrementalPrefixNodeCache(state)
    queries = [r["text"] for r in rows[100:110]]
    cached_a = cache.build(queries)
    plain_a = Node(state, queries)
    for name in ("x", "y", "train", "z", "q"):
        _assert_csr_bitwise(getattr(cached_a, name), getattr(plain_a, name))
    assert np.array_equal(cached_a.idf, plain_a.idf)
    assert cached_a.vocab == plain_a.vocab and cached_a.code == plain_a.code

    for row in rows[100:120]:
        state.observe(row["text"], row["herbs"], row["split"])
    queries = [r["text"] for r in rows[120:130]]
    cached_b = cache.build(queries)
    plain_b = Node(state, queries)
    for name in ("x", "y", "train", "z", "q"):
        _assert_csr_bitwise(getattr(cached_b, name), getattr(plain_b, name))
    assert np.array_equal(cached_b.idf, plain_b.idf)
    assert cached_b.vocab == plain_b.vocab and cached_b.code == plain_b.code
    assert cache.audit_summary()["rows_appended_total"] == 120


def test_exact_subprototype_cache_invalidates_idf_members_and_order() -> None:
    from types import SimpleNamespace

    rng = np.random.default_rng(21)
    raw = sparse.csr_matrix(rng.integers(0, 3, size=(42, 11), dtype=np.int32).astype(np.float32))
    idf_a = np.log((43.0) / (1.0 + np.asarray(raw.sum(axis=0)).ravel())) + 1.0
    idf_b = np.log((43.0 * 1.2) / (1.0 + np.asarray(raw.sum(axis=0)).ravel())) + 1.0
    matrix = unit(raw.multiply(idf_a))
    cards = [
        SimpleNamespace(uid=7, ids=list(range(0, 24))),
        SimpleNamespace(uid=19, ids=list(range(24, 42))),
    ]
    cache = ExactSubprototypeCache()

    def compare(node, card_order):
        cached = build_subprototypes_exact_cached(node, card_order, cache, max_k=4, min_sub_size=4)
        from rskill.methods.archskill_scaling_v2 import build_subprototypes
        plain = build_subprototypes(node, [c.ids for c in card_order], max_k=4, min_sub_size=4)
        _assert_csr_bitwise(cached[0], plain[0])
        assert np.array_equal(cached[1], plain[1]) and np.array_equal(cached[2], plain[2])

    node_a = SimpleNamespace(train=matrix)
    compare(node_a, cards)
    compare(node_a, cards)  # exact same members + normalized CSR must hit
    assert cache.hits == 2

    changed = unit(raw.multiply(idf_b))
    compare(SimpleNamespace(train=changed), cards)  # same members/raw x, current-prefix IDF changed
    compare(SimpleNamespace(train=changed), [cards[1], cards[0]])  # position changes seed
    split_cards = [
        SimpleNamespace(uid=25, ids=list(range(0, 12))),
        SimpleNamespace(uid=26, ids=list(range(12, 24))),
        cards[1],
    ]
    compare(SimpleNamespace(train=changed), split_cards)
    assert cache.invalidations >= 2


@pytest.mark.parametrize("cfg", [
    V3Config(), V3Config(residual_mode="g1"), V3Config(residual_mode="g2"),
    V3Config(residual_mode="g3"), V3Config(b_norm_secondary=True),
    V3Config(residual_mode="g1", b_norm_secondary=True, eta_neg_boundary=0.35),
    V3Config(residual_mode="g3", b_norm_secondary=True, eta_neg_boundary=0.35),
    V3Config(oos_herb_weight=8.0, e_noncore_only=True),
])
def test_cached_and_uncached_block_routes_ledgers_and_oos_are_identical(cfg) -> None:
    rows = _rows(130)
    cached = ArchSkillV3Stream(n0=100, policy=PolicyV2(), v3_cfg=cfg, k=30)
    plain = ArchSkillV3Stream(n0=100, policy=PolicyV2(), v3_cfg=cfg, k=30)
    for row in rows[:100]:
        cached.state.observe(row["text"], row["herbs"], row["split"])
        plain.state.observe(row["text"], row["herbs"], row["split"])
    cached.state.flush_pool()
    plain.state.flush_pool()
    cached._sync_lineage_events()
    plain._sync_lineage_events()
    node_cache = IncrementalPrefixNodeCache(cached.state)
    sub_cache = ExactSubprototypeCache()
    for start in (100, 105, 110, 115, 120, 125):
        block = rows[start:start + 5]
        q_texts = [r["text"] for r in block]
        node_fast = node_cache.build(q_texts)
        node_plain = Node(plain.state, q_texts)
        _assert_csr_bitwise(node_fast.train, node_plain.train)
        bundle_fast = _build_eb_damr_4_operator(
            node_fast, cached.state.cards, gamma=0.5, max_k=4, min_sub_size=8,
            subprototype_cache=sub_cache,
        )
        bundle_plain = _build_eb_damr_4_operator(
            node_plain, plain.state.cards, gamma=0.5, max_k=4, min_sub_size=8,
        )
        for key in ("sub_m_x", "op", "top30", "cy_raw"):
            assert np.array_equal(bundle_fast[key].toarray() if sparse.issparse(bundle_fast[key]) else bundle_fast[key],
                                  bundle_plain[key].toarray() if sparse.issparse(bundle_plain[key]) else bundle_plain[key])
        a = cached.prepare_unseen_block(block, node=node_fast, bundle=bundle_fast)
        b = plain.prepare_unseen_block(block, node=node_plain, bundle=bundle_plain)
        for k in ("indices", "weights", "k_used", "pred"):
            assert a["r_out"][k] == b["r_out"][k]
        for k in ("base_scores", "effective_scores"):
            assert np.array_equal(a["r_out"][k], b["r_out"][k])
        for k in ("empty_node_codes", "core_node_codes", "card_top15_node", "card_top15_stream"):
            assert a[k] == b[k]
        cached._replay_unseen_block(block, prepared=a)
        plain._replay_unseen_block(block, prepared=b)
        for row in block:
            cached.state.observe(row["text"], row["herbs"], row["split"])
            plain.state.observe(row["text"], row["herbs"], row["split"])
        cached._sync_lineage_events()
        plain._sync_lineage_events()
        assert cached.prequential_sums == plain.prequential_sums
        assert _json_bytes(cached.export_growth_ledgers()) == _json_bytes(plain.export_growth_ledgers())
    if cached.residual_adapter is not None:
        assert cached.residual_adapter.audit_summary() == plain.residual_adapter.audit_summary()



def test_s31_posttrigger_pairs_accept_reject_pending_and_no_leak():
    from rskill.s3.archskill_v3_llm import Revision
    cfg = V3Config(gate_window=2)
    old, new = {"herbs": ["甲"]}, {"herbs": ["乙"]}
    for gold, outcome in ((["乙"], "accepted"), (["甲"], "rejected"), (["丙"], "rejected")):
        rev = Revision(2, 10, old, new, {}, "反思", ["边界"])
        for split, idx, pre in [("val", 15, 10), ("train", 9, 9), ("train", 9, 10)]:
            with pytest.raises(ValueError):
                rev.observe(split, idx, pre, gold, set(), [old, new], cfg)
        rev.observe("train", 10, 10, gold, set(), [old, new], cfg)
        assert rev.deployed() is old and rev.status == "pending"
        with pytest.raises(ValueError):
            rev.observe("train", 10, 10, gold, set(), [old, new], cfg)
        rev.observe("train", 11, 10, gold, set(), [old, new], cfg)
        assert rev.status == outcome
        assert rev.deployed() is (new if outcome == "accepted" else old)


def test_s31_full_seal_fails_closed(tmp_path):
    from rskill.s3.archskill_v3_llm import seal
    rows = [{"case_id": x, "ok": True, "herbs": ["甲"]} for x in ("a", "b")]
    path = tmp_path / "plans.jsonl"
    assert seal(path, rows, ["a", "b"]) == seal(path, rows, ["a", "b"])
    with pytest.raises(ValueError):
        seal(path, rows[::-1], ["a", "b"])
    with pytest.raises(ValueError):
        seal(path, rows[:1], ["a", "b"])
    with pytest.raises(ValueError):
        seal(path, [rows[0]] * 2, ["a", "a"])
    with pytest.raises(ValueError):
        seal(path, [rows[0], {**rows[1], "herbs": ["乙"]}], ["a", "b"])


def test_s31_real_pair_planning_is_blind_and_replaces_one_card(tmp_path):
    from concurrent.futures import Future
    from rskill.s3.archskill_v3_llm import PrefixRunner, Revision
    inputs = [{**x, "text_key": "synthetic"} for x in _rows(110)]
    runner = PrefixRunner("tier1", "synthetic", V3Config(residual_mode="g1", b_norm_secondary=True,
                                                         eta_neg_boundary=0.35), None, tmp_path)
    runner.observe(inputs[:100])
    batch = [{k: v for k, v in item.items() if k != "herbs"} for item in inputs[100:]]
    node, bundle = runner.context([r["text"] for r in batch])
    prepared = runner.stream.prepare_unseen_block(batch, node=node, bundle=bundle)
    for c in runner.state.cards:
        runner.cards[c.uid, c.refreshed] = {"uid": c.uid, "edit": 0}
    i = prepared["r_out"]["indices"][0][0]
    card = runner.deployed(i)
    uid = card["uid"]
    runner.revisions[uid] = Revision(uid, 100, card, {**card, "edit": 1}, {}, "修订", ["边界"])
    calls = []

    def reader(row, selected, weights, stage, prefix):
        assert "herbs" not in row and prefix == 100 and stage == "paired_gate"
        calls.append((row["case_id"], selected, weights))
        f = Future()
        f.set_result({"herbs": ["甲"]})
        return f

    runner.reader = reader
    plans = runner.plan_block(batch, 100, prepared)
    assert plans[0]["pairs"] and len(calls) > 0
    for a, b in zip(calls[::2], calls[1::2]):
        assert a[0] == b[0] and a[2] == b[2] and sum(x != y for x, y in zip(a[1], b[1])) == 1
    with pytest.raises(ValueError):
        runner.plan_block(inputs[100:], 100, prepared)
    assert runner.revisions[uid].history == []
    assert runner.stream.prequential_sums["n"] == 0



def test_s31_request_pool_caches_exact_configuration_and_merges_inflight(tmp_path):
    from threading import Event
    from types import SimpleNamespace
    from rskill.llm import RSkillLLMClient, ENDPOINT_MAGPIE_WORKBUDDY
    from rskill.s3.archskill_v3_llm import RequestPool, WORK_MODEL

    started, release = Event(), Event()
    calls = []

    def transport(body, key):
        assert body["reasoning_effort"] == "none" and body["model"] == WORK_MODEL
        calls.append(body["max_tokens"])
        started.set()
        assert release.wait(10)
        data = "{}" if len(calls) == 1 else '{"result":"ok"}'
        return {"choices": [{"message": {"content": data}, "finish_reason": "stop"}]}

    def make(profile):
        client = RSkillLLMClient(
            endpoint_id=ENDPOINT_MAGPIE_WORKBUDDY, model=WORK_MODEL, api_keys=[],
            base_url="http://127.0.0.1:3425/v1", cache_path=tmp_path/"synthetic.sqlite",
            max_retries=0, transport=transport)
        return RequestPool(client, SimpleNamespace(snapshot=lambda: {"peak": 1}),
                           2, profile, tmp_path/"audit.jsonl")

    def call(pool, uid=1):
        return pool.submit("induce", ["flow", uid], [{"role": "system", "content": "test"},
                           {"role": "user", "content": "synthetic"}],
                           lambda x: x.get("result"), (3072, 4096))

    p = make("original")
    try:
        job = call(p)
        assert started.wait(5)
        assert job is call(p)
        release.set()
        assert job.result() == "ok"
        assert calls == [3072, 4096]
    finally:
        p.close()
    p = make("original")
    try:
        assert call(p).result() == "ok"
        assert calls == [3072, 4096]
        assert call(p, 2).result() == "ok"
        assert calls == [3072, 4096, 3072]
    finally:
        p.close()
    p = make("changed")
    try:
        assert call(p).result() == "ok"
        assert calls == [3072, 4096, 3072, 3072]
    finally:
        p.close()


def test_s31_validation_labels_require_whole_batch_seal(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_scaling_s3_1_llm as exp
    monkeypatch.setattr(exp, "OUT", tmp_path)
    data = exp.IsolatedInputs.__new__(exp.IsolatedInputs)
    data.payloads = {}
    data.norm = exp.HerbNormalizer()
    source = tmp_path / "safe_synthetic.jsonl"
    ids = [f"v{i}" for i in range(300)]
    exp.engine.atomic_write_jsonl(source, [{"case_id": c, "split": "val", "herbs": ["甘草"]} for c in ids])
    blind = list(data.masked_rows(source))
    assert all(r["herbs"] == [] for r in blind)
    data.splits = {d: ([], blind[i*100:(i+1)*100]) for i, d in enumerate(exp.TIERS["tier1"])}
    with pytest.raises(ValueError):
        data.train_labels(blind)
    path = tmp_path / "tier1" / "predictions.jsonl"
    with pytest.raises(FileNotFoundError):
        data.val_labels("tier1")
    rows = [{"case_id": c, "ok": True, "herbs": ["甲"]} for c in ids]
    receipt = exp.seal(path, rows, ids)
    with pytest.raises(FileNotFoundError):
        data.val_labels("tier1")
    exp.write(path.parent / "sealed.json", receipt)
    assert all(r["herbs"] == ("甘草",) for r in data.val_labels("tier1"))
    exp.engine.atomic_write_jsonl(path, rows[:-1])
    with pytest.raises(ValueError):
        data.val_labels("tier1")


def test_s31_revision_alerts_require_downside_and_obey_budget():
    from rskill.s3.archskill_v3_llm import alarm_candidates
    stream = _stream()
    cases = {}
    for c in stream.state.cards:
        record = stream.ledger.get(c.uid)
        record.usage_count = 9
        record.secondary_count = 9
        record.secondary_delta_sum = -1
        cases[c.uid] = [0, 1, 2]
    candidates, num, cap = alarm_candidates(stream, cases, set(), "tier1")
    assert num == len(stream.state.cards) and len(candidates) == cap <= 4
    excluded = {uid for _, uid, _ in candidates}
    others, _, _ = alarm_candidates(stream, cases, excluded, "tier1")
    assert not any(uid in excluded for _, uid, _ in others)
    assert alarm_candidates(stream, {}, set(), "tier1")[0] == []


def test_s31_verified_promotions_count_distinct_cases_and_reject_unmatched_versions(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_scaling_s3_1_llm as exp

    cards = {uid: {"uid": uid, "version": 4, "edit": int(uid != 0)} for uid in range(3)}
    revisions = {uid: {"active": True, "status": "accepted", "challenger": cards[uid],
                       "deployed_version": [4, 1], "deployed_sha256": exp.digest(cards[uid])}
                 for uid in [1, 2]}
    rows = [{"case_id": cid, "ok": True, "card_uids": uids,
             "versions": [[4, cards[u]["edit"]] for u in uids],
             "card_hashes": [exp.digest(cards[u]) for u in uids]}
            for cid, uids in [("x", [1, 2]), ("y", [0, 1])]]
    hits, roles = exp.promoted_exposure(rows, cards, revisions, set())
    assert hits == {exp.digest("x"), exp.digest("y")}
    assert roles == [1, 2]
    with pytest.raises(ValueError):
        exp.promoted_exposure(rows, cards, revisions, {"x"})
    for key, value in [("active", False), ("status", "pending"), ("status", "rejected"),
                       ("deployed_sha256", "other"), ("deployed_version", [4, 0])]:
        bad = {**revisions, 2: {**revisions[2], key: value}}
        with pytest.raises(ValueError):
            exp.promoted_exposure(rows, cards, bad, set())
    rows[1]["versions"][1] = [3, 1]
    with pytest.raises(ValueError):
        exp.promoted_exposure(rows, cards, revisions, set())


def test_s31_offline_judge_audit_fails_on_unscored_or_missing_ids(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_scaling_s3_1_llm as exp

    monkeypatch.setattr(exp, "OUT", tmp_path)
    fields = ("syndrome", "treatment")
    ratings = {"x": {key: {"ok": True, "score": .5, "equivalent": False} for key in fields}}
    results = {k: {"n": 1, "equiv": {"v3": 0.}, "score": {"v3": 50.}} for k in fields}
    folder = tmp_path / "tier1"
    exp.write(folder / "judge_summary.json", results)
    exp.write(folder / "judge.json", ratings)
    assert exp.audit_judge("tier1", ["x"], results) == dict.fromkeys(fields, 1)
    with pytest.raises(ValueError):
        exp.audit_judge("tier1", ["x", "y"], results)
    ratings["x"]["treatment"]["ok"] = False
    exp.write(folder / "judge.json", ratings)
    with pytest.raises(ValueError):
        exp.audit_judge("tier1", ["x"], results)



def test_s31_local_evidence_prompt_bytes_match_uncached_s2():
    from rskill.s3.archskill_v3_llm import (
        PrefixRunner, _build_card_evidence_v2, build_stage_b_prompt, member_evidence,
    )

    flow = PrefixRunner("tier1", "stub", V3Config(), None, ROOT)
    for step in (100, 150):
        rows = [{**r, "text_key": str(i), "text": r["text"] + f"，咳嗽，合成表现{i%13}"}
                for i, r in enumerate(_rows(step))]
        flow.observe(rows[len(flow.cases):step])
        flow.state.flush_pool()
        node, bundle = flow.context(["合成"])
        mx = bundle["m_x"]
        gx = (mx @ mx.T.tocsr()).toarray().astype(np.float64)
        members = [list(reversed(c.ids)) for c in flow.state.cards]
        for i, card in enumerate(flow.state.cards):
            args = dict(stream_name="prefix", card_idx=i, card_uid=card.uid,
                        card_version=card.refreshed, train_cases=flow.cases, node=node,
                        cards_members=members, m_x=mx, m_y=bundle["m_y"],
                        g_x=gx, s_y=bundle["card_sy"])
            ref = _build_card_evidence_v2(**args)
            reduced = member_evidence(**args)
            assert ref == reduced
            for compact in (True, False):
                assert (build_stage_b_prompt(ref, contrast=True, compact=compact).encode()
                        == build_stage_b_prompt(reduced, contrast=True, compact=compact).encode())




