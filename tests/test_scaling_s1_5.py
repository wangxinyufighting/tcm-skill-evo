"""Offline unit tests for S1.5 / S1.6 IncrementalV2 and Dual Contrastive Routing."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/rskill/methods"))

from archskill_scaling import Node
from archskill_scaling_v2 import IncrementalV2, PolicyV2, dual_route_eval, _card_x_y_matrices


def _synthetic_stream(n: int = 160, n_topics: int = 4):
    rng = np.random.default_rng(7)
    topic_herbs = [
        [f"药A{j}" for j in range(12)],
        [f"药B{j}" for j in range(12)],
        [f"药C{j}" for j in range(12)],
        [f"药D{j}" for j in range(12)],
    ]
    core = ["甘草", "茯苓", "白术", "陈皮"]
    topic_syms = [
        "咳嗽 气喘 痰黄 咽痛 发热 脉数",
        "胃痛 痞满 纳差 便溏 乏力 苔白",
        "眩晕 头痛 耳鸣 目眩 烦躁 脉弦",
        "失眠 多梦 心悸 健忘 盗汗 舌红",
    ]
    rows = []
    for i in range(n):
        t = i % n_topics
        extra = [topic_herbs[t][int(j)] for j in rng.choice(12, 8, replace=False)]
        herbs = sorted(set(core + extra))
        text = f"患者主诉 {topic_syms[t]} 病程{i%7+1}天 症状明显"
        rows.append({"text": text, "herbs": herbs, "split": "train", "topic": t})
    return rows


def test_membership_conservation_and_no_discard_middle():
    rows = _synthetic_stream(140, n_topics=4)
    for arm in ("v2A", "v2B", "resgate_A", "resgate_B"):
        st = IncrementalV2(n0=40, arm=arm, k=4, policy=PolicyV2(pool_batch=12, pool_min=5, split_min_card=24, split_every=12))
        for r in rows:
            st.observe(r["text"], r["herbs"], r["split"])
        st.flush_pool()
        audit = st.audit()
        assert audit["membership_conserved"] is True
        assert audit["middle"] == 0
        assert audit["n_cards"] >= 4
        assert audit["including_init"] == audit["init"] + audit["cumulative"]["updates"]


def test_determinism_across_runs():
    rows = _synthetic_stream(120, n_topics=4)
    p = PolicyV2(pool_batch=12, pool_min=5, split_min_card=24, split_every=12)
    a = IncrementalV2(n0=40, arm="v2A", k=4, policy=p)
    b = IncrementalV2(n0=40, arm="v2A", k=4, policy=p)
    for r in rows:
        a.observe(r["text"], r["herbs"], "train")
        b.observe(r["text"], r["herbs"], "train")
    a.flush_pool()
    b.flush_pool()
    assert a.audit() == b.audit()
    assert a.events == b.events
    assert [c.ids for c in a.cards] == [c.ids for c in b.cards]


def test_split_rejects_non_train_and_non_str():
    st = IncrementalV2(n0=10, arm="v2A", k=2)
    with pytest.raises(ValueError):
        st.observe("咳嗽 气喘", ["甘草"], split="val")
    with pytest.raises(TypeError):
        st.observe({"text": "咳嗽"}, ["甘草"], split="train")  # type: ignore[arg-type]


def test_delayed_novel_topic_creates_pure_add_card():
    # First 60 cases: topics 0, 1, 2 only; then 30 cases of brand-new topic 3 + 30 old cases.
    base = [r for r in _synthetic_stream(120, n_topics=4) if r["topic"] != 3][:60]
    novel = [r for r in _synthetic_stream(200, n_topics=4) if r["topic"] == 3][:24]
    mix = base + novel
    st = IncrementalV2(n0=60, arm="v2A", k=3, policy=PolicyV2(pool_batch=12, pool_min=6, pool_cohesion=0.31))
    for r in mix:
        st.observe(r["text"], r["herbs"], "train")
    st.flush_pool()
    adds = [e for e in st.events if e["op"] == "add" and e["n"] > 60]
    assert len(adds) >= 1
    purities = [sum(mix[j]["topic"] == 3 for j in e["members"]) / len(e["members"]) for e in adds]
    assert max(purities) > 0.8


def test_dual_routers_and_label_blind_counterfactual():
    rows = _synthetic_stream(120, n_topics=4)
    st = IncrementalV2(n0=60, arm="v2A", k=4, policy=PolicyV2(pool_batch=12, pool_min=6))
    for r in rows:
        st.observe(r["text"], r["herbs"], "train")
    st.flush_pool()
    queries = [
        "患者主诉 咳嗽 气喘 痰黄 咽痛 发热 脉数",
        "患者主诉 失眠 多梦 心悸 健忘 盗汗 舌红",
        "患者主诉 眩晕 头痛 耳鸣 目眩 烦躁 脉弦",
    ]
    node = Node(st, queries)
    from archskill_scaling_v2 import build_subprototypes
    cx, _, card_sizes, m_x, m_y, top30 = _card_x_y_matrices(node, st.cards)
    sub_m_x, sub_owner, sub_sizes = build_subprototypes(node, [c.ids for c in st.cards], max_k=4, min_sub_size=6)
    from archskill_scaling import csr, terms
    q_raw = csr([tuple(node.s.lex[t] for t in terms(q) if t in node.s.lex) for q in queries], len(node.words))
    for mode in ("centroid", "centered_centroid", "contrastive_margin", "gram_whiten", "dual_kernel", "dual_kernel_cos", "card_idf_dual", "eb_damr_1", "eb_damr_4", "eb_damr_4_raw"):
        use_sub = mode in ("eb_damr_4", "eb_damr_4_raw")
        out = dual_route_eval(
            node.q, m_x, m_y, top30, mode,
            cx_sparse=cx, q_raw_sparse=q_raw,
            sizes=sub_sizes if use_sub else card_sizes,
            sub_m_x=sub_m_x if use_sub else None,
            sub_owner=sub_owner if use_sub else None,
        )
        assert len(out["pred"]) == len(queries)
        assert len(out["indices"]) == len(queries)
        assert all(len(row) == 2 for row in out["indices"])
