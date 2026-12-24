"""Offline unit tests for domain-agnostic ArchSkill v4 (RSME) generalization engine."""
from __future__ import annotations

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (SRC, SRC / "rskill" / "methods"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from archskill_scaling_v2 import PolicyV2
from archskill_v4 import V4Config
from rskill.s4.general_rsme import (
    GeneralIncrementalV2,
    build_deterministic_fallback_card,
    build_general_node,
    build_general_v4_reader_prompt,
    canonicalize_predicted_labels,
    compile_general_v4_router,
    paired_bootstrap_ci,
    route_knn_vote,
    route_v2_eb_damr,
    score_multilabel,
    score_singlelabel,
    tokenize_english,
)


def _synth_multilabel(n: int = 120):
    archetypes = [
        ("regulation import tariff fruit vegetables entry price quota", ("import price", "fruit", "tariff quota")),
        ("fisheries conservation quota atlantic vessel catch limit", ("fisheries", "catch quota", "marine conservation")),
        ("state aid competition merger undertaking market dominance", ("state aid", "competition law", "merger control")),
        ("emissions greenhouse carbon trading allowance climate directive", ("climate policy", "emissions trading", "environment")),
        ("banking supervision capital requirement prudential credit institution", ("banking regulation", "capital adequacy", "financial supervision")),
    ]
    rows = []
    for i in range(n):
        a = archetypes[i % len(archetypes)]
        b = archetypes[(i + 1) % len(archetypes)]
        if i % 3 == 0:
            txt = f"{a[0]} combined with {b[0]} case {i}"
            labs = tuple(dict.fromkeys(list(a[1]) + [b[1][0]]))
        else:
            txt = f"{a[0]} provision annex {i}"
            labs = a[1]
        rows.append((txt, labs))
    return rows


def test_tokenizer_span_context_distinguishes_same_sentence():
    s1 = 'Total consideration was $ [53.8] million, or $ 50.5 million net of cash.'
    s2 = 'Total consideration was $ 53.8 million, or $ [50.5] million net of cash.'
    t1 = set(tokenize_english(s1))
    t2 = set(tokenize_english(s2))
    assert t1 != t2
    assert any(tok.startswith("L1:") or tok.startswith("R1:") for tok in t1)


def test_general_rsme_train_isolation_and_conservation():
    rows = _synth_multilabel(90)
    stream = GeneralIncrementalV2(n0=30, k=5, policy=PolicyV2(pool_min=4, split_min_card=20))
    with pytest.raises(ValueError):
        stream.observe("test leak", ("import price",), "val")
    for txt, labs in rows:
        stream.observe(txt, labs, "train")
    stream.flush_pool()
    audit = stream.audit()
    assert audit["conserved"] is True
    assert audit["n_seen"] == 90
    assert audit["cards"] >= 4


def test_general_rsme_routing_multilabel_and_singlelabel_gold_blind():
    rows = _synth_multilabel(120)
    stream = GeneralIncrementalV2(n0=40, k=5, policy=PolicyV2(pool_min=4, split_min_card=24))
    for txt, labs in rows[:90]:
        stream.observe(txt, labs, "train")
    stream.flush_pool()

    q_texts = [r[0] for r in rows[90:]]
    golds = [r[1] for r in rows[90:]]
    node = build_general_node(stream, q_texts)
    router = compile_general_v4_router(node, stream.cards, V4Config())
    out_v4 = router.route(node.q, top_k_labels=4, measure_timing=True)
    out_v2 = route_v2_eb_damr(node, stream.cards, top_k_labels=4)
    out_knn = route_knn_vote(node, k=5, top_k_labels=4)

    m_v4 = score_multilabel(out_v4["pred_labels"], golds, eval_k=3)
    m_v2 = score_multilabel(out_v2["pred_labels"], golds, eval_k=3)
    m_knn = score_multilabel(out_knn["pred_labels"], golds, eval_k=3)
    assert m_v4["micro_f1"] > 80.0
    assert m_v2["micro_f1"] > 70.0
    assert m_knn["micro_f1"] > 70.0

    # Prompt rendering & canonicalization check
    cards_md = [build_deterministic_fallback_card(c, i, router) for i, c in enumerate(stream.cards)]
    prompt = build_general_v4_reader_prompt(
        query_text=q_texts[0],
        selected_cards=[cards_md[int(out_v4["indices"][0, 0])], cards_md[int(out_v4["indices"][0, 1])]],
        norm_weights=out_v4["norm_weights"][0],
        mode=out_v4["modes"][0],
        domain_name="EU Legal Legislation",
        task_type="multi_label",
        target_k=5,
        valid_vocab=["import price", "fruit", "tariff quota"],
        tiered=True,
    )
    assert "Primary Skill Card" in prompt
    assert "Valid Label Catalog" in prompt
    assert "High-Confidence Core" in prompt or "Frequent Adjuncts" in prompt

    vocab = ["DebtInstrumentInterestRateStatedPercentage", "import price"]
    assert canonicalize_predicted_labels(["B-DebtInstrumentInterestRateStatedPercentage", "IMPORT PRICE", "noise"], vocab) == vocab

    sl = score_singlelabel([["A", "B"], ["C", "B"]], [["A"], ["B"]])
    assert sl["acc@1"] == 50.0
    assert sl["recall@2"] == 100.0
    ci = paired_bootstrap_ci([10.0, 20.0, 30.0, 40.0], [5.0, 15.0, 25.0, 35.0], n_boot=200)
    assert ci["delta"] == 5.0


def test_general_verbal_baselines_offline_mock():
    from types import SimpleNamespace
    from rskill.s4.general_baselines import GeneralExpeL, GeneralFaithfulACE, GeneralReasoningBank
    from rskill.s4.general_rsme import GeneralCase

    class _MockClient:
        def chat_json(self, messages, *, task="default", sample_id="0", max_tokens=256, temperature=0.0):
            if "ace_ref" in task:
                return SimpleNamespace(ok=True, parsed={"lesson": "Use label A whenever tariff quota appears."})
            if "ace_cur" in task:
                return SimpleNamespace(ok=True, parsed={"operations": [{"op": "ADD", "content": "Tariff quota -> A"}]})
            if "expel_upd" in task:
                return SimpleNamespace(ok=True, parsed={"operations": [{"op": "ADD", "text": "Tariff quota -> A"}]})
            if "rb_distill" in task:
                return SimpleNamespace(ok=True, parsed={"title": "Quota Rule", "description": "Tariff cases", "content": "Assign A."})
            return SimpleNamespace(ok=True, parsed={"labels": ["B"], "reasoning": "mock"})

    client = _MockClient()
    vocab = ["A", "B", "C"]
    cases = [
        GeneralCase(cid=f"c{i}", text=f"import tariff quota regulation case {i}", labels=("A",), split="train")
        for i in range(6)
    ]

    ace = GeneralFaithfulACE(valid_vocab=vocab, domain_name="Law", task_type="single_label", target_k=1)
    st_ace = ace.fit_online_minibatch(client, cases, batch_size=3, workers=2)
    assert st_ace["n_bullets"] == 1
    assert "Tariff quota -> A" in ace.build_prompt("query text")

    expel = GeneralExpeL(valid_vocab=vocab, domain_name="Law", task_type="single_label", target_k=1)
    st_exp = expel.fit_online_minibatch(client, cases, batch_size=3, workers=2)
    assert st_exp["n_insights"] >= 1
    assert "ExpeL Experiential Insights" in expel.build_prompt("query text", [("demo", ("A",))])

    rb = GeneralReasoningBank(valid_vocab=vocab, domain_name="Law", task_type="single_label", target_k=1)
    st_rb = rb.fit_online_minibatch(client, cases, batch_size=3, workers=2)
    assert st_rb["n_items"] == 6
    assert "ReasoningBank Memory Items" in rb.build_prompt("tariff quota query")
