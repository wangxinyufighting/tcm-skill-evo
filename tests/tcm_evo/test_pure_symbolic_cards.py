from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_ddx_matchers_and_sizematch as ddx_aud
import run_ddxplus_csse_routeA as ddx_ra
import run_ddxplus_symbolic_litmus as ddx_lit
import run_tcm_rolesep_symbolic_bench as tcm_rs


def test_assert_zero_floats_rejects_hidden_weights() -> None:
    ddx_lit.assert_zero_floats([{"id": "C01", "disease": "A", "cues": ["x", "y"]}])
    with pytest.raises(AssertionError):
        ddx_lit.assert_zero_floats([{"id": "C01", "pos_d_ll": {"x": 1.23}}])


def test_ddx_role_separated_cards_zero_floats_and_clean_ablation() -> None:
    train_cases = []
    for i in range(12):
        train_cases.append({
            "cid": f"a_{i}",
            "text_key": f"ka_{i}",
            "ev_texts": ["Age: adult(18-60)", "Sex: F", "Do you have a cough", "Do you feel pain somewhere: chest"],
            "pathology": "DiseaseA",
            "ddx": ["DiseaseA", "DiseaseB"],
        })
        train_cases.append({
            "cid": f"b_{i}",
            "text_key": f"kb_{i}",
            "ev_texts": ["Age: elderly(>60)", "Sex: M", "Do you have fever", "Do you feel pain somewhere: forehead"],
            "pathology": "DiseaseB",
            "ddx": ["DiseaseB", "DiseaseA"],
        })
    stats = ddx_ra.TrainStats(train_cases, ["DiseaseA", "DiseaseB"])
    cards = stats.build_stage1_cards()
    assert len(cards) == 2
    ddx_lit.assert_zero_floats(cards)
    # Clean NoCoDDX ablation preserves exact card order and all non-co_differentials fields
    stripped = ddx_ra.strip_fields(cards, {"co_differentials"})
    assert [c["disease"] for c in stripped] == [c["disease"] for c in cards]
    assert all("co_differentials" not in c for c in stripped)


def test_tcm_role_separated_cards_zero_floats_and_gate_abstention() -> None:
    cases = []
    for i in range(18):
        cases.append(SimpleNamespace(cid=f"k1_{i}", text="风寒咳嗽，恶寒发热，痰白清稀", herbs=["麻黄", "杏仁", "甘草", "半夏"]))
        cases.append(SimpleNamespace(cid=f"k2_{i}", text="阴虚盗汗，五心烦热，口干咽燥", herbs=["熟地黄", "山茱萸", "山药", "麦冬"]))
        cases.append(SimpleNamespace(cid=f"k3_{i}", text="小儿惊风，痰涎壅盛，抽搐神昏", herbs=["朱砂", "麝香", "牛黄", "僵蚕"]))
    lib = tcm_rs.build_pure_symbolic_tcm_lib(cases, n_clusters=3, min_cluster_n=10, max_jj=0)
    tcm_rs.assert_zero_floats(lib)
    assert len(lib["syndrome_cards"]) >= 2
    idx = tcm_rs.GatedSymbolicTCMIndex(lib, min_sim=0.16)
    # Relevant query fires gate
    c_hit, _ = idx.retrieve_gated("风寒咳嗽痰白恶寒")
    assert len(c_hit) >= 1
    # Unrelated out-of-distribution query cleanly abstains (zero poisoning)
    c_miss, j_miss = idx.retrieve_gated("外伤跌打骨折瘀血肿痛")
    assert c_miss == [] and j_miss == []
    # JSON round-trip stays strictly float-free
    dumped = json.loads(json.dumps(lib, ensure_ascii=False))
    tcm_rs.assert_zero_floats(dumped)


def test_suiteb_content_word_matcher_and_size_matched_ddf1() -> None:
    note = "A 72-year-old male presents with productive cough, fever, and chest discomfort."
    nl = note.lower()
    ntoks = ddx_aud.content_tokens(note)
    assert ddx_aud.content_match_ev("Age: elderly(>60)", ntoks, nl, 0.6) is True
    assert ddx_aud.content_match_ev("Age: pediatric(<18)", ntoks, nl, 0.6) is False
    assert ddx_aud.content_match_ev("Sex: M", ntoks, nl, 0.6) is True
    assert ddx_aud.content_match_ev("Sex: F", ntoks, nl, 0.6) is False
    assert ddx_aud.content_match_ev("Do you have a cough", ntoks, nl, 0.6) is True
    assert ddx_aud.content_match_ev("Do you feel pain somewhere: chest", ntoks, nl, 0.6) is True
    assert ddx_aud.content_match_ev("Do you feel pain somewhere: ankle", ntoks, nl, 0.6) is False

    # Size-matched DDF1@k truncates strictly to k unique diagnoses
    sc_all = ddx_aud.score_at_k("A", ["A", "B", "C", "D", "E", "F"], "A", ["A", "B", "C", "G"], None)
    sc_k3 = ddx_aud.score_at_k("A", ["A", "B", "C", "D", "E", "F"], "A", ["A", "B", "C", "G"], 3)
    assert sc_all["size"] == 6.0 and sc_k3["size"] == 3.0
    assert sc_k3["ddf1"] > sc_all["ddf1"]
