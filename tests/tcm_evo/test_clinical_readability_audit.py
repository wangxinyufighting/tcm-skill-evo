from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_card_clinical_readability as A


def test_safety_kb_schema_and_no_duplicates():
    kb_path = ROOT / "kb" / "herb_safety_contraindications.json"
    assert kb_path.exists()

    def _no_dup_pairs(pairs):
        d = {}
        for k, v in pairs:
            assert k not in d, f"Duplicate herb key in safety KB: {k}"
            d[k] = v
        return d

    raw = json.loads(kb_path.read_text(encoding="utf-8"), object_pairs_hook=_no_dup_pairs)
    herbs = raw["herbs"]
    assert len(herbs) >= 120
    for h, info in herbs.items():
        assert info["toxicity"] in {"大毒", "有毒", "小毒", "无毒"}
        assert info["pregnancy"] in {"禁用", "慎用", "无明确禁忌"}
        assert isinstance(info["organ_warnings"], list) and len(info["organ_warnings"]) >= 1
        assert isinstance(info["processing_or_route"], str) and info["processing_or_route"].strip()
        assert isinstance(info["source"], str) and info["source"].strip()

    # Spot-check critical Pharmacopoeia entries
    assert herbs["附子"]["toxicity"] == "大毒" and herbs["附子"]["pregnancy"] == "禁用"
    assert herbs["朱砂"]["toxicity"] == "有毒" and herbs["朱砂"]["pregnancy"] == "禁用"
    assert herbs["麝香"]["pregnancy"] == "禁用"
    assert herbs["巴豆"]["toxicity"] == "大毒" and herbs["巴豆"]["pregnancy"] == "禁用"
    assert herbs["马兜铃"]["toxicity"] == "有毒"

    herb_info_path = ROOT / "data" / "processed" / "herb_info.json"
    if herb_info_path.exists():
        hi = json.loads(herb_info_path.read_text(encoding="utf-8"))
        missing = [h for h in herbs if h not in hi]
        assert missing == [], f"Safety KB contains herbs absent from PTM herb_info: {missing}"


def test_clinical_blocks_yaml_covers_all_specialties():
    cfg_path = ROOT / "configs" / "clinical_blocks.yaml"
    assert cfg_path.exists()
    blocks = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert "全科" in blocks and blocks["全科"] == []
    expected = {"咳喘肺系", "脾胃消化", "头面五官", "妇科经带胎产", "儿科惊疳", "血证虚劳心神", "中风痹痛筋骨", "外科疮疡", "水肿淋浊", "外感热病"}
    assert expected.issubset(set(blocks.keys()))
    for k in expected:
        assert isinstance(blocks[k], list) and len(blocks[k]) >= 6


def test_auditor_flags_legacy_failures_and_passes_clinical_schema():
    lex = A.load_canonical_tcm_symptom_lexicon()
    skb = A.load_safety_kb()
    inc = A.load_incompatibility_checker()

    legacy_lib = {
        "syndrome_cards": [
            {
                "id": "S01",
                "syndrome_label": "惊风·抽搐·急慢惊",
                "primary_anchors": ["惊风", "抽搐", "急慢惊", "涎壅"],
                "primary_prerequisites": [],
                "primary_exclusions": [],
                "jun_herbs": ["天竺黄", "朱砂", "麝香"],
                "core_herbs": ["天竺黄", "朱砂", "麝香", "僵蚕"],
            }
        ],
        "jiajian_rules": [],
    }
    res_bad = A.audit_tcm_library(legacy_lib, "legacy", canonical_lex=lex, safety_kb=skb, incompat=inc)
    assert res_bad["zero_floats"] is True
    assert res_bad["anchors"]["non_lexicon_fragment_rate"] == 0.5  # 急慢惊, 涎壅
    assert res_bad["schema_completeness"]["concat_anchor_label_rate"] == 1.0
    assert res_bad["safety"]["cards_requiring_safety_disclosure"] == 1
    assert res_bad["safety"]["safety_disclosure_rate"] == 0.0
    assert res_bad["safety"]["cards_with_high_risk_jun_herb"] == 1

    good_lib = {
        "clinical_cards": [
            {
                "id": "C01",
                "syndrome_name": "风寒束肺证（三拗汤化裁）",
                "main_symptoms": [
                    {"term": "咳嗽", "support": "18/24"},
                    {"term": "气喘", "support": "15/24"},
                    {"term": "恶寒", "support": "12/24"},
                ],
                "treatment_principle": "发汗解表·化痰止咳平喘",
                "primary_prerequisites": [{"term": "咳嗽", "support": "18/24"}],
                "primary_exclusions": [{"term": "盗汗", "support": "0/24"}],
                "jun_herbs": ["麻黄", "杏仁"],
                "core_herbs": ["麻黄", "杏仁", "甘草", "半夏"],
                "jiajian_rules": [{"condition": "痰多", "add": ["陈皮"], "sub": [], "support": "9/12"}],
                "contraindications": ["本方含半夏（有毒，须炮制入药，反乌头/附子）；麻黄（高血压/失眠及孕妇慎用）"],
                "differentials": ["与痰热壅肺证鉴别：本证见恶寒无汗，彼证见黄痰口渴"],
                "evidence": {"n_cases": 24, "oof_gate": "passed"},
            }
        ]
    }
    res_good = A.audit_tcm_library(good_lib, "good", canonical_lex=lex, safety_kb=skb, incompat=inc)
    assert res_good["zero_floats"] is True
    assert res_good["anchors"]["in_canonical_lexicon_rate"] == 1.0
    assert res_good["anchors"]["with_support_rate"] == 1.0
    assert res_good["schema_completeness"]["concat_anchor_label_rate"] == 0.0
    assert res_good["schema_completeness"]["has_treatment_principle_rate"] == 1.0
    assert res_good["schema_completeness"]["has_evidence_provenance_rate"] == 1.0
    assert res_good["safety"]["cards_with_18anti_19fear_violation"] == 0
    assert res_good["safety"]["safety_disclosure_rate"] == 1.0


def test_auditor_preserves_anatomical_laterality_and_counts_floats():
    assert A._extract_term_text("Skin/lesion site: thigh(R)") == "Skin/lesion site: thigh(R)"
    assert A._extract_term_text("咳嗽 (n=14/19)") == "咳嗽"
    assert A._extract_term_text("气喘 (12/20)") == "气喘"
    assert A.count_floats({"n": 14, "ratio": "14/19", "ok": True}) == 0
    assert A.count_floats({"n": 14, "w": 0.25}) == 1
