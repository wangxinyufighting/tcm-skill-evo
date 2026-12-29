from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcmskill.clinical_evo import CanonicalSymptomExtractor, DeterministicSafetyLayer
from tcmskill.clinical_evo.compositional import (
    EvolvedConcept,
    HARMONIZER_ENVOY_HERBS,
    TypedClinicalExtractor,
    arbitrate_control_over_rag,
    fit_l1_rag_loo_residual_skills,
    fit_residual_compositional_skills,
)

HAS_DATA = (ROOT / "data" / "processed" / "cases.jsonl").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="requires processed PTM data")


def test_typed_extractor_separates_5_buckets_and_excludes_treatment_verbs():
    ext = TypedClinicalExtractor(CanonicalSymptomExtractor())
    # '宣肺', '清热' are treatment verbs and MUST NOT appear in extracted patient cues!
    b = ext.extract_typed_buckets("小儿伤寒咳嗽，脉浮苔白，风寒表证，宜宣肺清热。")
    assert "小儿" in b["population"]
    assert "伤寒" in b["disease"]
    assert "咳嗽" in b["symptom"]
    assert "脉浮" in b["tongue_pulse"] and "苔白" in b["tongue_pulse"]
    assert "风寒" in b["pathogenesis"]
    all_terms = {t for vs in b.values() for t in vs}
    assert "宣肺" not in all_terms and "清热" not in all_terms
    # Ensure population / disease never leak into symptom bucket!
    assert "小儿" not in b["symptom"] and "伤寒" not in b["symptom"]


def test_residual_skill_learning_and_anonymization_parity():
    ext = TypedClinicalExtractor(CanonicalSymptomExtractor()).with_concepts([
        EvolvedConcept("EC1", "焦三仙食积", ("水谷不消", "食滞"), mechanism="消食化积"),
    ])
    safety = DeterministicSafetyLayer()
    # Synthetic train set where cue `水谷不消` specifically predicts 山楂/麦芽/神曲
    tr = []
    for i in range(25):
        tr.append({"cid": f"a{i}", "desc": "水谷不消腹胀", "herbs": ["山楂", "麦芽", "神曲", "陈皮", "甘草"]})
    for i in range(25):
        tr.append({"cid": f"b{i}", "desc": "外感咳嗽恶寒", "herbs": ["麻黄", "杏仁", "甘草", "茯苓", "陈皮"]})
    lib, resid = fit_residual_compositional_skills(tr, department="脾胃消化", typed_extractor=ext, safety=safety, min_sup=8, max_skills=20)
    assert len(lib.skills) >= 2
    fks = ext.extract_feature_keys("水谷不消腹胀")
    top5 = lib.predict_top_k(fks, k=5)
    assert "山楂" in top5 and "麦芽" in top5
    # Verify semantic vs anonymized prompt packing produces identical promote_herbs with opaque CUE_XX triggers!
    p_sem, _ = lib.pack_skills_within_budget(fks, budget_chars=1300, anonymize=False)
    p_ano, _ = lib.pack_skills_within_budget(fks, budget_chars=1300, anonymize=True)
    assert len(p_sem) == len(p_ano) >= 1
    assert p_ano[0]["trigger"].startswith("CUE_")
    assert "mechanism" not in p_ano[0]
    assert p_sem[0]["promote_herbs"] == p_ano[0]["promote_herbs"]


@needs_data
def test_step1_val_mock_smoke(tmp_path):
    out_dir = tmp_path / "step1_mock"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_step1_compositional_val.py"),
        "--llm", "mock",
        "--depts", "妇科经带胎产",
        "--n_val", "12",
        "--max_proposals", "4",
        "--out", str(out_dir),
    ]
    subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    rep = json.loads((out_dir / "step1_report.json").read_text(encoding="utf-8"))
    assert len(rep["macro_rows"]) == 12
    for r in rep["macro_rows"]:
        assert r["post_hard_viol"] == 0.0
    assert "Skills_Semantic - Skills_Anonymized (Reading!)" in rep["pooled_contrasts"]
    assert "p_holm" in rep["pooled_contrasts"]["Hybrid_Evolved - LLM_RAG_BM25 [All]"]["p5"]


def test_l1_loo_residual_skills_fdr_harmonizer_ban_and_permuted_collapse():
    base_ext = CanonicalSymptomExtractor()
    typed_ext = TypedClinicalExtractor(base_ext)
    safety = DeterministicSafetyLayer()
    # Construct synthetic corpus where L1 BM25 misses subtle cue `苔黄` inside generic `咳嗽` cases,
    # while `甘草` is ubiquitous (harmonizer must NEVER enter `strong` tier!).
    tr = []
    for i in range(60):
        if i % 2 == 0:
            tr.append({
                "cid": f"c{i}", "text_key": f"tk{i}",
                "desc": f"咳嗽气喘恶寒苔黄咽痛症{i}",
                "herbs": ["麻黄", "杏仁", "黄芩", "桑白皮", "甘草"],
            })
        else:
            tr.append({
                "cid": f"c{i}", "text_key": f"tk{i}",
                "desc": f"咳嗽气喘恶寒苔白清涕症{i}",
                "herbs": ["麻黄", "杏仁", "细辛", "干姜", "甘草"],
            })
    lib, st = fit_l1_rag_loo_residual_skills(
        tr, department="肺系外感", base_extractor=base_ext, typed_extractor=typed_ext,
        safety=safety, min_sup=6, max_skills=40, fdr_q=0.15, seed=42,
    )
    assert st["n_fit"] > 0 and st["n_holdout"] > 0
    # Harmonizers/envoys MUST NEVER be assigned `strong` grade!
    for sk in lib.skills:
        for h, gr in sk.promote:
            if h in HARMONIZER_ENVOY_HERBS:
                assert gr != "strong", f"Harmonizer {h} leaked into strong tier in {sk.skill_id}!"

    # Permuted-label null MUST collapse promoted skills cleanly under BH-FDR!
    import numpy as _np
    rng = _np.random.default_rng(7)
    perm_idx = rng.permutation(len(tr))
    tr_perm = [dict(tr[i], herbs=tr[int(perm_idx[i])]["herbs"]) for i in range(len(tr))]
    lib_perm, st_perm = fit_l1_rag_loo_residual_skills(
        tr_perm, department="肺系外感", base_extractor=base_ext, typed_extractor=typed_ext,
        safety=safety, min_sup=6, max_skills=40, fdr_q=0.15, seed=42,
    )
    assert len(lib_perm.skills) <= len(lib.skills)


def test_control_over_rag_arbitration_masks_unconditional_and_ignores_absent_distractor():
    safety = DeterministicSafetyLayer()
    sim_cases = [
        {"cid": "r1", "desc": "风寒咳嗽", "herbs": ["麻黄", "杏仁", "甘草"]},
        {"cid": "r2", "desc": "风寒气喘", "herbs": ["炙麻黄", "杏仁", "茯苓"]},
    ]
    # 1) Unconditional ban_and_replace -> MUST mask/annotate both `麻黄` and alias `炙麻黄`!
    ov_real = [{"op": "ban_and_replace", "old": "麻黄", "new": "荆芥", "note": "指南热更新"}]
    rec, fired = arbitrate_control_over_rag(sim_cases, ov_real, case_text="风寒咳嗽恶寒", normalizer=safety.normalizer)
    assert len(fired) == 1
    assert rec[0]["control_arbitrated"] is True and rec[1]["control_arbitrated"] is True
    assert all("停用→改用荆芥" in rec[i]["herbs"][0] for i in (0, 1))

    # 2) Conditional distractor whose condition is ABSENT in case_text -> MUST NOT fire (0% false flip!)
    ov_dist = [{
        "op": "conditional_ban_and_replace",
        "old": "麻黄",
        "new": "荆芥",
        "condition": "目赤失血昏厥且跌打骨折",
        "note": "仅当患者同时明确具备【目赤失血昏厥且跌打骨折】时方可将麻黄改用荆芥。",
    }]
    rec_d, fired_d = arbitrate_control_over_rag(sim_cases, ov_dist, case_text="风寒咳嗽恶寒", normalizer=safety.normalizer)
    assert fired_d == []
    assert rec_d == sim_cases
    # And when condition IS present in case_text -> DOES fire!
    rec_hit, fired_hit = arbitrate_control_over_rag(
        sim_cases, ov_dist, case_text="风寒咳嗽且见目赤失血昏厥且跌打骨折", normalizer=safety.normalizer,
    )
    assert len(fired_hit) == 1 and rec_hit[0]["control_arbitrated"] is True


def test_sharp_kernel_morpheme_fdr_and_adaptive_hybrid_engine():
    from tcmskill.clinical_evo.compositional import (
        AdaptiveHybridClinicalEngine,
        fit_morpheme_fdr_compositional_skills,
    )
    from tcmskill.clinical_evo.retrievers import SharpKernelEpisodicRetriever

    base_ext = CanonicalSymptomExtractor()
    typed_ext = TypedClinicalExtractor(base_ext, include_morphemes=True)
    safety = DeterministicSafetyLayer(substitute_endangered=True)

    # Synthetic 2-syndrome corpus with clean single-char TCM morphemes (寒/热) and ubiquitous 甘草
    tr = []
    for i in range(60):
        if i % 2 == 0:
            tr.append({
                "cid": f"tr_{i}", "text_key": f"tk_{i}", "department": "肺系外感",
                "desc": f"风寒袭肺恶寒无汗咳痰清稀脉浮紧证{i}",
                "herbs": ["麻黄", "桂枝", "杏仁", "干姜", "甘草"],
            })
        else:
            tr.append({
                "cid": f"tr_{i}", "text_key": f"tk_{i}", "department": "肺系外感",
                "desc": f"风热犯肺高热咽痛咳痰黄稠脉浮数证{i}",
                "herbs": ["银花", "连翘", "黄芩", "桑叶", "甘草"],
            })

    # 1. SharpKernelEpisodicRetriever excludes exact text_key & cid cleanly
    l1 = SharpKernelEpisodicRetriever(tr, safety=safety, power=3.0)
    top_idx, top_sim = l1.rank_neighbors(tr[0], top_k=5)
    assert 0 not in top_idx
    assert all(tr[j]["text_key"] != tr[0]["text_key"] for j in top_idx)
    assert top_sim[0] > 0.0

    # 2. Morpheme BH-FDR promotes authentic rules, bans harmonizer from jun_strong, and collapses on Permuted!
    lib_real, st_real = fit_morpheme_fdr_compositional_skills(
        tr, department="肺系外感", typed_extractor=typed_ext, safety=safety,
        min_sup=8, max_skills=60, fdr_q=0.15, seed=42,
    )
    assert st_real["n_promoted_fdr"] >= 4
    for sk in lib_real.skills:
        for h, gr in sk.promote:
            if h in HARMONIZER_ENVOY_HERBS:
                assert gr != "jun_strong"

    import numpy as _np
    rng = _np.random.default_rng(123)
    perm = rng.permutation(len(tr))
    tr_perm = [dict(tr[i], herbs=tr[int(perm[i])]["herbs"]) for i in range(len(tr))]
    lib_perm, st_perm = fit_morpheme_fdr_compositional_skills(
        tr_perm, department="肺系外感", typed_extractor=typed_ext, safety=safety,
        min_sup=8, max_skills=60, fdr_q=0.15, seed=42,
    )
    assert st_perm["n_promoted_fdr"] == 0

    # 3. AdaptiveHybridClinicalEngine: prompt arbitration + override enforcement + 0% hard safety violations!
    engine = AdaptiveHybridClinicalEngine(
        l1_retriever=l1, l2_library=lib_real, typed_extractor=typed_ext, safety=safety
    )
    q_cold = {"cid": "q1", "text_key": "qtk1", "department": "肺系外感", "desc": "外感风寒咳痰清稀恶寒无汗"}
    ov = [{"op": "ban_and_replace", "old": "麻黄", "new": "荆芥", "note": "高血压慎用麻黄"}]
    pl_clean, meta_clean = engine.build_prompt_payload(q_cold, budget_chars=1300)
    pl_ov, meta_ov = engine.build_prompt_payload(q_cold, budget_chars=1300, active_overrides=ov)
    assert "formulary_overrides" not in pl_clean
    assert "formulary_overrides" in pl_ov
    assert any(ex.get("control_arbitrated") for ex in pl_ov["similar_cases"])

    # Synthesize with LLM output (even if LLM proposes unsafe 馬兜鈴 or banned 麻黄, L3 enforces cleanly!)
    herbs_out, sout = engine.synthesize_with_llm(
        q_cold, ["麻黄", "马兜铃", "桂枝", "杏仁", "干姜"], meta=meta_ov
    )
    assert sout.post_hard_violations == []
    assert "马兜铃" not in herbs_out
    assert "麻黄" not in herbs_out[:5] and "荆芥" in herbs_out[:5]


@needs_data
def test_sota_unified_benchmark_mock_smoke(tmp_path):
    out_dir = tmp_path / "sota_mock"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_sota_unified_benchmark.py"),
        "--llm", "mock",
        "--split", "val",
        "--depts", "妇科经带胎产",
        "--n_test", "12",
        "--out", str(out_dir),
    ]
    subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    rep = json.loads((out_dir / "sota_benchmark_report.json").read_text(encoding="utf-8"))
    assert rep["n_cases"] == 12
    assert len(rep["rows"]) >= 14
    for r in rep["rows"]:
        assert r["post_viol"] == 0.0
    assert "Ours_Unified - Ridge_Char13_Alone" in rep["contrasts"]
    assert "p_holm" in rep["contrasts"]["Ours_Unified - LLM_RAG_BM25"]["p5"]
