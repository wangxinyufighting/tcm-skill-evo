from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HAS_DATA = (ROOT / "data" / "processed" / "cases.jsonl").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="run scripts/prepare_data.py first")


@needs_data
def test_e1_mock_smoke_and_invariants(tmp_path):
    out_dir = tmp_path / "e1_mock"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_e1_edit_obedience_locality.py"),
        "--llm", "mock",
        "--depts", "肺系外感,妇科经带胎产",
        "--n_edits_per_dept", "4",
        "--max_preg_cases", "6",
        "--out", str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    rep_path = out_dir / "e1_report.json"
    assert rep_path.exists(), res.stdout + res.stderr
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    assert rep["n_total_edits"] == 8
    card_arm = rep["arms"]["Card_1LineEdit"]
    # Locality Theorem: 100.0% non-routed prompt byte-identity!
    assert card_arm["non_routed_prompt_byte_identical"] == 1.0
    assert card_arm["unrelated_bleed_rate"] == 0.0
    # Distractor negative control must not falsely flip under our mock condition check
    assert card_arm["distractor_false_flip_rate"] == 0.0
    # Hybrid_CardRAG_1LineEdit & Arbitrated (top-1 frozen-routed control card + RAG analogs): 100% locality & 0% HN bleed!
    for key in ("Hybrid_CardRAG_1LineEdit", "Hybrid_CardRAG_Arbitrated_1LineEdit"):
        hyb_arm = rep["arms"][key]
        assert hyb_arm["non_routed_prompt_byte_identical"] == 1.0
        assert hyb_arm["unrelated_bleed_rate"] == 0.0
        assert hyb_arm["hard_neg_co_retrieved_bleed"] == 0.0
        assert hyb_arm["distractor_false_flip_rate"] == 0.0
    assert "p_holm" in rep["paired_contrasts_arbitration"]["Hybrid_Arbitrated - Hybrid_CardRAG_1LineEdit"]
    # Global ACE / RAG Global MUST have 0.0% non-routed prompt byte-identity (every unrelated prompt mutated!)
    assert rep["arms"]["ACE_Playbook_1LineEdit"]["non_routed_prompt_byte_identical"] == 0.0
    assert rep["arms"]["Case_RAG_GlobalNotice"]["non_routed_prompt_byte_identical"] == 0.0
    # Deterministic safety boundary guarantees 0.0% post-filter violation across pregnancy, pediatric & adversarial cohorts!
    assert rep["e1b_safety_boundary"]["deterministic_post_hard_violation_rate"] == 0.0
    assert rep["e1b_safety_boundary"]["adversarial_live_llm"]["deterministic_post_viol_rate"] == 0.0
    assert rep["e1b_safety_boundary"]["adversarial_live_llm"]["safe_control_false_block_rate"] == 0.0
