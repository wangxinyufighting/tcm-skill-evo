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
def test_e3_mock_smoke_token_budget_and_safety(tmp_path):
    out_dir = tmp_path / "e3_mock"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_e3_token_pareto_vs_rag.py"),
        "--llm", "mock",
        "--depts", "妇科经带胎产",
        "--n_eval", "12",
        "--out", str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    rep_path = out_dir / "e3_report.json"
    assert rep_path.exists(), res.stdout + res.stderr
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    d0 = rep["departments"][0]
    assert d0["n_eval_dedup"] == 12
    # Every single arm must have 0.0% post-filter hard safety violation!
    for r in d0["rows"]:
        assert r["post_hard_viol"] == 0.0
    # Verify permuted-label null gate acceptance rate is strictly low
    assert d0["permuted_gate_stats"]["accept_rate"] <= 0.15
    # Verify budget ordering monotonically increases prompt chars for RAG_Hybrid_Rerank, ClinicalCard, and Hybrid
    for arm in ("RAG_Hybrid_Rerank", "ClinicalCard_GatedEvolved", "Hybrid_RAG_Plus_ControlCard"):
        bmap = {r["budget"]: r["mean_prompt_chars"] for r in d0["rows"] if r["arm"] == arm}
        assert set(bmap.keys()) == {"B1_Low", "B2_Med", "B3_High"}
        assert bmap["B1_Low"] <= bmap["B2_Med"] <= bmap["B3_High"]
    assert d0["card_abstain_rate"] <= 0.35
