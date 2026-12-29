from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HAS_DATA = (ROOT / "data" / "processed" / "cases.jsonl").exists() and (ROOT / "data" / "external" / "MTCMB" / "data" / "TCM-PR.jsonl").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="requires processed PTM + MTCMB data")


@needs_data
def test_mtcmb_emr_appendix_mock_smoke(tmp_path):
    out_dir = tmp_path / "mtcmb_mock"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_mtcmb_emr_appendix.py"),
        "--llm", "mock",
        "--max_pr", "8",
        "--max_frd", "8",
        "--out", str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    rep = json.loads((out_dir / "mtcmb_report.json").read_text(encoding="utf-8"))
    assert len(rep["datasets"]) == 2
    for ds in rep["datasets"]:
        assert ds["tongue_rate"] >= 0.85
        assert ds["pulse_rate"] >= 0.85
        assert ds["locality_audit"]["non_routed_prompt_byte_identical_rate"] == 1.0
        for a in ds["arms"]:
            assert a["post_hard_viol"] == 0.0
