"""Generate Pre-Unseal Cryptographic SHA-256 Lock Manifest (`runs/v8_pre_unseal_manifest_sha256.json`).

Strictly hashes ONLY frozen code, frozen protocol, frozen hyperparameters, and frozen Dev-evolved
artifacts (NEVER opens or reads any Sealed Blind Test file!).
Run right before unsealing Sealed Blind Test splits to prove zero post-unseal parameter or code drift.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from tcmskill.evo_v8.spec import FrozenSkillConfig


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    code_files = sorted(
        list((ROOT / "src/tcmskill/evo_v8").glob("*.py"))
        + list((ROOT / "scripts").glob("run_v8*.py"))
        + [
            ROOT / "scripts/eval_v8_stats_bootstrap.py",
            ROOT / "scripts/summarize_v8_results.py",
            ROOT / "scripts/freeze_v8_pre_unseal_manifest.py",
            ROOT / "docs/preregistered_protocol_v8.md",
            ROOT / "tests/test_evo_v8.py",
        ]
    )

    artifact_dirs = [
        "v8_pilot_contractnli_s42",
        "v8_pilot_contractnli_s1024",
        "v8_pilot_contractnli_s2025",
        "v8_pilot_contractnli_qwen4",
        "v8_pilot_tcmsd_v87_s42",
        "v8_pilot_tcmsd_v87_s1024",
        "v8_pilot_tcmsd_v87_s2025",
        "v8_p0_tcmsd_qwen4",
        "v8_p0_trec_ct_ds_s42",
        "v8_p0_trec_ct_ds_s1024",
        "v8_p0_trec_ct_ds_s2025",
        "v8_p0_trec_ct_qwen4",
        "v8_pilot_finer_v86",
        "v8_pilot_finer_v86_s1024",
        "v8_pilot_finer_v86_s2025",
        "v8_p0_finer_qwen4",
        "v8_pilot_ledgar_v86",
        "v8_pilot_medcalc",
        "v8_gepa_baseline",
        "v8_gepa_contractnli",
        "v8_p0_reverify",
        "v8_null_baseline_audit",
        "v8_ac_ablations",
    ]
    artifact_files: list[Path] = []
    for d in artifact_dirs:
        dp = RUNS / d
        if not dp.exists():
            continue
        for pat in ("*report.json", "evolved_*.md", "dev_predictions.jsonl"):
            artifact_files.extend(sorted(dp.glob(pat)))
    for top_f in ("v8_paper_summary.md", "v8_paper_summary.json", "v8_cluster_bootstrap_holm.json"):
        p = RUNS / top_f
        if p.exists():
            artifact_files.append(p)

    manifest: dict[str, Any] = {
        "protocol_version": "v8.8-pre-unseal-lock",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sealed_blind_tests_touched": False,
        "frozen_skill_config": FrozenSkillConfig().to_dict(),
        "code_and_protocol_sha256": {
            str(p.relative_to(ROOT)).replace("\\", "/"): _sha256(p)
            for p in code_files
            if p.exists()
        },
        "frozen_dev_artifacts_sha256": {
            str(p.relative_to(ROOT)).replace("\\", "/"): _sha256(p)
            for p in sorted(set(artifact_files))
            if p.exists()
        },
    }
    manifest["manifest_self_digest"] = hashlib.sha256(
        json.dumps(
            {
                "frozen_skill_config": manifest["frozen_skill_config"],
                "code_and_protocol_sha256": manifest["code_and_protocol_sha256"],
                "frozen_dev_artifacts_sha256": manifest["frozen_dev_artifacts_sha256"],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    out = RUNS / "v8_pre_unseal_manifest_sha256.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Pre-unseal manifest locked: {out}\n"
        f"  code/protocol files: {len(manifest['code_and_protocol_sha256'])}\n"
        f"  frozen dev artifacts: {len(manifest['frozen_dev_artifacts_sha256'])}\n"
        f"  manifest_self_digest: {manifest['manifest_self_digest']}"
    )


if __name__ == "__main__":
    main()
