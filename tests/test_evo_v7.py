from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcmskill.evo_v7 import (
    ClinicalSkill,
    DisjointPatchGate,
    FrozenRoutingKey,
    SkillLibrary,
    TwoFactorInstanceRouter,
    TypedPatch,
    apply_accepted_patches_sequentially,
    bh_fdr_adjust,
    compute_coverage_proxy,
    evaluate_router_with_oracle,
)


class _SyntheticExecutor:
    """Deterministic offline DomainExecutor for testing gate isolation, BH-FDR, and locality."""

    domain = "synthetic_med"

    def case_id(self, case: dict[str, Any]) -> str:
        return str(case["cid"])

    def cluster_key(self, case: dict[str, Any]) -> str:
        return str(case["cluster"])

    def skill_id_for_case(self, case: dict[str, Any]) -> str:
        return str(case["skill_id"])

    def permute_labels(self, cases: list[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(cases))
        return [dict(cases[i], y=cases[int(perm[i])]["y"]) for i in range(len(cases))]

    def evaluate_cases(self, cases: list[dict[str, Any]], library: SkillLibrary, *, tag: str) -> dict[str, float]:
        active_u = {p.patch_id for p in library.active_universal_patches()}
        out: dict[str, float] = {}
        for c in cases:
            sid = c["skill_id"]
            active_s = {p.patch_id for p in library.skills[sid].active_patches()}
            active = active_u | active_s
            if "p_good_u" in active and c["y"] == 1:
                out[c["cid"]] = 1.0
            elif "p_harm_u" in active:
                out[c["cid"]] = 0.0
            elif "p_good_s1" in active and sid == "s1" and c["y"] == 1:
                out[c["cid"]] = 1.0
            elif "p_noise_u" in active:
                out[c["cid"]] = float(c["base_ok"])
            else:
                out[c["cid"]] = float(c["base_ok"])
        return out


def _make_lib() -> SkillLibrary:
    lib = SkillLibrary(domain="synthetic_med")
    for sid, name in [("s1", "MELD-Na"), ("s2", "SOFA"), ("s3", "APACHE-II")]:
        lib.add_skill(
            ClinicalSkill(
                skill_id=sid,
                domain="synthetic_med",
                routing_key=FrozenRoutingKey(key_id=sid, domain="synthetic_med", canonical_name=name),
                official_spec=f"Official spec for {name}",
            )
        )
    return lib


def test_frozen_router_locality_byte_identity():
    lib = _make_lib()
    h_s2_before = lib.prompt_sha256("s2")
    h_s3_before = lib.prompt_sha256("s3")
    fp_s1_before = lib.skills["s1"].routing_key.fingerprint()

    p = TypedPatch(
        patch_id="p_s1_01",
        operator="add_extraction_rule",
        scope="task_specific",
        target_skill_id="s1",
        trigger_condition="creatinine reported in umol/L",
        instruction="Divide serum creatinine in umol/L by 88.4 to convert to mg/dL.",
    )
    lib.apply_patch(p)
    assert lib.skills["s1"].routing_key.fingerprint() == fp_s1_before
    # Non-routed skills MUST be 100.00% byte-identical!
    assert lib.prompt_sha256("s2") == h_s2_before
    assert lib.prompt_sha256("s3") == h_s3_before

    # Deprecating restores exact original prompt hash on s1 too!
    dep = TypedPatch(
        patch_id="p_s1_dep",
        operator="deprecate_rule",
        scope="task_specific",
        target_skill_id="s1",
        trigger_condition="superseded",
        instruction="Deprecate p_s1_01",
        target_patch_id="p_s1_01",
    )
    lib.apply_patch(dep)
    assert lib.skills["s1"].active_patches() == []
    assert lib.prompt_sha256("s2") == h_s2_before


def test_gate_enforces_strict_trigger_disjointness():
    lib = _make_lib()
    ex = _SyntheticExecutor()
    gate_cases = [{"cid": f"g{i}", "cluster": f"cl{i}", "skill_id": "s1", "y": 1, "base_ok": 0} for i in range(25)]
    gate = DisjointPatchGate(fdr_q=0.10, min_delta=0.05, min_triggered=20, n_resamples=500, seed=42)

    bad_patch = TypedPatch(
        patch_id="p_leak",
        operator="add_extraction_rule",
        scope="universal",
        target_skill_id=None,
        trigger_condition="any",
        instruction="leak test",
        trigger_case_ids=("g3",),
    )
    with pytest.raises(ValueError, match="Gate leakage"):
        gate.verify_batch([bad_patch], lib, gate_cases, ex)

    clean_patch = TypedPatch(
        patch_id="p_ok",
        operator="add_extraction_rule",
        scope="universal",
        target_skill_id=None,
        trigger_condition="any",
        instruction="clean",
        trigger_case_ids=("tr0",),
    )
    with pytest.raises(ValueError, match="shared cluster keys"):
        gate.verify_batch([clean_patch], lib, gate_cases, ex, trigger_cluster_keys={"cl5"})


def test_gate_accepts_beneficial_rejects_harmful_and_noise():
    lib = _make_lib()
    ex = _SyntheticExecutor()
    gate_cases = [
        {"cid": f"g{i}", "cluster": f"cl{i}", "skill_id": "s1" if i < 25 else "s2", "y": 1 if i % 2 == 0 else 0, "base_ok": 0}
        for i in range(50)
    ]
    gate = DisjointPatchGate(fdr_q=0.10, min_delta=0.05, min_triggered=20, n_resamples=1000, seed=42)

    cands = [
        TypedPatch("p_good_u", "add_extraction_rule", "universal", None, "umol/L", "convert"),
        TypedPatch("p_harm_u", "update_default_or_threshold", "universal", None, "any", "harm"),
        TypedPatch("p_noise_u", "add_condition_or_exception", "universal", None, "any", "noop"),
        TypedPatch("p_good_s1", "add_differential_criterion", "task_specific", "s1", "dialysis", "clamp 4.0"),
    ]
    accepted, verdicts = gate.verify_batch(cands, lib, gate_cases, ex)
    acc_ids = {p.patch_id for p in accepted}
    assert acc_ids == {"p_good_u", "p_good_s1"}
    vmap = {v.patch_id: v for v in verdicts}
    assert vmap["p_harm_u"].accepted is False
    assert vmap["p_noise_u"].accepted is False
    assert all(v.non_routed_byte_identical for v in verdicts)

    new_lib, clog = apply_accepted_patches_sequentially(lib, accepted, gate_cases, ex)
    dist = new_lib.operator_distribution()
    assert dist["add_extraction_rule"]["universal"] == 1
    assert dist["add_differential_criterion"]["task_specific"] == 1
    assert len(clog) == 2


def test_router_oof_calibration_and_oracle_upper_bound():
    c_hat_high, top1, agree = compute_coverage_proxy([0.9, 0.85, 0.8], ["A", "A", "A"])
    c_hat_low, _, _ = compute_coverage_proxy([0.2, 0.15, 0.1], ["A", "B", "C"])
    assert c_hat_high > 0.85 and c_hat_low < 0.35

    c_hats = [0.85, 0.80, 0.75, 0.20, 0.15, 0.10]
    skill_sc = [0.40, 0.40, 0.40, 0.90, 0.90, 0.90]
    rag_sc = [0.95, 0.95, 0.95, 0.10, 0.10, 0.10]
    tau, info = TwoFactorInstanceRouter.calibrate_tau_oof(c_hats, skill_sc, rag_sc)
    assert 0.20 < tau <= 0.75
    res = evaluate_router_with_oracle(c_hats, skill_sc, rag_sc, tau_rag=tau)
    assert res["routed"] == pytest.approx(res["oracle_upper_bound"], abs=1e-6)
    assert res["routed"] > max(res["skill_only"], res["rag_only"])
    assert bh_fdr_adjust([0.001, 0.5, 0.9])[0] <= 0.01
