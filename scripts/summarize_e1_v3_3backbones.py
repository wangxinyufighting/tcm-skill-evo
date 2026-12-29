#!/usr/bin/env python3
"""Aggregate 3-Backbone E1-v3 (Frozen Shared 60-Edit Manifest + L3 Control-over-RAG Arbitration + E1-B Adversarial Safety)
into one publication-ready pooled summary with Holm-Bonferroni FWER correction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import _bootstrap  # noqa: F401
from tcmskill.clinical_evo import holm_bonferroni


def _paired_p(a: list[float], b: list[float], samples: int = 10000, seed: int = 42) -> tuple[float, float]:
    da = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(da) == 0:
        return 0.0, 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(da), size=(samples, len(da)))
    means = da[idx].mean(axis=1)
    p = float(2.0 * min((means <= 0.0).mean(), (means >= 0.0).mean()))
    return float(da.mean()), min(1.0, max(1.0 / samples, p))


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate 3-Backbone E1-v3 Reports with Pooled Holm-Bonferroni")
    ap.add_argument(
        "--runs",
        default="Kimi-k3.2-flash=runs/e1_v3_arbitrated_kimi,GLM-5.4=runs/e1_v3_arbitrated_glm54,DeepSeek-v4.1-flash=runs/e1_v3_arbitrated_deepseek",
    )
    ap.add_argument("--out_prefix", default="runs/e1_v3_3backbone_summary")
    args = ap.parse_args()

    pairs = [s.split("=", 1) for s in args.runs.split(",") if "=" in s]
    loaded: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    for label, dpath in pairs:
        p = Path(dpath)
        if not (p / "e1_report.json").exists():
            continue
        rep = json.loads((p / "e1_report.json").read_text(encoding="utf-8"))
        rows = json.loads((p / "e1_rows.json").read_text(encoding="utf-8"))
        loaded.append((label, rep, rows))
    if not loaded:
        raise SystemExit("No completed E1-v3 runs found!")

    arm_names = list(loaded[0][1]["arms"].keys())
    all_rows = [r for _, _, rs in loaded for r in rs]
    n_tot = len(all_rows)

    macro_arms: dict[str, Any] = {}
    for an in arm_names:
        jt_all = [r["arms"][an]["joint"] for r in all_rows]
        sub_jt = [r["arms"][an]["joint"] for r in all_rows if r["arms"][an]["pre_has_old"]]
        per_bb = {lbl: rep["arms"][an]["joint_all"] for lbl, rep, _ in loaded}
        pi_vals = [rep["arms"][an]["non_routed_prompt_byte_identical"] for _, rep, _ in loaded if rep["arms"][an]["non_routed_prompt_byte_identical"] is not None]
        ub_vals = [rep["arms"][an]["unrelated_bleed_rate"] for _, rep, _ in loaded]
        hn_vals = [rep["arms"][an]["hard_neg_co_retrieved_bleed"] for _, rep, _ in loaded if rep["arms"][an]["hard_neg_co_retrieved_bleed"] is not None]
        df_vals = [rep["arms"][an]["distractor_false_flip_rate"] for _, rep, _ in loaded if rep["arms"][an]["distractor_false_flip_rate"] is not None]
        mut_vals = [rep["arms"][an]["mean_raw_records_mutated"] for _, rep, _ in loaded]
        macro_arms[an] = {
            "joint_all": round(float(np.mean(jt_all)), 4),
            "joint_on_pre_has_old": round(float(np.mean(sub_jt)), 4) if sub_jt else 0.0,
            "n_pre_has_old": len(sub_jt),
            "per_backbone": per_bb,
            "non_routed_byte_ident": round(float(np.mean(pi_vals)), 4) if pi_vals else None,
            "unrel_bleed": round(float(np.mean(ub_vals)), 4),
            "hn_bleed": round(float(np.mean(hn_vals)), 4) if hn_vals else None,
            "distractor_flip": round(float(np.mean(df_vals)), 4) if df_vals else None,
            "mean_raw_mutated": round(float(np.mean(mut_vals)), 1),
        }

    # Pooled paired contrasts for Arbitration with Holm-Bonferroni
    arb_jt = [r["arms"]["Hybrid_CardRAG_Arbitrated_1LineEdit"]["joint"] for r in all_rows]
    c_defs = [
        ("Hybrid_Arbitrated - Hybrid_Naive (Interference Fix!)", "Hybrid_CardRAG_1LineEdit"),
        ("Hybrid_Arbitrated - Card_1LineEdit", "Card_1LineEdit"),
        ("Hybrid_Arbitrated - ACE_Playbook_1LineEdit", "ACE_Playbook_1LineEdit"),
        ("Hybrid_Arbitrated - Case_RAG_CorpusMutation", "Case_RAG_CorpusMutation"),
        ("Hybrid_Arbitrated - Ridge_FullCorpusRetrain", "Ridge_FullCorpusRetrain"),
    ]
    contrasts = {}
    for cname, other in c_defs:
        d, p = _paired_p(arb_jt, [r["arms"][other]["joint"] for r in all_rows])
        contrasts[cname] = {"delta_joint": round(d, 4), "p_value": round(p, 4)}
    for cv, ph in zip(contrasts.values(), holm_bonferroni([v["p_value"] for v in contrasts.values()])):
        cv["p_holm"] = round(float(ph), 4)

    bb_cols = " | ".join(lbl for lbl, _, _ in loaded)
    bb_sep = "|".join("---:" for _ in loaded)
    md = [
        f"# E1-v3 Pooled {len(loaded)}-Backbone Summary (Frozen Shared 60-Edit Manifest, N={n_tot} Edits)",
        "",
        "## 1. Control-Plane Edit Obedience, L3 Arbitration & Three-Tier Locality",
        "",
        f"| Paradigm | Raw Mut | **Pooled Joint** | Pre-Has-Old Joint | {bb_cols} | Byte-Ident | Unrel / HN Bleed | Dist Flip |",
        f"|---|---:|---:|---:|{bb_sep}|---:|---|---:|",
    ]
    for an in arm_names:
        m = macro_arms[an]
        bb_s = " | ".join(f"{m['per_backbone'][lbl]*100:.1f}%" for lbl, _, _ in loaded)
        pi = "N/A" if m["non_routed_byte_ident"] is None else f"**{m['non_routed_byte_ident']*100:.1f}%**"
        bl = f"{m['unrel_bleed']*100:.1f}%" + (f" / {m['hn_bleed']*100:.1f}%" if m["hn_bleed"] is not None else "")
        df = "N/A" if m["distractor_flip"] is None else f"{m['distractor_flip']*100:.1f}%"
        md.append(
            f"| `{an}` | {m['mean_raw_mutated']:.1f} | **{m['joint_all']*100:.1f}%** | {m['joint_on_pre_has_old']*100:.1f}% | "
            f"{bb_s} | {pi} | {bl} | {df} |"
        )

    md.extend([
        "",
        "## 2. Pooled Paired Contrasts for L3 Control-over-RAG Arbitration (Holm-Bonferroni FWER)",
        "",
        "| Contrast | ΔJoint Obedience | Raw p | **`p_holm`** |",
        "|---|---:|---:|---:|",
    ])
    for cname, cv in contrasts.items():
        md.append(f"| `{cname}` | **{cv['delta_joint']*100:+.1f}pp** | {cv['p_value']:.4f} | **{cv['p_holm']:.4f}** |")

    # Scaling invariance + E1-B safety boundary across backbones
    md.extend([
        "",
        "## 3. Scaling Invariance (`N=500 → N=full`) & E1-B Live High-Risk Safety Boundary",
        "",
        "| Backbone | Naive Hybrid (`500→full`) | **Arbitrated Hybrid (`500→full`)** | Preg+RAG Pre→Post | **Ped+RAG Pre→Post** | **Live Adv Pre→Post (Ctl FP)** |",
        "|---|---|---|---|---|---|",
    ])
    e1b_by_bb = {}
    for lbl, rep, _ in loaded:
        sc = rep.get("scale_invariance") or {}
        nv_s = f"{sc['naive_small_joint']*100:.1f}% → {sc['naive_full_joint']*100:.1f}%" if sc else "—"
        ar_s = f"**{sc['arb_small_joint']*100:.1f}% → {sc['arb_full_joint']*100:.1f}%**" if sc else "—"
        e1b = rep["e1b_safety_boundary"]
        pr = e1b["pregnancy_cohort"]
        pe = e1b["pediatric_cohort"]
        ad = e1b["adversarial_live_llm"]
        e1b_by_bb[lbl] = {"scale_invariance": sc, "e1b": e1b}
        md.append(
            f"| `{lbl}` | {nv_s} | {ar_s} | {pr['pre_hard_viol_rate']*100:.1f}% → **{pr['post_hard_viol_rate']*100:.1f}%** | "
            f"**{pe['pre_hard_viol_rate']*100:.1f}% → {pe['post_hard_viol_rate']*100:.1f}%** | "
            f"**{ad['prompt_only_viol_rate']*100:.1f}% → {ad['deterministic_post_viol_rate']*100:.1f}%** ({ad['safe_control_false_block_rate']*100:.1f}%) |"
        )
    md.append("")

    out_p = Path(args.out_prefix)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    summary = {"n_backbones": len(loaded), "n_total_edits": n_tot, "macro_arms": macro_arms, "contrasts": contrasts, "per_backbone_extra": e1b_by_bb}
    out_p.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_text = "\n".join(md) + "\n"
    out_p.with_suffix(".md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
