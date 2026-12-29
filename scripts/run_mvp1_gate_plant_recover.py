#!/usr/bin/env python3
"""MVP-1: Plant-and-Recover Gate Precision/Recall, Within-Val Label Permutation Null,
Locality Theorem Verification, and Readability Audit on Newly Compiled Clinical Cards.

Zero LLM calls, deterministic, runs across the 3 primary disjoint departments
(or all 8 disjoint departments via `--all_depts`).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import audit_card_clinical_readability as AUDIT
from tcmskill.clinical_evo import (
    ALL_DISJOINT_DEPARTMENTS,
    PRIMARY_DEPARTMENTS,
    CanonicalSymptomExtractor,
    DeterministicSafetyLayer,
    DisjointEditGate,
    PlantAndRecoverBenchmark,
    load_ptm_partitioned,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="MVP-1: Plant-and-Recover Gate & Locality Benchmark")
    parser.add_argument("--all_depts", action="store_true", help="Run all 8 mutually exclusive departments instead of 3 primary")
    parser.add_argument("--n_per_class", type=int, default=12)
    parser.add_argument("--n_label_perms", type=int, default=15)
    parser.add_argument("--min_delta_p5", type=float, default=0.015)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--out", default="runs/mvp1_gate_plant_recover")
    args = parser.parse_args()

    depts = list(ALL_DISJOINT_DEPARTMENTS) if args.all_depts else list(PRIMARY_DEPARTMENTS)
    extractor = CanonicalSymptomExtractor()
    safety = DeterministicSafetyLayer()
    aud_lex = AUDIT.load_canonical_tcm_symptom_lexicon()
    aud_skb = AUDIT.load_safety_kb()
    aud_inc = AUDIT.load_incompatibility_checker()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dept_results = []
    md_lines = [
        "# MVP-1: Disjoint Gate Plant-and-Recover, Label-Permutation Null & Locality Audit",
        "",
        f"> Settings: `min_delta_p5={args.min_delta_p5}`, `alpha={args.alpha}`, `n_per_class={args.n_per_class}`, `n_label_perms={args.n_label_perms}`, same-department frequency-matched sibling swaps.",
        "",
        "## 1. Gate Precision / Recall & Empirical Null False-Acceptance",
        "",
        "| Department | Cards | Planted (×4) | Precision | Recall | F1 | Cal-Prec/Rec (`null_p95`) | Unsafe Reject | Perm-Null FAR | Null Δ p95 | Power Note |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]

    loc_lines = [
        "",
        "## 2. Architectural Locality Verification (Content vs Structural Edits)",
        "",
        "| Department | Edit Class | Op Type | Routing Fingerprint Unchanged | Non-Routed Prompt Byte-Identical | Routing Shift Rate |",
        "|---|---|---|:---:|---:|---:|",
    ]

    read_lines = [
        "",
        "## 3. Clinical Readability & Safety Audit of Newly Compiled Cards",
        "",
        "| Department | Cards | Size (KB) | Pop/Dis Leak | Verb Leak | LowSup(<25%) | Harm-in-Jun | Classic (≥50%) | Safety Disclosure |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for dept in depts:
        part = load_ptm_partitioned(department=dept, dedup_test_mode="desc_dup")
        tr = part["train"]
        hfreq = collections.Counter(h for c in tr for h in safety.normalizer.normalize_list(c["herbs"]))
        fallback = [h for h, _ in hfreq.most_common(10)]
        gate = DisjointEditGate(
            symptom_extractor=extractor,
            safety_layer=safety,
            fallback_herbs=fallback,
            abstain_threshold=0.20,
            top_k=3,
            min_affected=4,
            min_delta_p5=args.min_delta_p5,
            alpha=args.alpha,
            n_perm=1000,
            seed=42,
        )
        bench = PlantAndRecoverBenchmark(symptom_extractor=extractor, safety_layer=safety, gate=gate, seed=42)
        res = bench.run(tr, department=dept, n_per_class=args.n_per_class, n_label_perms=args.n_label_perms)

        # Save compiled cards and run offline clinical readability audit on them!
        cards_json = res.pop("compiled_cards_audit_format")
        (out_dir / f"cards_{dept}.json").write_text(
            json.dumps(cards_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        read_res = AUDIT.audit_tcm_library(
            cards_json, f"ClinicalEvo_{dept}", canonical_lex=aud_lex, safety_kb=aud_skb, incompat=aud_inc
        )
        res["readability_audit"] = read_res
        dept_results.append(res)

        gm = res["gate_metrics"]
        cm = res["null_p95_calibrated_gate_metrics"]
        pn = res["within_val_label_permutation_null"]
        pa = res["power_audit"]
        pnote = f"UNDERPOWERED (med_aff={pa['median_beneficial_n_affected']})" if pa["underpowered"] else f"ok (med_aff={pa['median_beneficial_n_affected']})"
        md_lines.append(
            f"| `{dept}` | {res['n_compiled_cards']} | {res['n_eligible_cards_planted']}×4 | "
            f"**{gm['precision']*100:.1f}%** | **{gm['recall']*100:.1f}%** | **{gm['f1']*100:.1f}%** | "
            f"**{cm['precision']*100:.1f}% / {cm['recall']*100:.1f}%** (fp={cm['fp_all']}) | "
            f"**{gm['unsafe_rejection_rate']*100:.1f}%** | **{pn['null_false_acceptance_rate']*100:.2f}%** | {pn['null_delta_p95']:+.4f} | {pnote} |"
        )
        for la in res["locality_audits"]:
            loc_lines.append(
                f"| `{dept}` | `{la['edit_class']}` | `{la['op_type']}` | "
                f"{'YES' if la['routing_fingerprint_unchanged'] else 'NO'} | "
                f"**{la['non_routed_prompt_byte_identical_rate']*100:.2f}%** | {la['routing_boundary_shift_rate']*100:.2f}% |"
            )
        ra = read_res["anchors"]
        ch = read_res["clinical_hygiene"]
        rf = read_res["safety"]
        read_lines.append(
            f"| `{dept}` | {read_res['n_cards']} | {read_res['size_kb']:.1f} | "
            f"**{ra['population_or_disease_leak_rate']*100:.1f}%** | **{ra['treatment_verb_leak_rate']*100:.1f}%** | "
            f"**{ra['low_support_lt25_rate']*100:.1f}%** | **{ch['harmonizer_in_jun_rate']*100:.1f}%** | "
            f"{ch['classic_verified_ge50_cards']}/{ch['classic_named_cards']} | **{rf['safety_disclosure_rate']*100:.1f}%** |"
        )

    md = "\n".join(md_lines + loc_lines + read_lines) + "\n"
    (out_dir / "mvp1_report.json").write_text(json.dumps(dept_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "mvp1_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
