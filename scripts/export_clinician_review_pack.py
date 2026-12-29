#!/usr/bin/env python3
"""Offline ($0) Clinician Blind-Review Pack Exporter (Closure #3 + B1 Formula Verification Queue).

Exports an expert-auditable package ready for TCM physician blind review:
  1. `l2_promoted_skills_review.md` & `.csv`: Promoted L2 Compositional Residual Skills (BH-FDR q=0.15)
     across the 3 primary PTM departments, showing trigger cue (5-bucket typed, 0 population/verb leaks),
     support `n/N`, promote/suppress discrete grades (0 harmonizers in `strong`), and safety disclosures.
  2. `classic_formula_review_queue.md` & `.csv`: Strictly verified classical formula attributions with
     authoritative treatise `source`, lead-herb presence, specific overlap, and coverage % (fixes B1!).
  3. `readability_summary.json`: Independent clinical hygiene audit across both artifacts.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import audit_card_clinical_readability as A
from tcmskill.clinical_evo import (
    CanonicalSymptomExtractor,
    DeterministicSafetyLayer,
    PRIMARY_DEPARTMENTS,
    load_ptm_partitioned,
)
from tcmskill.clinical_evo.compositional import (
    HARMONIZER_ENVOY_HERBS,
    TypedClinicalExtractor,
    fit_fdr_compositional_residual_skills,
    fit_morpheme_fdr_compositional_skills,
)
from tcmskill.clinical_evo.gate import compile_text_only_clinical_cards


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Clinician Blind-Review Pack for L2 Promoted Skills & Classic Formulas")
    ap.add_argument("--depts", default=",".join(PRIMARY_DEPARTMENTS))
    ap.add_argument("--top_skills_per_dept", type=int, default=20)
    ap.add_argument("--fdr_q", type=float, default=0.15)
    ap.add_argument("--mode", choices=["static_fdr", "morpheme_fdr"], default="morpheme_fdr")
    ap.add_argument("--out", default="runs/clinician_review_pack")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    depts = [d.strip() for d in args.depts.split(",") if d.strip()]

    base_ext = CanonicalSymptomExtractor()
    typed_ext = TypedClinicalExtractor(base_ext, include_morphemes=(args.mode == "morpheme_fdr"))
    safety = DeterministicSafetyLayer(substitute_endangered=True)
    aud_lex = A.load_canonical_tcm_symptom_lexicon()
    aud_skb = A.load_safety_kb()
    aud_inc = A.load_incompatibility_checker()

    skill_rows: list[dict[str, Any]] = []
    formula_rows: list[dict[str, Any]] = []
    dept_stats: list[dict[str, Any]] = []

    skill_md = [
        "# 中医临床专家盲审表（A）：L2 组合式残差临床技能（BH-FDR 独立留出集晋升）",
        "",
        f"> **抽检规范**：以下规则均由纯文本/五类规范证候特征从 `PTM` 训练集挖掘，并经 `text_key` 严格隔离的 25% 独立留出集 + Benjamini-Hochberg FDR (`q={args.fdr_q}`) 验收晋升。硬约束：甘草/生姜/大枣/粳米禁入强推（`strong`）位；十八反/十九畏、马兜铃酸及濒危禁用药零入库。",
        "> **医师评分说明**（请对每条技能独立勾选 1–5 分）：`临床合理性 (1–5)`、`证药契合度 (1–5)`、`是否可直接签字启用 (是/需微调/否)`、`修订批注`。",
        "",
    ]
    form_md = [
        "# 中医临床专家盲审表（B）：经典类方出处与核心药味核验队列（B1 闭环）",
        "",
        "> **核验规范**：所有经典类方均强制命中主君药且特定药味覆盖率 `≥50%`，同时记录权威古籍出处、实际重叠数与安全警示；未达标簇统一保留为规范治法经验证名（不强行冠名）。",
        "",
        "| 卡号 | 科室 | 证名（归属类方） | 权威出处 | 核心君臣佐使 | 特异药重叠 | 覆盖率 | 安全禁忌披露 | 专家核验 (认可/改经验方/修正方名) |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]

    for dept in depts:
        part = load_ptm_partitioned(department=dept, dedup_test_mode="desc_dup")
        tr = part["train"]
        if args.mode == "morpheme_fdr":
            lib, st = fit_morpheme_fdr_compositional_skills(
                tr, department=dept, typed_extractor=typed_ext, safety=safety,
                min_sup=10, max_skills=400, fdr_q=args.fdr_q, seed=42,
            )
        else:
            lib, st = fit_fdr_compositional_residual_skills(
                tr, department=dept, typed_extractor=typed_ext, safety=safety,
                min_sup=10, max_skills=240, fdr_q=args.fdr_q, seed=42,
            )
        cards = compile_text_only_clinical_cards(
            tr, department=dept, symptom_extractor=base_ext, safety_layer=safety,
            n_clusters=16, min_cluster_n=12, seed=42,
        )
        aud = A.audit_tcm_library({"clinical_cards": [c.to_audit_dict() for c in cards]}, dept, canonical_lex=aud_lex, safety_kb=aud_skb, incompat=aud_inc)

        # Deduplicate promoted skills by cue_key (keep strongest/highest-support entry per cue for clinician readability)
        seen_cues: set[str] = set()
        picked = []
        for sk in sorted(lib.skills, key=lambda s: (-sum(3 if g in ("jun_strong", "strong") else (2 if g == "chen_strong" else 1) for _, g in s.promote), -s.support, s.skill_id)):
            if sk.cue_key in seen_cues:
                continue
            seen_cues.add(sk.cue_key)
            picked.append(sk)
            if len(picked) >= args.top_skills_per_dept:
                break

        skill_md.extend([
            f"## {dept}（候选 `{st['n_candidates']}` → BH-FDR 晋升 `{st['n_promoted_fdr']}` 条，抽检前 `{len(picked)}` 条）",
            "",
            "| 编号 | 触发证候/征象（五类规范词） | 训练支持 | 推荐加用（强/中） | 建议避用/减用 | 安全警示 | 合理性(1-5) | 签字(是/改/否) |",
            "|---|---|---:|---|---|---|---|---|",
        ])
        for sk in picked:
            prom_h = [h for h, _ in sk.promote]
            assert not any(h in HARMONIZER_ENVOY_HERBS and g in ("strong", "jun_strong") for h, g in sk.promote)
            sw = safety.soft_warnings_for_herbs(prom_h)
            sw_short = "；".join(s.split(":", 1)[0] for s in sw[:2]) if sw else "无高危警示"
            tier_zh = {"jun_strong": "君推", "strong": "强", "chen_strong": "臣推", "zuo_mod": "佐推", "moderate": "中"}
            supp_zh = {"suppress_2": "忌", "suppress": "避", "caution_1": "慎", "caution": "慎"}
            prom_s = "、".join(f"{h}({tier_zh.get(g, '中')})" for h, g in sk.promote) or "—"
            supp_s = "、".join(f"{h}({supp_zh.get(g, '慎')})" for h, g in sk.suppress) or "—"
            skill_md.append(
                f"| `{sk.skill_id}` | `{sk.cue_readable}` | n={sk.support}/{st['n_fit']} | {prom_s} | {supp_s} | {sw_short} | ___ | ___ |"
            )
            skill_rows.append({
                "skill_id": sk.skill_id,
                "department": dept,
                "cue_key": sk.cue_key,
                "support": f"{sk.support}/{st['n_fit']}",
                "promote": prom_s,
                "suppress": supp_s,
                "safety_notes": sw_short,
                "clinician_score_1_5": "",
                "signoff_yes_edit_no": "",
                "clinician_comment": "",
            })
        skill_md.append("")

        for c in cards:
            ev = c.body.evidence
            herbs_s = f"君:{'、'.join(c.body.jun_herbs)} | 臣:{'、'.join(c.body.chen_herbs)}"
            if c.body.zuoshi_herbs:
                herbs_s += f" | 佐使:{'、'.join(c.body.zuoshi_herbs)}"
            sw_s = "；".join(x.split(":", 1)[0] for x in c.body.contraindications[:2]) or "无"
            ov_s = f"{ev.get('classic_overlap', 0)}/{ev.get('classic_total_specific', 0)}" if ev.get("classic_formula") != "empirical_syndrome" else "—"
            cov_s = f"{ev.get('classic_coverage_pct', 0)}%" if ev.get("classic_formula") != "empirical_syndrome" else "经验方"
            form_md.append(
                f"| `{c.card_id}` | {dept} | {c.body.syndrome_name} | {ev.get('classic_source', 'empirical_ptm')} | "
                f"{herbs_s} | {ov_s} | {cov_s} | {sw_s} | ___ |"
            )
            formula_rows.append({
                "card_id": c.card_id,
                "department": dept,
                "syndrome_name": c.body.syndrome_name,
                "classic_formula": ev.get("classic_formula", ""),
                "classic_source": ev.get("classic_source", ""),
                "overlap": ov_s,
                "coverage_pct": cov_s,
                "core_herbs": herbs_s,
                "safety_disclosure": sw_s,
                "expert_verdict": "",
                "expert_notes": "",
            })

        dept_stats.append({
            "department": dept,
            "l2_fdr_stats": st,
            "n_exported_skills": len(picked),
            "card_hygiene_audit": {
                "n_cards": aud["n_cards"],
                "pop_or_disease_leak_rate": aud["anchors"]["population_or_disease_leak_rate"],
                "verb_leak_rate": aud["anchors"]["treatment_verb_leak_rate"],
                "harmonizer_in_jun_rate": aud["clinical_hygiene"]["harmonizer_in_jun_rate"],
                "classic_verified_ge50": f"{aud['clinical_hygiene']['classic_verified_ge50_cards']}/{aud['clinical_hygiene']['classic_named_cards']}",
                "safety_disclosure_rate": aud["safety"]["safety_disclosure_rate"],
            },
        })

    (out_dir / "l2_promoted_skills_review.md").write_text("\n".join(skill_md) + "\n", encoding="utf-8")
    (out_dir / "classic_formula_review_queue.md").write_text("\n".join(form_md) + "\n", encoding="utf-8")
    with (out_dir / "l2_promoted_skills_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(skill_rows[0].keys()))
        w.writeheader()
        w.writerows(skill_rows)
    with (out_dir / "classic_formula_review_queue.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(formula_rows[0].keys()))
        w.writeheader()
        w.writerows(formula_rows)
    (out_dir / "readability_summary.json").write_text(json.dumps(dept_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported clinician review pack to {out_dir}: {len(skill_rows)} L2 skills, {len(formula_rows)} cards.")
    for ds in dept_stats:
        print(" ", ds["department"], ds["l2_fdr_stats"], ds["card_hygiene_audit"])


if __name__ == "__main__":
    main()
