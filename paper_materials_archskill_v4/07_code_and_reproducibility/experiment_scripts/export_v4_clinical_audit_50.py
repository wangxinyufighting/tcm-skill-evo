"""Export Stratified 50-Case Blind Clinical Audit Packet from Gancao-EMR Blind Test (Part 3).

Stratifies 50 cases across all 10 physicians (5 cases/doctor) from the sealed 1,000-case
Gancao-EMR canonical blind test according to cross-family LLM judge (`kimi-k3.2-flash`)
agreement/disagreement between ArchSkill v4 (RSME) and Case-RAG-5:
  - Stratum A (Both High / Equivalent): 10 cases (1/doc)
  - Stratum B (Judge Favors RSME v4):   15 cases (1-2/doc) — audits whether v4 wins are clinically sound
  - Stratum C (Judge Favors Case-RAG-5):10 cases (1/doc)   — audits v4 failure modes
  - Stratum D (Borderline / Split S vs T): 10 cases (1/doc) — audits judge calibration in gray zones
  - Stratum E (Both Low / Non-Equiv):    5 cases (0-1/doc) — audits judge false-negative strictness

Blinding protocol:
  - Within each case, the two candidate outputs (`archskill_v4` vs `case_rag_5`) are
    randomly assigned to `System A` and `System B` (deterministic seed=42), stripping
    all method names, card IDs, and LLM judge scores from the physician review files.
  - Exports:
      1. `clinical_audit_50_blind_worksheet.csv` (UTF-8-SIG for Excel, ready for TCM physicians)
      2. `clinical_audit_50_blind_packet.md`     (Printable clinical casebook with rubric)
      3. `clinical_audit_50_sealed_key.json`     (Kept separate from physicians; maps A/B -> arm + judge scores)
      4. `clinical_audit_50_manifest.json`       (Strata & doctor distribution summary)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rskill.data import HerbNormalizer, apply_saved_splits, assert_split_isolation, load_gancao_emr
from rskill.s2 import engine
from rskill.s3.archskill_v3_llm import clean

BLIND_DIR = ROOT / "runs" / "scaling_v4" / "v4_3_canonical_blind_test"
OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_5_reviewer_diagnostics" / "clinical_audit_50"


def _avg_score(j_entry: dict[str, Any]) -> float:
    return 0.5 * (float(j_entry["syndrome"]["score"]) + float(j_entry["treatment"]["score"]))


def _classify_stratum(j_v4: dict[str, Any], j_rag: dict[str, Any]) -> str:
    s_v4 = _avg_score(j_v4)
    s_rag = _avg_score(j_rag)
    eq_v4_s, eq_v4_t = bool(j_v4["syndrome"]["equivalent"]), bool(j_v4["treatment"]["equivalent"])
    eq_r_s, eq_r_t = bool(j_rag["syndrome"]["equivalent"]), bool(j_rag["treatment"]["equivalent"])

    if (eq_v4_s or eq_v4_t) and (eq_r_s or eq_r_t) and min(s_v4, s_rag) >= 0.55:
        return "A_both_high_agree"
    if (s_v4 - s_rag) >= 0.25 and (eq_v4_s or eq_v4_t or s_v4 >= 0.60):
        return "B_judge_favors_v4"
    if (s_rag - s_v4) >= 0.20 and (eq_r_s or eq_r_t or s_rag >= 0.55):
        return "C_judge_favors_rag"
    if max(s_v4, s_rag) <= 0.30 and (not eq_v4_s) and (not eq_v4_t) and (not eq_r_s) and (not eq_r_t):
        return "E_both_low_agree"
    return "D_borderline_or_split"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # Load canonical test inputs & rationale golds (doctor-authored gold syndrome/treatment)
    cases, golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    assert_split_isolation(splits)
    case_by_id = {c.case_id: c for c in splits["test"]}
    gold_by_id = {cid: g for cid, g in golds.items() if cid in case_by_id}

    # Load sealed blind test predictions and cross-family judge scores
    v4_preds = {r["case_id"]: r for r in engine.read_jsonl(BLIND_DIR / "archskill_v4_predictions.jsonl")}
    rag_preds = {r["case_id"]: r for r in engine.read_jsonl(BLIND_DIR / "case_rag_5_predictions.jsonl")}
    judge = json.loads((BLIND_DIR / "judge_blind_1k.json").read_text(encoding="utf-8"))

    ids = sorted(set(v4_preds) & set(rag_preds) & set(judge["archskill_v4"]) & set(judge["case_rag_5"]))
    if len(ids) != 1000:
        raise RuntimeError(f"Expected 1000 blind test cases, found {len(ids)}")

    # Bucket all 1,000 cases by (stratum, doctor_id)
    buckets: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    stratum_counts = Counter()
    for cid in ids:
        st = _classify_stratum(judge["archskill_v4"][cid], judge["case_rag_5"][cid])
        doc = case_by_id[cid].doctor_id
        buckets[st][doc].append(cid)
        stratum_counts[st] += 1

    doctors = sorted({case_by_id[cid].doctor_id for cid in ids})
    targets = {
        "A_both_high_agree": 10,
        "B_judge_favors_v4": 15,
        "C_judge_favors_rag": 10,
        "D_borderline_or_split": 10,
        "E_both_low_agree": 5,
    }

    rng = random.Random(42)
    selected: list[tuple[str, str]] = []  # (stratum, cid)
    doc_load = Counter()
    used: set[str] = set()

    # Round-robin across doctors to achieve balanced 5 cases/doctor (total 50)
    for st, quota in targets.items():
        picked = 0
        # Sort doctors by current load ascending, then shuffle ties deterministically
        for _pass in range(3):
            if picked >= quota:
                break
            doc_order = sorted(doctors, key=lambda d: (doc_load[d], rng.random()))
            for doc in doc_order:
                if picked >= quota or doc_load[doc] >= 5:
                    continue
                pool = [cid for cid in buckets[st][doc] if cid not in used]
                if not pool:
                    continue
                rng.shuffle(pool)
                cid = pool[0]
                selected.append((st, cid))
                used.add(cid)
                doc_load[doc] += 1
                picked += 1
        # Fallback if a stratum is sparse for remaining doctors
        if picked < quota:
            rem = [cid for d in doctors for cid in buckets[st][d] if cid not in used]
            rng.shuffle(rem)
            for cid in rem[: quota - picked]:
                selected.append((st, cid))
                used.add(cid)
                doc_load[case_by_id[cid].doctor_id] += 1
                picked += 1

    # Deterministic blinded presentation order & A/B randomization
    rng.shuffle(selected)

    key_records = []
    csv_rows = []
    md_lines = [
        "# Gancao-EMR 盲测 50 例中医临床理法参考引导双盲评审手册（Reference-Guided Double-Blind Clinical Audit）",
        "",
        "## 评审说明（供执业中医师使用）",
        "",
        "本手册采用**参考引导双盲临床审计（Reference-Guided Double-Blind Audit）**协议，从 1,000 例独立盲测电子病历中按分层抽样抽取 **50 例**（覆盖全部 10 位医师，每位医师严格 5 例）。",
        "每例提供：**脱敏患者四诊病历**、**原诊医师参考证候/治法/处方**，以及两套匿名系统的理法与处方输出（**系统 A** 与 **系统 B**，每例内部随机打乱顺序，审评全程双盲）。",
        "",
        "> **多医师一致性（IAA）建议**：若条件允许，建议由 **2 位执业中医师**对至少前 **15–20 例（`AUDIT_01`–`AUDIT_20`）** 独立盲评，配套脚本 `score_v4_clinical_audit.py --csv2 ...` 将自动计算医师间一致性（IAA $\\kappa / \\rho$）及 **Horvitz-Thompson 分层逆概率加权（IPW）总体无偏估计**。",
        "",
        "### 评分量表（请在配套表格 `clinical_audit_50_blind_worksheet.csv` 中填写）",
        "1. **证候临床正确性（1–5分）**：`5=完全等价/临床准确`，`4=主证准确兼证微差`，`3=部分相关但漏主证`，`2=偏离较大`，`1=完全错误或矛盾`。",
        "2. **治法临床正确性（1–5分）**：`5=治法精准贴合`，`4=核心治法一致`，`3=仅部分相关`，`2=偏离较大`，`1=明显不当`。",
        "3. **病历忠实度（1–5分）**：理法与配伍是否忠实基于患者四诊表现，有无无中生有/明显违背病机。",
        "4. **证候/治法临床等价判定（0/1）**：与原诊医师参考理法在临床上是否实质等价（`1=等价，0=不等价`）。",
        "5. **理法综合偏好（A / B / Tie）**：综合辨证准确度、治法贴合度与理法方药一致性，更认可哪套系统。",
        "",
        "---",
        "",
    ]

    for idx, (st, cid) in enumerate(selected, 1):
        audit_id = f"AUDIT_{idx:02d}"
        c = case_by_id[cid]
        g = gold_by_id.get(cid)
        gold_syn = list(getattr(g, "syndrome", ()) or ())
        gold_trt = list(getattr(g, "treatment", ()) or ())
        gold_herbs = list(getattr(g, "herbs", ()) or ())

        flip = rng.random() < 0.5
        arm_a = "case_rag_5" if flip else "archskill_v4"
        arm_b = "archskill_v4" if flip else "case_rag_5"
        pa = rag_preds[cid] if arm_a == "case_rag_5" else v4_preds[cid]
        pb = rag_preds[cid] if arm_b == "case_rag_5" else v4_preds[cid]

        pt_text = clean(c.text)
        fmt_l = lambda xs: "、".join(str(x) for x in xs) if xs else "（无）"

        key_records.append({
            "audit_id": audit_id,
            "case_id": cid,
            "doctor_id": c.doctor_id,
            "stratum": st,
            "system_a_arm": arm_a,
            "system_b_arm": arm_b,
            "judge_v4": judge["archskill_v4"][cid],
            "judge_rag": judge["case_rag_5"][cid],
        })

        csv_rows.append({
            "audit_id": audit_id,
            "patient_text": pt_text,
            "gold_syndrome": fmt_l(gold_syn),
            "gold_treatment": fmt_l(gold_trt),
            "gold_herbs": fmt_l(gold_herbs),
            "sysA_syndrome": fmt_l(pa.get("syndrome", [])),
            "sysA_treatment": fmt_l(pa.get("treatment", [])),
            "sysA_formula": str(pa.get("formula", "")),
            "sysA_herbs": fmt_l(pa.get("herbs", [])),
            "sysA_reasoning": str(pa.get("reasoning", "")),
            "sysB_syndrome": fmt_l(pb.get("syndrome", [])),
            "sysB_treatment": fmt_l(pb.get("treatment", [])),
            "sysB_formula": str(pb.get("formula", "")),
            "sysB_herbs": fmt_l(pb.get("herbs", [])),
            "sysB_reasoning": str(pb.get("reasoning", "")),
            # Blank columns for licensed TCM physician annotation:
            "doc_sysA_syn_1to5": "",
            "doc_sysA_trt_1to5": "",
            "doc_sysA_faithful_1to5": "",
            "doc_sysA_syn_equiv_0or1": "",
            "doc_sysA_trt_equiv_0or1": "",
            "doc_sysB_syn_1to5": "",
            "doc_sysB_trt_1to5": "",
            "doc_sysB_faithful_1to5": "",
            "doc_sysB_syn_equiv_0or1": "",
            "doc_sysB_trt_equiv_0or1": "",
            "doc_pref_A_B_Tie": "",
            "doc_notes": "",
        })

        md_lines += [
            f"## {audit_id}",
            "",
            f"- **患者四诊病历**：{pt_text}",
            f"- **原诊医师参考**：证候：`{fmt_l(gold_syn)}`｜治法：`{fmt_l(gold_trt)}`｜处方：`{fmt_l(gold_herbs)}`",
            "",
            f"**【系统 A】**",
            f"- 证候：`{fmt_l(pa.get('syndrome', []))}`｜治法：`{fmt_l(pa.get('treatment', []))}`｜方义：`{pa.get('formula', '')}`",
            f"- 处方：`{fmt_l(pa.get('herbs', []))}`",
            f"- 理由：{pa.get('reasoning', '')}",
            "",
            f"**【系统 B】**",
            f"- 证候：`{fmt_l(pb.get('syndrome', []))}`｜治法：`{fmt_l(pb.get('treatment', []))}`｜方义：`{pb.get('formula', '')}`",
            f"- 处方：`{fmt_l(pb.get('herbs', []))}`",
            f"- 理由：{pb.get('reasoning', '')}",
            "",
            "---",
            "",
        ]

    # Write blind CSV (UTF-8-SIG for Windows Excel compatibility)
    csv_path = OUT_DIR / "clinical_audit_50_blind_worksheet.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    (OUT_DIR / "clinical_audit_50_blind_packet.md").write_text("\n".join(md_lines), encoding="utf-8")
    engine.atomic_write_json(OUT_DIR / "clinical_audit_50_sealed_key.json", {
        "warning": "KEEP SEPARATE FROM BLINDED PHYSICIAN REVIEWERS UNTIL ALL 50 CASES ARE SCORED",
        "seed": 42,
        "arms": ["archskill_v4", "case_rag_5"],
        "records": key_records,
    })

    manifest = {
        "n_cases": len(selected),
        "population_stratum_counts_1k": dict(stratum_counts),
        "sampled_stratum_counts": dict(Counter(st for st, _ in selected)),
        "sampled_doctor_counts": dict(sorted(doc_load.items())),
        "a_is_v4_count": sum(1 for r in key_records if r["system_a_arm"] == "archskill_v4"),
        "b_is_v4_count": sum(1 for r in key_records if r["system_b_arm"] == "archskill_v4"),
        "files": {
            "blind_worksheet_csv": str(csv_path),
            "blind_packet_md": str(OUT_DIR / "clinical_audit_50_blind_packet.md"),
            "sealed_key_json": str(OUT_DIR / "clinical_audit_50_sealed_key.json"),
        },
    }
    engine.atomic_write_json(OUT_DIR / "clinical_audit_50_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
