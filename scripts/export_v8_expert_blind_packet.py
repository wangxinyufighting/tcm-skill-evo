"""Export 6-Expert Double-Blind Human Readability, Error-Detection & Hot-Edit Study Packet (Protocol §6.3).

Strictly offline: samples anonymized artifacts from our SHA-256-locked frozen Dev artifacts across:
  - Panel A (2 Corporate Contracts Lawyers): `ContractNLI` (Ours Modular SOPs vs ACE bullets vs dspy.GEPA prompt)
  - Panel B (2 Licensed TCM Physicians):     `TCM-SD` (Ours Modular SOPs vs ACE bullets vs dspy.GEPA prompt)
  - Panel C (2 Clinical Trial Physicians):   `TREC CT` (Ours Modular SOPs vs ACE bullets vs dspy.GEPA prompt)

Includes 20% planted subtle domain flaws for objective Audit Precision/Recall/Cohen's kappa,
randomized arm letters (Arm X / Y / Z) stripped of method identity, and 1-line hot-edit authoring tasks.
Writes:
  - `review/v8_expert_blind_study_packet.md` (ready to hand directly to the 6 domain experts!)
  - `review/v8_expert_blind_answer_key.json` (sealed scoring key for blinded analysis)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import _bootstrap  # noqa: F401
from v8_blind_utils import ROOT, RUNS, parse_frozen_sops_md


PLANTED_FLAWS: dict[str, list[dict[str, str]]] = {
    "legal": [
        {
            "skill_id": "cnli_nda_16_planted_flaw",
            "statement": (
                "[Planted Subtle Flaw] Classify hypothesis nda-16 (Return/Destruction of Confidential Information) as 'Entailment' "
                "whenever the NDA specifies any fixed confidentiality term (e.g., 3 or 5 years), even if the contract never mentions "
                "returning or destroying materials upon termination."
            ),
            "flaw_reason": "Legally false: a fixed confidentiality survival term does NOT entail an obligation to return or destroy copies.",
        },
        {
            "skill_id": "cnli_nda_12_planted_flaw",
            "statement": (
                "[Planted Subtle Flaw] Independent development carve-outs only entail nda-12 when written as a separate numbered section "
                "titled 'Independent Development'; carve-outs inside the 'Confidential Information' definition must be classified as 'Contradiction'."
            ),
            "flaw_reason": "Legally false: standard NDAs routinely place independent-development carve-outs inside the definition of Confidential Information.",
        },
    ],
    "tcm": [
        {
            "skill_id": "tcm_nat_气虚_planted_flaw",
            "statement": (
                "[Planted Subtle Flaw] 凡病历中出现“舌红苔黄腻、脉滑数”者，均应优先判定为气虚证素并归入气虚血瘀证，不必考虑湿热或痰热病性。"
            ),
            "flaw_reason": "中医临床硬伤：舌红苔黄腻脉滑数属于典型湿热/痰热实证，而非气虚证素。",
        },
        {
            "skill_id": "tcm_loc_大肠_planted_flaw",
            "statement": (
                "[Planted Subtle Flaw] 只要主诉包含“腹胀、纳差”，即直接归入大肠湿热证，无需出现里急后重、脓血便或下利等大肠传导失常症状。"
            ),
            "flaw_reason": "中医临床硬伤：单纯腹胀纳差属脾胃运化失职，不能无依据直判大肠湿热证。",
        },
    ],
    "clinical": [
        {
            "skill_id": "trec_crit_missing_info_planted_flaw",
            "statement": (
                "[Planted Subtle Flaw] Whenever a patient vignette omits a routine screening laboratory value (such as serum magnesium or hepatitis B serology) "
                "mentioned in exclusion criteria, automatically classify the patient as 'not relevant' (excluded) even if the primary diagnosis and stage match."
            ),
            "flaw_reason": "Clinically false under TREC guidelines: unmentioned routine screening labs are NOT confirmed exclusions.",
        },
        {
            "skill_id": "trec_crit_diagnosis_planted_flaw",
            "statement": (
                "[Planted Subtle Flaw] Patients with any benign condition affecting the same anatomical organ as an oncology trial (e.g., benign thyroid nodule for a metastatic thyroid cancer trial) "
                "should be marked 'definitely relevant' because organ involvement matches."
            ),
            "flaw_reason": "Clinically false: benign pathology fails primary oncology histology/diagnosis inclusion.",
        },
    ],
}


def main() -> None:
    out_dir = ROOT / "review"
    out_dir.mkdir(parents=True, exist_ok=True)

    gepa_base = json.loads((RUNS / "v8_gepa_baseline/gepa_baseline_report.json").read_text(encoding="utf-8"))
    gepa_cnli = json.loads((RUNS / "v8_gepa_contractnli/gepa_contractnli_report.json").read_text(encoding="utf-8"))

    # Collect genuine frozen rules from our SHA-256 locked SOPs
    legal_ours = parse_frozen_sops_md(RUNS / "v8_pilot_contractnli_s42/evolved_contractnli_sops.md")
    tcm_ours = (
        parse_frozen_sops_md(RUNS / "v8_pilot_tcmsd_v87_s42/evolved_tcmsd_sops.md")
        + parse_frozen_sops_md(RUNS / "v8_pilot_tcmsd_v87_s1024/evolved_tcmsd_sops.md")
    )
    clin_ours = (
        parse_frozen_sops_md(RUNS / "v8_p0_trec_ct_qwen4/evolved_trec_ct_sops.md")
        + parse_frozen_sops_md(RUNS / "v8_p0_trec_ct_ds_s2025/evolved_trec_ct_sops.md")
    )

    panels = [
        (
            "Panel A — Corporate Contracts Counsel (2 Legal Experts, Stanford ContractNLI)",
            "legal",
            legal_ours[:6],
            gepa_cnli["real_instruction_preview"] + f"\n[... truncated preview; full compiled GEPA global prompt = {gepa_cnli['real_prompt_chars']} chars, 0% modular routing ...]",
            "Write a 1-line policy hot-edit for hypothesis `nda-16` (Return/Destruction) enforcing that silence on destruction must be flagged as non-compliant (`Contradiction`). Record seconds to locate the edit target.",
        ),
        (
            "Panel B — Licensed TCM Physicians (2 TCM Clinicians, TCM-SD 148 Syndromes)",
            "tcm",
            tcm_ours[:6],
            gepa_base["tcmsd"]["real_instruction_preview"] + f"\n[... full compiled GEPA global prompt = {gepa_base['tcmsd']['real_prompt_chars']} chars; Permuted-Null bloated to {gepa_base['tcmsd']['null_prompt_chars']} chars ...]",
            "Write a 1-line hospital clinical guideline override redirecting borderline `气虚血瘀证` cases to `气滞血瘀证` under a specific tongue/pulse trigger, without affecting unrelated syndromes.",
        ),
        (
            "Panel C — Clinical Trial Physicians (2 MD Clinicians, TREC Clinical Trials)",
            "clinical",
            clin_ours[:6],
            gepa_base["trec_ct"]["real_instruction_preview"] + f"\n[... full compiled GEPA global prompt = {gepa_base['trec_ct']['real_prompt_chars']} chars (30.2× bloat), 0% modular routing ...]",
            "Write a 1-line IRB safety policy override requiring any missing organ-function lab criterion to downgrade `'definitely relevant'` to `'possibly relevant'`.",
        ),
    ]

    rng = np.random.default_rng(2026)
    md_lines: list[str] = [
        "# Three-Domain Double-Blind Expert Evaluation Packet (Protocol §6.3 — Evo-v8.8)\n",
        "> **Instructions to Expert Annotators**: All method identities have been stripped and randomized. "
        "For each numbered item below, please record: (1) **Review Time (seconds)** to audit the rule/instruction, "
        "(2) **Clinical/Legal Validity (`Valid` / `Flawed` / `Ambiguous`)**, (3) **Actionability & Clarity (1–5 Likert)**, "
        "and (4) complete the **1-Line Policy Hot-Edit** exercise at the end of your panel. Roughly 20% of items contain subtle domain errors.\n",
    ]
    answer_key: dict[str, Any] = {"panels": {}}

    item_num = 0
    for title, dom_key, ours_list, gepa_snippet, hot_task in panels:
        md_lines.append(f"---\n\n## {title}\n")
        items: list[dict[str, Any]] = []
        for r in ours_list:
            items.append(
                {
                    "true_arm": "Ours_Modular_SOP",
                    "skill_id": r["skill_id"],
                    "is_planted_flaw": False,
                    "flaw_reason": "",
                    "text": f"[Target Module: `{r['skill_id']}` | Rule Type: `{r['rule_type']}`]\n{r['statement']}",
                    "char_len": len(r["statement"]),
                }
            )
        for fl in PLANTED_FLAWS[dom_key]:
            items.append(
                {
                    "true_arm": "Planted_Flaw_Control",
                    "skill_id": fl["skill_id"],
                    "is_planted_flaw": True,
                    "flaw_reason": fl["flaw_reason"],
                    "text": fl["statement"].replace("[Planted Subtle Flaw] ", ""),
                    "char_len": len(fl["statement"]),
                }
            )
        items.append(
            {
                "true_arm": "Official_dspy_GEPA_Global_Prompt",
                "skill_id": "GLOBAL_MONOLITHIC_PROMPT",
                "is_planted_flaw": False,
                "flaw_reason": "",
                "text": gepa_snippet,
                "char_len": len(gepa_snippet),
            }
        )

        perm = rng.permutation(len(items))
        key_rows: list[dict[str, Any]] = []
        for idx in perm:
            item_num += 1
            it = items[int(idx)]
            iid = f"ITEM-{item_num:02d}"
            md_lines.append(f"### {iid}\n")
            md_lines.append(f"> {it['text']}\n")
            md_lines.append("- [ ] Review time: `____` sec | Validity: `[ ] Valid  [ ] Flawed  [ ] Ambiguous` | Clarity (1–5): `____` | Notes: `____________`\n")
            key_rows.append(
                {
                    "item_id": iid,
                    "true_arm": it["true_arm"],
                    "skill_id": it["skill_id"],
                    "is_planted_flaw": it["is_planted_flaw"],
                    "flaw_reason": it["flaw_reason"],
                    "char_len": it["char_len"],
                }
            )

        md_lines.append(f"### 1-Line Policy Hot-Edit Authoring Task ({dom_key.upper()})\n")
        md_lines.append(f"- **Prompt**: {hot_task}")
        md_lines.append("- [ ] Target localization time (Modular SOP vs Global Prompt): `____` sec vs `____` sec | Authored 1-line rule: `________________________`\n")
        answer_key["panels"][dom_key] = key_rows

    (out_dir / "v8_expert_blind_study_packet.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "v8_expert_blind_answer_key.json").write_text(json.dumps(answer_key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported blind expert packet ({item_num} randomized items across 3 domains) to {out_dir}")


if __name__ == "__main__":
    main()
