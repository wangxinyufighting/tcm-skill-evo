"""Offline Sealed Blind Test Final Aggregator + 10,000-Resample Cluster Bootstrap + Joint Holm-Bonferroni.

Reads ALL completed `runs/v8_blind_test/*/{blind_test_report.json,test_predictions.jsonl}` and
`runs/v8_blind_test/gepa_ds/{blind_gepa_report.json,gepa_*_test_predictions.jsonl}` strictly offline,
computes exact multi-seed cluster-level paired bootstrap (`B=10,000`, zero cross-seed pseudo-replication,
exact per-seed mean alignment) + Joint Holm-Bonferroni FWER across the pre-registered Primary Contrast Family,
and writes publication-ready:
  - `runs/v8_blind_test/v8_blind_test_summary.md`
  - `runs/v8_blind_test/v8_blind_test_summary.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import _bootstrap  # noqa: F401
from eval_v8_stats_bootstrap import (
    apply_holm_bonferroni,
    cluster_paired_bootstrap_f1,
    cluster_paired_bootstrap_gzsl_h,
)


ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "runs/v8_blind_test"


def _load_json(rel: str) -> dict[str, Any] | None:
    p = BT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _load_jsonl(rel: str) -> list[dict[str, Any]]:
    p = BT / rel
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _fmt_ms(m: float, s: float, multi: bool = True) -> str:
    return f"{m:.2f} ± {s:.2f}" if multi else f"{m:.2f}"


def main() -> None:
    cnli_ds = _load_json("contractnli_ds/blind_test_report.json")
    cnli_q4 = _load_json("contractnli_qwen4/blind_test_report.json")
    tcm_ds = _load_json("tcmsd_ds/blind_test_report.json")
    tcm_q4 = _load_json("tcmsd_qwen4/blind_test_report.json")
    trec_ds = _load_json("trec_ct_2022_ds/blind_test_report.json")
    trec_q4 = _load_json("trec_ct_2022_qwen4/blind_test_report.json")
    finer_ds = _load_json("finer139_ds/blind_test_report.json")
    finer_q4 = _load_json("finer139_qwen4/blind_test_report.json")
    ledgar_ds = _load_json("ledgar_ds/blind_test_report.json")
    gepa_ds = _load_json("gepa_ds/blind_gepa_report.json")

    lines: list[str] = []
    lines.append("# Evo-v8.8 Official Sealed Blind Test Final Results (One-Shot Unseal — Zero Post-Unseal Changes)\n")
    lines.append(
        "> Pre-unseal SHA-256 lock: `runs/v8_pre_unseal_manifest_sha256.json` (`03a793c02225d991...`). "
        "All evolved Skill SOPs, `FrozenSkillConfig`, `ACE`, `HtT`, `Same-N Case-RAG`, and `dspy.GEPA` models "
        "were trained strictly on `train` splits and evaluated once on official Sealed Blind Test splits.\n"
    )

    # 1. ContractNLI
    if cnli_ds:
        lines.append(f"## 1. Stanford ContractNLI Sealed Test (`test.json`, {cnli_ds['n_unseen_test_ndas']} Unseen NDAs = {cnli_ds['n_test_pairs_per_seed']} Pairs)\n")
        lines.append("| Arm | DS s42 F1 | DS s1024 F1 | DS s2025 F1 | **DS 3-Seed F1** | **DS 3-Seed Acc** | **Evolved-Hyps Acc** | **Qwen4-35B-A3B F1 (Acc)** |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, lbl in [
            ("pred_seed", "Ours Seed (No Evo)"),
            ("pred_case_rag", "Same-N Case-RAG (N=3600)"),
            ("pred_ace", "Monolithic ACE"),
            ("pred_htt", "HtT (Heuristic Gate)"),
            ("pred_null_ebh", "Ours Permuted-Null (`0/7` acc.)"),
            ("pred_evolved_elond", "**Ours Evolved (Online e-LOND)**"),
            ("pred_evolved_ebh", "**Ours Evolved (Milestone e-BH)**"),
        ]:
            ps = [cnli_ds["per_seed"][f"s{sd}"]["arms"][k]["macro_f1"] for sd in cnli_ds["seeds"]]
            ma = cnli_ds["mean_arms"][k]
            q_s = f"{cnli_q4['mean_arms'][k]['macro_f1_mean']:.2f} ({cnli_q4['mean_arms'][k]['acc_mean']:.1f})" if cnli_q4 else "pending"
            lines.append(
                f"| {lbl} | {ps[0]:.2f} | {ps[1]:.2f} | {ps[2]:.2f} | **{_fmt_ms(ma['macro_f1_mean'], ma['macro_f1_sd'])}** | "
                f"**{_fmt_ms(ma['acc_mean'], ma['acc_sd'])}** | {ma['evolved_routed_mean']:.2f}% | {q_s} |"
            )
        if gepa_ds and "contractnli" in gepa_ds:
            gc = gepa_ds["contractnli"]
            gp = [gc["per_seed"][f"s{sd}"]["gepa_real"]["macro_f1"] for sd in (42, 1024, 2025)]
            ga = [gc["per_seed"][f"s{sd}"]["gepa_real"]["acc"] for sd in (42, 1024, 2025)]
            lines.append(
                f"| Official `dspy.GEPA` Real (3-Seed) | {gp[0]:.2f} | {gp[1]:.2f} | {gp[2]:.2f} | "
                f"{gc['real_f1_mean']:.2f} ± {gc['real_f1_sd']:.2f} | {np.mean(ga):.2f} ± {np.std(ga, ddof=1):.2f} | "
                f"`0%` loc. / Null `{gc['null_f1_mean']:.2f}` ({gc['null_mutated_count']}/3 mut.) | — |"
            )
        he = cnli_ds["per_seed"]["s42"].get("hot_edit") or {}
        if he:
            q_he = f" | Qwen4 `{cnli_q4['per_seed']['s42']['hot_edit']['hot_edit_obedience_rate']:.1f}%`" if cnli_q4 else ""
            lines.append(
                f"\n- **1-Line Counsel Hot-Edit (`nda-16`)**: DS **`{he['hot_edit_obedience_rate']:.1f}%`** (`n={he['n_pre_target']}`){q_he} | "
                f"Locality **`{he['non_routed_prompt_byte_identity']:.1f}%`** | Bleed **`{he['non_routed_prediction_bleed']:.1f}%`**.\n"
            )

    # 2. TCM-SD
    if tcm_ds:
        lines.append(f"## 2. TCM-SD Sealed Test (`ZY-BERT/test.json`, {tcm_ds['n_seen']} Seen + {tcm_ds['n_test_unseen']} Reserved Test-Unseen + {tcm_ds['n_cross_disease_ood']} Cross-Disease OOD)\n")
        lines.append("| Arm (`alpha` zero-freq-leak order) | DS s42 H | DS s1024 H | DS s2025 H | **DS 3-Seed H** | Mean S/U | **Qwen4-35B-A3B H (S/U)** |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for k, lbl in [
            ("all148_alpha", "All-148 Direct (Zero-Shot)"),
            ("case_rag_alpha", "Same-N Case-RAG (N=640)"),
            ("ace_alpha", "Monolithic ACE"),
            ("htt_alpha", "HtT (Heuristic Gate)"),
            ("fg_seed_alpha", "Ours Seed (No Evo)"),
            ("fg_null_ebh_alpha", "Ours Permuted-Null (`0/4` acc.)"),
            ("fg_evo_ebh_alpha", "**Ours Evolved (Milestone e-BH)**"),
            ("ortho_ebh_rag_alpha", "**Ours (e-BH) + RAG (Orthogonal Fusion)**"),
        ]:
            ps = [tcm_ds["per_seed"][f"s{sd}"]["arms"][k]["gzsl_H"] for sd in tcm_ds["seeds"]]
            ma = tcm_ds["mean_arms"][k]
            q_s = (
                f"{tcm_q4['mean_arms'][k]['gzsl_H_mean']:.2f} ({tcm_q4['mean_arms'][k]['seen_mean']:.0f}/{tcm_q4['mean_arms'][k]['unseen_mean']:.0f})"
                if tcm_q4
                else "pending"
            )
            lines.append(
                f"| {lbl} | {ps[0]:.2f} | {ps[1]:.2f} | {ps[2]:.2f} | **{_fmt_ms(ma['gzsl_H_mean'], ma['gzsl_H_sd'])}** | "
                f"{ma['seen_mean']:.1f}/{ma['unseen_mean']:.1f} | {q_s} |"
            )
        if gepa_ds and "tcmsd" in gepa_ds:
            gt = gepa_ds["tcmsd"]
            lines.append(
                f"| Official `dspy.GEPA` Real / Null (s42) | {gt['gepa_real']['gzsl_H']:.2f} / {gt['gepa_null']['gzsl_H']:.2f} | — | — | "
                f"{gt['gepa_real']['gzsl_H']:.2f} | {gt['gepa_real']['seen_h1']:.0f}/{gt['gepa_real']['unseen_h1']:.0f} | Null mut=`{gt['null_prompt_mutated']}` (`0%` loc.) |"
            )
        cd_s = [tcm_ds["per_seed"][f"s{sd}"]["cross_disease_ood"]["e2e_seed"] for sd in tcm_ds["seeds"]]
        cd_e = [tcm_ds["per_seed"][f"s{sd}"]["cross_disease_ood"]["e2e_evolved"] for sd in tcm_ds["seeds"]]
        cd_a = [tcm_ds["per_seed"][f"s{sd}"]["cross_disease_ood"]["all148"] for sd in tcm_ds["seeds"]]
        q_cd = (
            f" | Qwen4 Cross-Disease OOD: `All-148 {tcm_q4['per_seed']['s42']['cross_disease_ood']['all148']:.1f}%`, "
            f"`Seed {tcm_q4['per_seed']['s42']['cross_disease_ood']['e2e_seed']:.1f}% -> Evolved {tcm_q4['per_seed']['s42']['cross_disease_ood']['e2e_evolved']:.1f}%`"
            if tcm_q4
            else ""
        )
        lines.append(
            f"\n- **Cross-Disease OOD Sealed Test (`N=100`, 3-Seed Mean)**: `All-148 = {np.mean(cd_a):.2f}%` | `Seed = {np.mean(cd_s):.2f}%` -> "
            f"**`Ours Evolved = {np.mean(cd_e):.2f}%`** (`{np.mean(cd_e)-np.mean(cd_s):+.2f}pp`){q_cd}.\n"
        )

    # 3. TREC CT 2022
    if trec_ds:
        lines.append(f"## 3. TREC Clinical Trials 2022 Sealed Test (`2022_processed.parquet`, N={trec_ds['n_test_per_seed']} across {trec_ds['n_unseen_2022_patients']} Unseen 2022 Patients)\n")
        lines.append("| Arm | DS s42 F1 | DS s1024 F1 | DS s2025 F1 | **DS 3-Seed F1** | **DS 3-Seed Acc** | **Qwen4-35B-A3B F1 (Acc)** |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for k, lbl in [
            ("pred_seed", "Ours Seed (No Evo)"),
            ("pred_case_rag", "Same-N Case-RAG (N=720)"),
            ("pred_ace_final", "Monolithic ACE"),
            ("pred_htt", "HtT (Heuristic Gate)"),
            ("pred_null_ebh", "Ours Permuted-Null (`0/14` acc.)"),
            ("pred_evolved_elond", "**Ours Evolved (Online e-LOND)**"),
            ("pred_evolved_ebh", "**Ours Evolved (Milestone e-BH)**"),
            ("pred_ortho_ebh_rag", "**Ours (e-BH) + RAG (Orthogonal Fusion)**"),
        ]:
            ps = [trec_ds["per_seed"][f"s{sd}"]["arms"][k]["macro_f1"] for sd in trec_ds["seeds"]]
            ma = trec_ds["mean_arms"][k]
            q_s = f"{trec_q4['mean_arms'][k]['macro_f1_mean']:.2f} ({trec_q4['mean_arms'][k]['acc3_mean']:.1f})" if trec_q4 else "pending"
            lines.append(
                f"| {lbl} | {ps[0]:.2f} | {ps[1]:.2f} | {ps[2]:.2f} | **{_fmt_ms(ma['macro_f1_mean'], ma['macro_f1_sd'])}** | "
                f"**{_fmt_ms(ma['acc3_mean'], ma['acc3_sd'])}** | {q_s} |"
            )
        if gepa_ds and "trec_ct_2022" in gepa_ds:
            gt = gepa_ds["trec_ct_2022"]
            lines.append(
                f"| Official `dspy.GEPA` Real / Null (s42) | {gt['gepa_real']['macro_f1']:.2f} / {gt['gepa_null']['macro_f1']:.2f} | — | — | "
                f"{gt['gepa_real']['macro_f1']:.2f} | {gt['gepa_real']['acc3']:.2f} | `{gt['real_prompt_chars']}c` (`0%` loc.) |"
            )
        lines.append("")

    # 4. FiNER-139 (Expanded N=1,200)
    if finer_ds:
        lines.append(f"## 4. FiNER-139 Sealed Test (`test.jsonl`, Expanded N={finer_ds['n_test_spans']} Spans, Router Recall@10={finer_ds['test_router_recall10']}%)\n")
        lines.append("| Arm | DS s42 F1 | DS s1024 F1 | DS s2025 F1 | **DS 3-Seed Macro-F1** | **DS 3-Seed Micro/Acc** | **Evolved-Routed Acc** | **Qwen4-35B-A3B F1 (Acc)** |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, lbl in [
            ("pred_seed", "Ours Seed (No Evo)"),
            ("pred_case_rag", "Same-N Case-RAG (N=1800)"),
            ("pred_ace", "Monolithic ACE"),
            ("pred_htt", "HtT (Heuristic Gate)"),
            ("pred_null_ebh", "Ours Permuted-Null (`0/3` acc.)"),
            ("pred_evolved_ebh", "**Ours Evolved (Milestone e-BH)**"),
        ]:
            ps = [finer_ds["per_seed"][f"s{sd}"]["arms"][k]["macro_f1"] for sd in finer_ds["seeds"]]
            ma = finer_ds["mean_arms"][k]
            q_s = f"{finer_q4['mean_arms'][k]['macro_f1_mean']:.2f} ({finer_q4['mean_arms'][k]['acc_micro_f1_mean']:.2f})" if finer_q4 else "pending"
            lines.append(
                f"| {lbl} | {ps[0]:.2f} | {ps[1]:.2f} | {ps[2]:.2f} | **{_fmt_ms(ma['macro_f1_mean'], ma['macro_f1_sd'])}** | "
                f"**{_fmt_ms(ma['acc_micro_f1_mean'], ma['acc_micro_f1_sd'])}** | {ma['evolved_routed_mean']:.2f}% | {q_s} |"
            )
        if gepa_ds and "finer139" in gepa_ds:
            gf = gepa_ds["finer139"]
            lines.append(
                f"| Official `dspy.GEPA` Real / Null (s42) | {gf['gepa_real']['macro_f1']:.2f} / {gf['gepa_null']['macro_f1']:.2f} | — | — | "
                f"{gf['gepa_real']['macro_f1']:.2f} | {gf['gepa_real']['acc_micro_f1']:.2f} | `{gf['real_prompt_chars']}c` (`0%` loc.) | — |"
            )
        lines.append("")

    # 5. LEDGAR
    if ledgar_ds:
        lines.append(f"## 5. LEDGAR Sealed Test (`test.parquet`, N_full={ledgar_ds['n_full']}, N_hard={ledgar_ds['n_hard']}, Low-N Crossover + Anti-Bloat + Hot-Edit)\n")
        lines.append("| Stream `N` | RAG Class Coverage | Same-N RAG Full Acc / F1 | **Ours Modular SOP Full Acc / F1** | Same-N RAG Hard Acc / F1 | **Ours Hard Acc / F1** |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for r in ledgar_ds["crossover"]:
            lines.append(
                f"| {r['N']} | {r['rag_covered_classes_of_100']}/100 | {r['full_rag']['acc']:.1f}% / {r['full_rag']['macro_f1']:.2f}% | "
                f"**{r['ours_full']['acc']:.1f}% / {r['ours_full']['macro_f1']:.2f}%** | {r['hard_rag']['acc']:.1f}% / {r['hard_rag']['macro_f1']:.2f}% | "
                f"**{r['ours_hard']['acc']:.1f}% / {r['ours_hard']['macro_f1']:.2f}%** |"
            )
        he = ledgar_ds["hot_edit"]
        lines.append(
            f"\n- **Monolithic `ACE` ({ledgar_ds['ace_bullets']} bullets)**: Full `{ledgar_ds['ace_full']['acc']:.1f}% / {ledgar_ds['ace_full']['macro_f1']:.2f}% F1` | Hard `{ledgar_ds['ace_hard']['acc']:.1f}% / {ledgar_ds['ace_hard']['macro_f1']:.2f}% F1`.\n"
            f"- **1-Line Legal Policy Hot-Edit**: Obedience **`{he['hot_edit_obedience_rate']:.1f}%`** (`n={he['n_pre_target']}`) | Locality **`{he['non_routed_prompt_byte_identity']:.1f}%`** | Bleed **`{he['non_routed_prediction_bleed']:.1f}%`**.\n"
        )

    # 6. Optimization Compute & Token Budget Accounting (Evo-v8 vs dspy.GEPA)
    if gepa_ds:
        lines.append("## 6. Optimization Compute Parity Table (Total LLM Calls & Prompt+Completion Tokens: Evo-v8 vs Official `dspy.GEPA`)\n")
        lines.append("| Domain | Evo-v8 Opt Live Calls (s42) | Evo-v8 Opt Total Tokens | `dspy.GEPA` Opt Calls (Real) | `dspy.GEPA` Opt Total Tokens | GEPA Prompt Bloat | GEPA Null Mutated? |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for dom_lbl, rep_obj, g_key in [
            ("ContractNLI", cnli_ds, "contractnli"),
            ("TREC CT 2022", trec_ds, "trec_ct_2022"),
            ("FiNER-139", finer_ds, "finer139"),
            ("TCM-SD", tcm_ds, "tcmsd"),
        ]:
            if not rep_obj or g_key not in gepa_ds:
                continue
            ob = rep_obj["per_seed"]["s42"]["opt_budget"]
            g_entry = gepa_ds[g_key]["per_seed"]["s42"] if g_key == "contractnli" else gepa_ds[g_key]
            gu = g_entry.get("opt_usage_real") or {}
            bloat = f"`{g_entry['base_prompt_chars']}→{g_entry['real_prompt_chars']}c` ({g_entry['real_prompt_chars']/max(g_entry['base_prompt_chars'],1):.1f}×)"
            lines.append(
                f"| {dom_lbl} | {ob['opt_live_calls']:,} | {ob['opt_total_tokens']/1e6:.2f}M | "
                f"{gu.get('calls', 0):,} | {gu.get('total_tokens', 0)/1e6:.2f}M | {bloat} | `{g_entry['null_prompt_mutated']}` |"
            )
        lines.append("")

    # 7. 10,000-Resample Cluster-Level Paired Bootstrap + Joint Holm-Bonferroni (Blind Test Primary Family!)
    cnli_labels = ["Entailment", "Contradiction", "NotMentioned"]
    trec_labels = ["not relevant", "possibly relevant", "definitely relevant"]
    primary: list[dict[str, Any]] = []

    cnli_ds_rows = _load_jsonl("contractnli_ds/test_predictions.jsonl")
    if cnli_ds_rows:
        for lbl_b, arm_b in [("Seed", "pred_seed"), ("RAG", "pred_case_rag"), ("ACE", "pred_ace"), ("HtT", "pred_htt")]:
            st = cluster_paired_bootstrap_f1(cnli_ds_rows, "pred_evolved_ebh", arm_b, cnli_labels)
            primary.append({"contrast": f"ContractNLI_DS_3Seed (eBH vs {lbl_b})", "seeds_accepted": "3/3", **st})
        gepa_cnli_rows = _load_jsonl("gepa_ds/gepa_contractnli_test_predictions.jsonl")
        if gepa_cnli_rows:
            gmap = {(r["seed"], r["pair_id"]): r["pred_gepa_real"] for r in gepa_cnli_rows}
            merged = [{**r, "pred_gepa_real": gmap[(r["seed"], r["pair_id"])]} for r in cnli_ds_rows if (r["seed"], r["pair_id"]) in gmap]
            if merged:
                st = cluster_paired_bootstrap_f1(merged, "pred_evolved_ebh", "pred_gepa_real", cnli_labels)
                primary.append({"contrast": "ContractNLI_DS_3Seed (eBH vs dspy.GEPA)", "seeds_accepted": "3/3", **st})

    cnli_q4_rows = _load_jsonl("contractnli_qwen4/test_predictions.jsonl")
    if cnli_q4_rows:
        for lbl_b, arm_b in [("Seed", "pred_seed"), ("RAG", "pred_case_rag"), ("ACE", "pred_ace")]:
            st = cluster_paired_bootstrap_f1(cnli_q4_rows, "pred_evolved_ebh", arm_b, cnli_labels)
            primary.append({"contrast": f"ContractNLI_Qwen4 (eBH vs {lbl_b})", "seeds_accepted": "1/1", **st})

    tcm_ds_rows = _load_jsonl("tcmsd_ds/test_predictions.jsonl")
    if tcm_ds_rows:
        for lbl_b, arm_b in [("Seed", "fg_seed_alpha"), ("RAG", "case_rag_alpha"), ("ACE", "ace_alpha")]:
            st = cluster_paired_bootstrap_gzsl_h(tcm_ds_rows, "fg_evo_ebh_alpha", arm_b)
            primary.append({"contrast": f"TCM_SD_DS_3Seed (eBH vs {lbl_b})", "seeds_accepted": "2/3", **st})
        st_or = cluster_paired_bootstrap_gzsl_h(tcm_ds_rows, "ortho_ebh_rag_alpha", "case_rag_alpha")
        primary.append({"contrast": "TCM_SD_DS_3Seed (Ortho eBH+RAG vs RAG)", "seeds_accepted": "2/3", **st_or})

    tcm_q4_rows = _load_jsonl("tcmsd_qwen4/test_predictions.jsonl")
    if tcm_q4_rows:
        st = cluster_paired_bootstrap_gzsl_h(tcm_q4_rows, "fg_evo_ebh_alpha", "fg_seed_alpha")
        primary.append({"contrast": "TCM_SD_Qwen4 (eBH vs Seed)", "seeds_accepted": "1/1", **st})

    trec_ds_rows = _load_jsonl("trec_ct_2022_ds/test_predictions.jsonl")
    if trec_ds_rows:
        st = cluster_paired_bootstrap_f1(trec_ds_rows, "pred_evolved_ebh", "pred_seed", trec_labels)
        primary.append({"contrast": "TREC_2022_DS_3Seed (eBH vs Seed)", "seeds_accepted": "1/3", **st})
        st2 = cluster_paired_bootstrap_f1(trec_ds_rows, "pred_ortho_ebh_rag", "pred_case_rag", trec_labels)
        primary.append({"contrast": "TREC_2022_DS_3Seed (Ortho eBH+RAG vs RAG)", "seeds_accepted": "1/3", **st2})

    trec_q4_rows = _load_jsonl("trec_ct_2022_qwen4/test_predictions.jsonl")
    if trec_q4_rows:
        st = cluster_paired_bootstrap_f1(trec_q4_rows, "pred_evolved_ebh", "pred_seed", trec_labels)
        primary.append({"contrast": "TREC_2022_Qwen4 (eBH vs Seed)", "seeds_accepted": "1/1", **st})
        st2 = cluster_paired_bootstrap_f1(trec_q4_rows, "pred_evolved_ebh", "pred_case_rag", trec_labels)
        primary.append({"contrast": "TREC_2022_Qwen4 (eBH vs RAG)", "seeds_accepted": "1/1", **st2})

    finer_ds_rows = _load_jsonl("finer139_ds/test_predictions.jsonl")
    if finer_ds_rows:
        f_labels = sorted({str(r["gold"]) for r in finer_ds_rows})
        for lbl_b, arm_b in [("ACE", "pred_ace"), ("HtT", "pred_htt"), ("RAG", "pred_case_rag")]:
            st = cluster_paired_bootstrap_f1(finer_ds_rows, "pred_evolved_ebh", arm_b, f_labels)
            primary.append({"contrast": f"FiNER139_DS_3Seed (eBH vs {lbl_b})", "seeds_accepted": "3/3", **st})

    finer_q4_rows = _load_jsonl("finer139_qwen4/test_predictions.jsonl")
    if finer_q4_rows:
        f_labels = sorted({str(r["gold"]) for r in finer_q4_rows})
        st = cluster_paired_bootstrap_f1(finer_q4_rows, "pred_evolved_ebh", "pred_ace", f_labels)
        primary.append({"contrast": "FiNER139_Qwen4 (eBH vs ACE)", "seeds_accepted": "0/1(guard)", **st})

    if primary:
        primary = apply_holm_bonferroni(primary)
        lines.append("## 7. Sealed Blind Test: 10,000-Resample Cluster-Level Paired Bootstrap + Joint Holm-Bonferroni (`p_holm`)\n")
        lines.append(
            "> *Per-seed mean deployment estimator over unique test clusters (NDAs / patients / sentences); "
            "zero cross-seed pseudo-replication.*\n"
        )
        lines.append("| Primary Contrast | Seeds | Clusters | `Score A` | `Score B` | `Δ` | `95% Cluster CI` | `p_raw` | **`p_holm`** |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for r in primary:
            lines.append(
                f"| {r['contrast']} | {r.get('seeds_accepted','-')} | {r['n_clusters']} | {r['score_a']:.2f} | {r['score_b']:.2f} | "
                f"**{r['delta']:+.2f}** | `[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]` | {r['p_raw']:.4f} | **{r['p_holm']:.4f}** |"
            )
        lines.append("")

    md = "\n".join(lines) + "\n"
    BT.mkdir(parents=True, exist_ok=True)
    (BT / "v8_blind_test_summary.md").write_text(md, encoding="utf-8")
    (BT / "v8_blind_test_summary.json").write_text(
        json.dumps(
            {
                "contractnli_ds": cnli_ds,
                "contractnli_qwen4": cnli_q4,
                "tcmsd_ds": tcm_ds,
                "tcmsd_qwen4": tcm_q4,
                "trec_ds": trec_ds,
                "trec_qwen4": trec_q4,
                "finer_ds": finer_ds,
                "finer_qwen4": finer_q4,
                "ledgar_ds": ledgar_ds,
                "gepa_ds": gepa_ds,
                "primary_family_holm": primary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(md)


if __name__ == "__main__":
    main()
