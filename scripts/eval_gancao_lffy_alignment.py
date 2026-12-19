#!/usr/bin/env python3
"""Evaluate quantitative alignment between predicted `理—法—方` outputs and real hospital
physicians' ground-truth `证候(理) / 治法(法) / 基础方(方)` annotations on Gancao-EMR.

Rigorous Audit Protocol (v6):
  1. Reports TRUE Precision, Recall, and F1 on character 1/2-grams (never mislabeling Recall as F1!).
  2. Primary table enforces STRICT 1-to-1 single-prediction parity across all methods:
     each method contributes ONLY its single final `(syndrome, principle, formula)` string
     (NEVER concatenating `d1 + d2` to inflate Recall!).
  3. Secondary table separately evaluates H-LFFY's structured multi-node trace under TRUE F1
     (so Precision penalizes spurious extra nodes).
  4. Clusters paired bootstrap by `text_key` and applies Holm-Bonferroni correction across metrics.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import _bootstrap  # noqa: F401
from tcm_evo.data.dataset import text_key
from tcm_evo.dual_skill.hlffy import parse_formula_names
from tcm_evo.dual_skill.io_utils import read_json, save_json
from verify_skill_contribution import clustered_paired_bootstrap


def _char_ngrams(texts: list[str]) -> set[str]:
    grams: set[str] = set()
    for t in texts:
        s = re.sub(r"[^\u4e00-\u9fff]", "", str(t or ""))
        s = re.sub(r"(?:证|病|加减|合方|化裁|方|汤|散|丸|饮|膏|丹)$", "", s)
        for ch in s:
            grams.add(ch)
        for i in range(len(s) - 1):
            grams.add(s[i : i + 2])
    return grams


def _set_prf(pred_set: set[str], gold_set: set[str]) -> tuple[float, float, float]:
    """True (precision, recall, f1) between predicted and gold concept/character-ngram sets."""
    if not gold_set or not pred_set:
        return 0.0, 0.0, 0.0
    inter = len(pred_set & gold_set)
    if inter == 0:
        return 0.0, 0.0, 0.0
    prec = inter / len(pred_set)
    rec = inter / len(gold_set)
    f1 = 2.0 * prec * rec / (prec + rec)
    return prec, rec, f1


def _formula_f1(pred_formulas: list[str], gold_formulas: list[str]) -> tuple[float, float, float]:
    """Exact root-level formula (precision, recall, f1) with soft bigram F1 fallback when no exact hit."""
    def _roots(items: list[str]) -> set[str]:
        out: set[str] = set()
        for raw in items:
            parsed = parse_formula_names(str(raw or ""))
            cands = parsed if parsed else [str(raw or "")]
            for c in cands:
                r = re.sub(r"(?:加减|汤|散|丸|饮|膏|丹|煎|方)$", "", re.sub(r"[^\u4e00-\u9fff]", "", c))
                if len(r) >= 2:
                    out.add(r)
        return out

    g_roots = _roots(gold_formulas)
    p_roots = _roots(pred_formulas)
    if not g_roots or not p_roots:
        return 0.0, 0.0, 0.0
    inter = len(p_roots & g_roots)
    if inter > 0:
        p = inter / len(p_roots)
        r = inter / len(g_roots)
        return p, r, (2.0 * p * r / (p + r))
    sp, sr, sf1 = _set_prf(_char_ngrams(list(p_roots)), _char_ngrams(list(g_roots)))
    return 0.5 * sp, 0.5 * sr, 0.5 * sf1


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(pvals)
    if m == 0:
        return {}
    order = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(order):
        adj = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 4)
    return adjusted


def score_rollout_dir(
    ro_dir: Path,
    cids: list[str],
    annot: dict[str, dict],
    *,
    mode: str = "single_final",
) -> dict:
    """Score physician LFFY alignment.

    mode:
      - "single_final": STRICT 1-to-1 parity. Uses ONLY the single final chosen (syndrome, principle,
        formula) per case (no concatenating d1+d2, no extra trace nodes).
      - "trace_nodes": Evaluates H-LFFY's structured Stage-1/2/3 trace nodes alongside final output
        under TRUE F1 (Precision penalizes spurious extra nodes).
    """
    per_case: dict[str, dict] = {}
    group_by_cid: dict[str, str] = {}
    for cid in cids:
        g = annot.get(cid) or {}
        ro = read_json(ro_dir / f"{cid}.json")
        case_pub = ro.get("case") or {}
        t_raw = str(case_pub.get("text") or "")
        group_by_cid[cid] = str(ro.get("text_key") or (text_key(t_raw) if t_raw else cid))

        raw_field = ro.get("raw") if isinstance(ro.get("raw"), dict) else None
        fit = str(ro.get("consultation_fit", "mismatch"))
        c_delib = ro.get("consultation_delib") if fit in {"high", "partial"} else None
        final_delib = c_delib or ro.get("deliberative") or ro.get("parsed") or raw_field or {}

        syn_str = str(final_delib.get("syndrome", "")).strip()
        pri_str = str(final_delib.get("principle", "")).strip()
        fm_str = str(final_delib.get("formula", "")).strip()

        pred_li: list[str] = [syn_str] if syn_str else []
        pred_fa: list[str] = [pri_str] if pri_str else []
        pred_fang: list[str] = [fm_str] if fm_str else []

        if mode == "trace_nodes":
            trace = ro.get("trace") or {}
            for item in (trace.get("inferred_li") or [])[:2]:
                raw_node = str(item.get("node", ""))
                if "自悟·" in raw_node and "人群·" not in raw_node:
                    pred_li.append(raw_node.split("自悟·", 1)[1])
            for item in (trace.get("inferred_fa") or [])[:2]:
                fn = str(item.get("node", "")).replace("法:", "").strip()
                if fn and fn != "未定治法":
                    pred_fa.append(fn)
            for item in (trace.get("activated_formula_cards") or [])[:2]:
                nm = str(item.get("name", ""))
                if nm.startswith(("经典方证·", "经验方簇·")):
                    fnm = nm.split("·", 1)[1]
                    if fnm and fnm not in pred_fang:
                        pred_fang.append(fnm)

        li_p, li_r, li_f1 = _set_prf(_char_ngrams(pred_li), _char_ngrams(g.get("gold_li") or []))
        fa_p, fa_r, fa_f1 = _set_prf(_char_ngrams(pred_fa), _char_ngrams(g.get("gold_fa") or []))
        fg_p, fg_r, fg_f1 = _formula_f1(pred_fang, g.get("gold_fang") or [])
        per_case[cid] = {
            "li_p": li_p, "li_r": li_r, "li_f1": li_f1,
            "fa_p": fa_p, "fa_r": fa_r, "fa_f1": fa_f1,
            "fang_p": fg_p, "fang_r": fg_r, "fang_f1": fg_f1,
            "lffy_f1": (li_f1 + fa_f1 + fg_f1) / 3.0,
            "lffy_recall": (li_r + fa_r + fg_r) / 3.0,
        }

    n = max(1, len(per_case))
    keys = ("li_p", "li_r", "li_f1", "fa_p", "fa_r", "fa_f1", "fang_p", "fang_r", "fang_f1", "lffy_f1", "lffy_recall")
    summary = {k: round(sum(v[k] for v in per_case.values()) / n, 4) for k in keys}
    return {"summary": summary, "per_case": per_case, "group_by_cid": group_by_cid}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="data/gancao_emr/physician_lffy_annotations.json")
    ap.add_argument("--s0_rollouts", required=True, help="Zero-shot baseline rollouts dir")
    ap.add_argument("--extra_baseline_root", default="", help="Optional llm_baselines dir to also score Case_RAG/MemRL/DC/ACE")
    ap.add_argument("--hlffy_1call_rollouts", required=True, help="H-LFFY 1-Call rollouts dir")
    ap.add_argument("--hlffy_dual_rollouts", default="", help="Optional H-LFFY Dual-Consult rollouts dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()

    annot = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    s0_dir = Path(args.s0_rollouts)
    if (s0_dir / "rollouts").is_dir():
        s0_dir = s0_dir / "rollouts"
    h1_dir = Path(args.hlffy_1call_rollouts)
    if (h1_dir / "rollouts").is_dir():
        h1_dir = h1_dir / "rollouts"

    cids = sorted(p.stem for p in h1_dir.glob("*.json") if (s0_dir / p.name).exists() and p.stem in annot)

    # Primary Table: STRICT 1-to-1 single-prediction F1 parity across all methods
    arms: dict[str, dict] = {
        "S0_clean (Zero-Shot)": score_rollout_dir(s0_dir, cids, annot, mode="single_final"),
    }
    group_by_cid = arms["S0_clean (Zero-Shot)"]["group_by_cid"]
    b_root = Path(args.extra_baseline_root) if args.extra_baseline_root else s0_dir.parent.parent
    for b_name in ("Dynamic_Cheatsheet", "ACE_Playbook", "Case_RAG", "MemRL"):
        bd = b_root / b_name / "rollouts"
        if bd.is_dir() and all((bd / f"{c}.json").exists() for c in cids[:5]):
            arms[b_name] = score_rollout_dir(bd, cids, annot, mode="single_final")

    arms["H-LFFY_1Call (Single-Output)"] = score_rollout_dir(h1_dir, cids, annot, mode="single_final")
    prim = "H-LFFY_1Call (Single-Output)"
    trace_arms: dict[str, dict] = {
        "H-LFFY_1Call (+Structured Trace)": score_rollout_dir(h1_dir, cids, annot, mode="trace_nodes"),
    }
    if args.hlffy_dual_rollouts:
        hd_dir = Path(args.hlffy_dual_rollouts)
        if (hd_dir / "rollouts").is_dir():
            hd_dir = hd_dir / "rollouts"
        if hd_dir.is_dir():
            arms["H-LFFY_Dual_Consult (Single-Output)"] = score_rollout_dir(hd_dir, cids, annot, mode="single_final")
            trace_arms["H-LFFY_Dual_Consult (+Structured Trace)"] = score_rollout_dir(hd_dir, cids, annot, mode="trace_nodes")
            prim = "H-LFFY_Dual_Consult (Single-Output)"

    boot_vs_s0 = {}
    for m in ("li_f1", "fa_f1", "fang_f1", "lffy_f1"):
        boot_vs_s0[m] = clustered_paired_bootstrap(
            {c: arms[prim]["per_case"][c][m] for c in cids},
            {c: arms["S0_clean (Zero-Shot)"]["per_case"][c][m] for c in cids},
            group_by_cid,
            samples=args.bootstrap,
            seed=42,
        )
    holm_p = holm_bonferroni({m: boot_vs_s0[m]["p_value"] for m in boot_vs_s0})
    for m, p_adj in holm_p.items():
        boot_vs_s0[m]["p_holm"] = p_adj

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "lffy_alignment_report.json", {
        "n_eval": len(cids),
        "n_text_groups": len(set(group_by_cid.values())),
        "primary": prim,
        "protocol": "strict_single_output_true_f1_with_holm_bonferroni",
        "summaries_single_output": {k: v["summary"] for k, v in arms.items()},
        "summaries_with_trace": {k: v["summary"] for k, v in trace_arms.items()},
        "bootstrap_vs_s0": boot_vs_s0,
    })

    lines = [
        f"# Gancao-EMR Physician Ground-Truth `理—法—方` Alignment — True F1 (n={len(cids)}, {len(set(group_by_cid.values()))} text groups)",
        "",
        "## Primary Comparison (Strict 1-to-1 Single Final Output Parity)",
        "",
        "| Method | 辨理 F1 (P / R) | 立法 F1 (P / R) | 选方 F1 (P / R) | Overall LFFY F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in arms.items():
        s = v["summary"]
        lines.append(
            f"| `{k}` | **{s['li_f1']*100:.2f}%** ({s['li_p']*100:.1f}/{s['li_r']*100:.1f}) | "
            f"**{s['fa_f1']*100:.2f}%** ({s['fa_p']*100:.1f}/{s['fa_r']*100:.1f}) | "
            f"**{s['fang_f1']*100:.2f}%** ({s['fang_p']*100:.1f}/{s['fang_r']*100:.1f}) | "
            f"**{s['lffy_f1']*100:.2f}%** |"
        )
    lines.extend([
        "",
        "## Secondary Comparison (With Multi-Node Structured Trace, Penalized by True Precision/F1)",
        "",
        "| Method | 辨理 F1 (P / R) | 立法 F1 (P / R) | 选方 F1 (P / R) | Overall LFFY F1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for k, v in trace_arms.items():
        s = v["summary"]
        lines.append(
            f"| `{k}` | {s['li_f1']*100:.2f}% ({s['li_p']*100:.1f}/{s['li_r']*100:.1f}) | "
            f"{s['fa_f1']*100:.2f}% ({s['fa_p']*100:.1f}/{s['fa_r']*100:.1f}) | "
            f"{s['fang_f1']*100:.2f}% ({s['fang_p']*100:.1f}/{s['fang_r']*100:.1f}) | "
            f"{s['lffy_f1']*100:.2f}% |"
        )
    lines.append("")
    for m, lbl in (("li_f1", "辨理 (证候) F1"), ("fa_f1", "立法 (治法) F1"), ("fang_f1", "选方 (基础方) F1"), ("lffy_f1", "Overall LFFY F1")):
        b = boot_vs_s0[m]
        lines.append(
            f"- **{lbl} (`{prim} − S0_clean`)**: `{b['mean_difference']*100:+.2f}pp` "
            f"`[{b['ci95'][0]*100:+.2f}, {b['ci95'][1]*100:+.2f}]pp` "
            f"(`p={b['p_value']:.4f}`, `p_holm={b['p_holm']:.4f}`)"
        )
    (out / "lffy_alignment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
