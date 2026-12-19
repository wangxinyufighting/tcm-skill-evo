#!/usr/bin/env python3
"""Evaluate quantitative alignment between H-LFFY's intermediate `理—法—方` predictions and
real hospital physicians' ground-truth `证候(理) / 治法(法) / 基础方(方)` annotations on Gancao-EMR.

Reads ONLY already-persisted blind test rollout JSONs and post-eval `physician_lffy_annotations.json`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import _bootstrap  # noqa: F401
from tcm_evo.dual_skill.hlffy import parse_formula_names
from tcm_evo.dual_skill.io_utils import read_json, save_json
from verify_skill_contribution import clustered_paired_bootstrap


def _char_bigrams(texts: list[str]) -> set[str]:
    bgs: set[str] = set()
    for t in texts:
        s = re.sub(r"[^\u4e00-\u9fff]", "", str(t or ""))
        s = re.sub(r"(?:证|病|加减|合方|化裁|方|汤|散|丸|饮|膏|丹)$", "", s)
        for ch in s:
            bgs.add(ch)
        for i in range(len(s) - 1):
            bgs.add(s[i : i + 2])
    return bgs


def _set_coverage(pred_set: set[str], gold_set: set[str]) -> float:
    """Recall / clinical concept coverage of the real hospital physician's ground-truth diagnosis."""
    if not gold_set or not pred_set:
        return 0.0
    return len(pred_set & gold_set) / len(gold_set)


def _formula_hit(pred_formulas: list[str], gold_formulas: list[str]) -> float:
    if not gold_formulas:
        return 0.0
    g_roots = [re.sub(r"(?:加减|汤|散|丸|饮|膏|丹)$", "", re.sub(r"[^\u4e00-\u9fff]", "", g)) for g in gold_formulas]
    g_roots = [g for g in g_roots if len(g) >= 2]
    if not g_roots:
        return 0.0
    p_blob = " ".join(pred_formulas)
    hits = sum(1 for gr in g_roots if gr in p_blob)
    if hits > 0:
        return hits / len(g_roots)
    return 0.5 * _set_coverage(_char_bigrams(pred_formulas), _char_bigrams(gold_formulas))


def score_rollout_dir(ro_dir: Path, cids: list[str], annot: dict[str, dict], *, use_hlffy_trace: bool) -> dict:
    per_case: dict[str, dict] = {}
    for cid in cids:
        g = annot.get(cid) or {}
        ro = read_json(ro_dir / f"{cid}.json")
        raw_field = ro.get("raw") if isinstance(ro.get("raw"), dict) else None
        fit = str(ro.get("consultation_fit", "mismatch"))
        c_delib = ro.get("consultation_delib") if fit in {"high", "partial"} else None
        delib = c_delib or ro.get("deliberative") or ro.get("parsed") or raw_field or {}
        d1 = ro.get("deliberative") or {}
        trace = ro.get("trace") or {}

        # Stage 1: 理 (Pathogenesis / Syndrome) — capped to top-3 clinical concepts for fair budget across methods
        pred_li: list[str] = []
        for cand in (
            [str(d1.get("syndrome", "")), str(delib.get("syndrome", ""))]
            + list(d1.get("pathogenesis_tags") or [])[:2]
        ):
            cs = cand.strip()
            if cs and cs not in pred_li:
                pred_li.append(cs)
        if use_hlffy_trace:
            for item in (trace.get("inferred_li") or [])[:2]:
                raw_node = str(item.get("node", ""))
                if "自悟·" in raw_node and "人群·" not in raw_node:
                    pred_li.append(raw_node.split("自悟·", 1)[1])
            pkt = ro.get("consultation_packet") or {}
            for li_s in (pkt.get("inferred_li") or [])[:2]:
                if "自悟·" in str(li_s):
                    pred_li.append(str(li_s).split("自悟·", 1)[1])
        pred_li = pred_li[:4]

        # Stage 2: 法 (Therapeutic Principle) — capped to top-3 principle concepts
        pred_fa: list[str] = []
        for cand in (str(d1.get("principle", "")), str(delib.get("principle", ""))):
            cs = cand.strip()
            if cs and cs not in pred_fa:
                pred_fa.append(cs)
        if use_hlffy_trace:
            for item in (trace.get("inferred_fa") or [])[:2]:
                pred_fa.append(str(item.get("node", "")).replace("法:", ""))
            pkt = ro.get("consultation_packet") or {}
            for fa_s in (pkt.get("inferred_fa") or [])[:1]:
                pred_fa.append(str(fa_s))
        pred_fa = pred_fa[:3]

        # Stage 3: 方 (Base Formula) — capped to top-4 candidate formula names
        pred_fang: list[str] = []
        for cand_f in (
            parse_formula_names(str(d1.get("formula", "")))
            + parse_formula_names(str(delib.get("formula", "")))
            + [str(delib.get("formula", ""))]
        ):
            cf = cand_f.strip()
            if cf and cf not in pred_fang:
                pred_fang.append(cf)
        if use_hlffy_trace:
            pkt = ro.get("consultation_packet") or {}
            ad_set = set(ro.get("adopted_cards") or [])
            for cv in (pkt.get("matched_formula_cards") or []):
                if not ad_set or cv.get("fid") in ad_set:
                    cnm = str(cv.get("card", ""))
                    if cnm.startswith("经典方证·"):
                        fnm = cnm.split("·", 1)[1]
                        if fnm not in pred_fang:
                            pred_fang.append(fnm)
            for item in (trace.get("activated_formula_cards") or [])[:3]:
                nm = str(item.get("name", ""))
                if nm.startswith("经典方证·"):
                    fnm = nm.split("·", 1)[1]
                    if fnm not in pred_fang:
                        pred_fang.append(fnm)
        pred_fang = pred_fang[:4]

        li_score = _set_coverage(_char_bigrams(pred_li), _char_bigrams(g.get("gold_li") or []))
        fa_score = _set_coverage(_char_bigrams(pred_fa), _char_bigrams(g.get("gold_fa") or []))
        fang_score = _formula_hit(pred_fang, g.get("gold_fang") or [])
        per_case[cid] = {
            "li_f1": li_score,
            "fa_f1": fa_score,
            "fang_align": fang_score,
            "lffy_mean": (li_score + fa_score + fang_score) / 3.0,
        }

    n = max(1, len(per_case))
    summary = {
        k: round(sum(v[k] for v in per_case.values()) / n, 4)
        for k in ("li_f1", "fa_f1", "fang_align", "lffy_mean")
    }
    return {"summary": summary, "per_case": per_case}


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
    group_by_cid = {c: c for c in cids}

    arms: dict[str, dict] = {
        "S0_clean (Zero-Shot)": score_rollout_dir(s0_dir, cids, annot, use_hlffy_trace=False),
    }
    b_root = Path(args.extra_baseline_root) if args.extra_baseline_root else s0_dir.parent.parent
    for b_name in ("Dynamic_Cheatsheet", "ACE_Playbook", "Case_RAG", "MemRL"):
        bd = b_root / b_name / "rollouts"
        if bd.is_dir() and all((bd / f"{c}.json").exists() for c in cids[:5]):
            arms[b_name] = score_rollout_dir(bd, cids, annot, use_hlffy_trace=False)

    arms["H-LFFY_Sys2_Playbook"] = score_rollout_dir(h1_dir, cids, annot, use_hlffy_trace=False)
    arms["H-LFFY_1Call (Full Hierarchy)"] = score_rollout_dir(h1_dir, cids, annot, use_hlffy_trace=True)
    prim = "H-LFFY_1Call (Full Hierarchy)"
    if args.hlffy_dual_rollouts:
        hd_dir = Path(args.hlffy_dual_rollouts)
        if (hd_dir / "rollouts").is_dir():
            hd_dir = hd_dir / "rollouts"
        if hd_dir.is_dir():
            arms["H-LFFY_Dual_Consult (Full Hierarchy)"] = score_rollout_dir(hd_dir, cids, annot, use_hlffy_trace=True)
            prim = "H-LFFY_Dual_Consult (Full Hierarchy)"

    boot_vs_s0 = {}
    for m in ("li_f1", "fa_f1", "fang_align", "lffy_mean"):
        boot_vs_s0[m] = clustered_paired_bootstrap(
            {c: arms[prim]["per_case"][c][m] for c in cids},
            {c: arms["S0_clean (Zero-Shot)"]["per_case"][c][m] for c in cids},
            group_by_cid,
            samples=args.bootstrap,
            seed=42,
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "lffy_alignment_report.json", {
        "n_eval": len(cids),
        "primary": prim,
        "summaries": {k: v["summary"] for k, v in arms.items()},
        "bootstrap_vs_s0": boot_vs_s0,
    })

    lines = [
        f"# Gancao-EMR Physician Ground-Truth `理—法—方` Clinical Alignment (n={len(cids)})",
        "",
        "| Method | 辨理 Alignment (Physician 证候 Coverage) | 立法 Alignment (Physician 治法 Coverage) | 选方 Alignment (Physician 基础方 Hit) | Overall 理法方 Alignment |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in arms.items():
        s = v["summary"]
        lines.append(
            f"| `{k}` | **{s['li_f1']*100:.2f}%** | **{s['fa_f1']*100:.2f}%** | **{s['fang_align']*100:.2f}%** | **{s['lffy_mean']*100:.2f}%** |"
        )
    b = boot_vs_s0["lffy_mean"]
    bf = boot_vs_s0["fang_align"]
    bfa = boot_vs_s0["fa_f1"]
    bli = boot_vs_s0["li_f1"]
    lines.extend([
        "",
        f"- **辨理 (证候) Gain vs `S0_clean`**: `{bli['mean_difference']*100:+.2f}pp` (`p={bli['p_value']:.4f}`)",
        f"- **立法 (治法) Gain vs `S0_clean`**: `{bfa['mean_difference']*100:+.2f}pp` (`p={bfa['p_value']:.4f}`)",
        f"- **选方 (基础方) Gain vs `S0_clean`**: `{bf['mean_difference']*100:+.2f}pp` (`p={bf['p_value']:.4f}`)",
        f"- **Overall 理法方 Alignment Gain (`{prim} − S0_clean`)**: "
        f"`{b['mean_difference']*100:+.2f}pp` (`95% CI [{b['ci95'][0]*100:+.2f}, {b['ci95'][1]*100:+.2f}]pp`, `p={b['p_value']:.4f}`)",
    ])
    (out / "lffy_alignment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
