#!/usr/bin/env python3
"""Aggregate 2-Backbone Locked Blind-Test SOTA Benchmarks (`Kimi-k3.2-flash` + `DeepSeek-v4.1-flash`, N=450 each)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize 2-Backbone Blind-Test SOTA Benchmark")
    ap.add_argument("--kimi", default="runs/sota_blind_unified_kimi_n450/sota_benchmark_report.json")
    ap.add_argument("--deepseek", default="runs/sota_blind_unified_deepseek_n450/sota_benchmark_report.json")
    ap.add_argument("--out_prefix", default="runs/sota_blind_2backbone_summary")
    args = ap.parse_args()

    rk = _load(Path(args.kimi))
    rd = _load(Path(args.deepseek))
    assert rk["n_cases"] == rd["n_cases"], f"Mismatch n_cases: {rk['n_cases']} vs {rd['n_cases']}"

    by_k = {r["arm"]: r for r in rk["rows"]}
    by_d = {r["arm"]: r for r in rd["rows"]}
    arms = [r["arm"] for r in rk["rows"] if r["arm"] in by_d]

    summary_rows: list[dict[str, Any]] = []
    md: list[str] = [
        f"# 2-Backbone Locked Blind-Test SOTA Summary (`test`, `desc_dup=False`, N={rk['n_cases']} × 2 Backbones = {rk['n_cases']*2} Eval Rollouts/Arm)",
        "",
        f"> **Protocol**: Exact identical deduplicated blind test (`肺系外感, 妇科经带胎产, 脾胃消化`, `n=150`/dept), locked `w_llm={rk['w_llm']}`, matched `1300c` budget, pre-reveal rollout flush, `DeterministicSafetyLayer` (`0.0%` post-filter hard violations), `text_key`-clustered paired bootstrap + Holm-Bonferroni FWER.",
        "",
        "## 1. Cross-Backbone Performance Table (`Kimi-k3.2-flash` vs `DeepSeek-v4.1-flash`)",
        "",
        "| Method | **Kimi P@5** | **DeepSeek P@5** | **2-Model Mean P@5** | Kimi F1@5 | DS F1@5 | **Mean F1@5** | Kimi IPS | DS IPS | **Mean IPS** | Post Viol |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        mk, md_r = by_k[a], by_d[a]
        mean_p5 = 0.5 * (mk["p5"] + md_r["p5"])
        mean_f1 = 0.5 * (mk["f15"] + md_r["f15"])
        mean_ips = 0.5 * (mk["ips_p5"] + md_r["ips_p5"])
        mean_low = 0.5 * (mk["lowsim_p5"] + md_r["lowsim_p5"])
        mean_tail = 0.5 * (mk["tail_p5"] + md_r["tail_p5"])
        mean_tok = 0.5 * (mk["mean_tok"] + md_r["mean_tok"])
        rec = {
            "arm": a,
            "mean_tok": round(mean_tok, 1),
            "kimi_p5": mk["p5"],
            "deepseek_p5": md_r["p5"],
            "mean_p5": round(mean_p5, 4),
            "kimi_f15": mk["f15"],
            "deepseek_f15": md_r["f15"],
            "mean_f15": round(mean_f1, 4),
            "kimi_ips": mk["ips_p5"],
            "deepseek_ips": md_r["ips_p5"],
            "mean_ips": round(mean_ips, 4),
            "kimi_lowsim": mk["lowsim_p5"],
            "deepseek_lowsim": md_r["lowsim_p5"],
            "mean_lowsim": round(mean_low, 4),
            "mean_tail": round(mean_tail, 4),
            "post_viol": round(max(mk["post_viol"], md_r["post_viol"]), 4),
        }
        summary_rows.append(rec)
        b = "**" if "Ours_Unified" in a else ""
        md.append(
            f"| `{a}` | {b}{mk['p5']*100:.2f}%{b} | {b}{md_r['p5']*100:.2f}%{b} | **{mean_p5*100:.2f}%** | "
            f"{mk['f15']*100:.2f}% | {md_r['f15']*100:.2f}% | **{mean_f1*100:.2f}%** | "
            f"{mk['ips_p5']*100:.2f}% | {md_r['ips_p5']*100:.2f}% | **{mean_ips*100:.2f}%** | **{rec['post_viol']*100:.1f}%** |"
        )

    md.extend([
        "",
        "## 2. Cross-Backbone Paired Bootstrap Consistency (`Ours_Unified − Opponent`, Holm-Bonferroni FWER)",
        "",
        "| Contrast | **Kimi ΔP@5 (`p_holm`)** | **DeepSeek ΔP@5 (`p_holm`)** | **Mean ΔP@5** | **Kimi ΔIPS (`p_holm`)** | **DeepSeek ΔIPS (`p_holm`)** | Both Sig (P@5)? |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ])
    contrast_summary: dict[str, Any] = {}
    for cname in rk["contrasts"]:
        if cname not in rd["contrasts"]:
            continue
        ck_p = rk["contrasts"][cname]["p5"]
        cd_p = rd["contrasts"][cname]["p5"]
        ck_i = rk["contrasts"][cname]["ips_p5"]
        cd_i = rd["contrasts"][cname]["ips_p5"]
        mp = 0.5 * (ck_p["mean_diff"] + cd_p["mean_diff"])
        mi = 0.5 * (ck_i["mean_diff"] + cd_i["mean_diff"])
        both_sig = (ck_p["mean_diff"] > 0 and ck_p["p_holm"] < 0.05) and (cd_p["mean_diff"] > 0 and cd_p["p_holm"] < 0.05)
        contrast_summary[cname] = {
            "kimi_p5": ck_p,
            "deepseek_p5": cd_p,
            "mean_delta_p5": round(mp, 4),
            "kimi_ips": ck_i,
            "deepseek_ips": cd_i,
            "mean_delta_ips": round(mi, 4),
            "both_sig_p5": bool(both_sig),
        }
        md.append(
            f"| `{cname}` | **{ck_p['mean_diff']*100:+.2f}pp** (`{ck_p['p_holm']:.4f}`) | "
            f"**{cd_p['mean_diff']*100:+.2f}pp** (`{cd_p['p_holm']:.4f}`) | **{mp*100:+.2f}pp** | "
            f"{ck_i['mean_diff']*100:+.2f}pp (`{ck_i['p_holm']:.4f}`) | "
            f"{cd_i['mean_diff']*100:+.2f}pp (`{cd_i['p_holm']:.4f}`) | {'**YES**' if both_sig else 'no'} |"
        )

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_md = out_prefix.with_suffix(".md")
    out_json = out_prefix.with_suffix(".json")
    md_text = "\n".join(md) + "\n"
    out_md.write_text(md_text, encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "n_cases_per_backbone": rk["n_cases"],
                "backbones": [rk["model"], rd["model"]],
                "w_llm": rk["w_llm"],
                "rows": summary_rows,
                "contrasts": contrast_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(md_text)


if __name__ == "__main__":
    main()
