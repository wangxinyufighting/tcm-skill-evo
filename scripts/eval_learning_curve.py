#!/usr/bin/env python3
"""P0-B: Frozen Skill Library Learning Curve (0 -> 50 -> 100 -> 150 -> 250 -> 500) on KECHUAN val100.

Directly tests the core research question:
  As the agent receives more clinical case feedback, do its evolved skills make predictions
  progressively BETTER on unseen cases (not merely more numerous)?

Uses the strict neutral-slot protocol from verify_skill_contribution.py and a shared SQLite cache
so 0 (M0_S0) and 500 (M2/M5) reuse P0-A results with zero redundant API calls.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from tcm_evo.cli import make_llm, resources_from_config
from tcm_evo.config import assert_pure_skill_runtime, load_config
from tcm_evo.eval.metrics import f1, precision_at_k, recall_at_k
from tcm_evo.io import read_json, save_json
from tcm_evo.skill.evidence_gate import apply_evidence_gate
from tcm_evo.skill.graph import SkillGraph
from verify_skill_contribution import (
    _ci,
    _pct,
    _pp,
    clustered_paired_bootstrap,
    run_verification,
)


def _offline_card_stats(graph: SkillGraph, kb, eval_cases: list, *, min_score: float, min_ev: int, max_sk: int, include_links: bool) -> dict:
    syn_active = [c for c in graph.cards.values() if c.status == "active" and c.kind == "syndrome"]
    hr_active = [c for c in graph.cards.values() if c.status == "active" and c.kind == "herb_rule"]
    ev_ge2 = sum(1 for c in syn_active if len(c.evidence) >= 2)
    revised = sum(1 for c in syn_active if len(c.history) > 0)
    h2_cov = h1_cov = any_cov = hi_cov = 0
    for c in eval_cases:
        syn_hits = graph.retrieve_with_scores(
            c.text, kb, limit=max_sk, include_links=include_links and max_sk > 1,
            exclude_cid=c.cid, min_score=min_score, min_evidence=min_ev, encoder=None,
        )
        hr_hits = graph.retrieve_herb_rules(c.text, kb, limit=2, exclude_cid=c.cid)
        if syn_hits:
            h2_cov += 1
            gs = set(c.herbs)
            if any(len(set(card.core_herbs) & gs) / max(1, len(set(card.core_herbs))) >= 0.40 for _, card in syn_hits):
                hi_cov += 1
        if hr_hits:
            h1_cov += 1
        if syn_hits or hr_hits:
            any_cov += 1
    n = max(1, len(eval_cases))
    return {
        "syndrome_active": len(syn_active),
        "syndrome_ev_ge2": ev_ge2,
        "syndrome_revised": revised,
        "herb_rule_active": len(hr_active),
        "h2_cov": round(h2_cov / n, 4),
        "hr_cov": round(h1_cov / n, 4),
        "any_cov": round(any_cov / n, 4),
        "high_overlap_syn_cov": round(hi_cov / n, 4),
    }


def _load_arm_case_scores(out_dir: Path, arm: str, gold_by_cid: dict[str, list[str]]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    p5, r5, f1_1 = {}, {}, {}
    for rf in sorted((out_dir / "rollouts").glob("*.json")):
        ro = read_json(rf)
        cid = ro["case"]["cid"]
        if cid not in gold_by_cid:
            continue
        cd = ro["arms"][arm]
        herbs = cd.get("herbs", []) if cd.get("ok") else []
        g = gold_by_cid[cid]
        p5[cid] = precision_at_k(herbs, g, 5)
        r5[cid] = recall_at_k(herbs, g, 5)
        f1_1[cid] = f1(herbs, g)
    return p5, r5, f1_1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="P0-B Frozen Learning Curve on val")
    parser.add_argument("--run_dir", default="runs/pure_skill_s3a_kechuan_hy4", help="Training run directory with snapshots/")
    parser.add_argument("--steps", default="50,100,150,250,500", help="Comma-separated snapshot steps")
    parser.add_argument("--config", default="configs/pure_skill.yaml")
    parser.add_argument("--out_root", default="runs/p0_learning_curve_val100_hy4")
    parser.add_argument("--cache_path", default="runs/p0_val100_strict_cache.sqlite")
    parser.add_argument("--report_md", default="reports/p0_learning_curve_val100_hy4.md")
    parser.add_argument("--report_json", default="reports/p0_learning_curve_val100_hy4.json")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default="openai_compatible")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include_links", choices=["true", "false"], default="true")
    parser.add_argument("--link_min_score", type=float, default=None)
    parser.add_argument("--avoid_min_support", type=int, default=0)
    parser.add_argument("--clear_syndrome_avoid", action="store_true", default=False)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)

    overrides = list(args.set) + [f"llm.provider={args.llm}"]
    cfg = load_config(args.config, overrides)
    kb, splits, _ = resources_from_config(cfg)
    assert_pure_skill_runtime(cfg, kb)
    eval_cases = splits[args.split][: args.n] if args.n > 0 else splits[args.split]
    gold_by_cid = {c.cid: list(c.herbs) for c in eval_cases}
    group_by_cid = {c.cid: (getattr(c, "text_key", "") or c.cid) for c in eval_cases}
    inc_links = args.include_links == "true"

    steps = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    train_root = Path(args.run_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    llm = make_llm(cfg, Path(args.cache_path))

    step_dirs: dict[int, Path] = {}
    curve_rows: list[dict] = []
    min_sc = float(getattr(cfg.explorer, "min_skill_score", 0.25))
    min_ev = int(getattr(cfg.explorer, "min_skill_evidence", 2))
    max_sk = int(getattr(cfg.explorer, "max_skills", 2))

    gate_enabled = args.avoid_min_support > 0 or args.clear_syndrome_avoid
    try:
        # Evaluate each snapshot with M0_S0 (step 0 cached once), M2_Skill_only (Primary), M5_KG_FullSkill
        for step in steps:
            snap_path = train_root / "snapshots" / f"library_{step:06d}.json"
            if not snap_path.exists():
                if step == steps[-1] and (train_root / "library.json").exists():
                    snap_path = train_root / "library.json"
                else:
                    raise FileNotFoundError(f"missing snapshot: {snap_path}")
            graph = SkillGraph.load(snap_path)
            eval_graph = graph
            gate_stats = None
            if gate_enabled:
                eval_graph, gate_stats = apply_evidence_gate(
                    graph,
                    splits["train"],
                    avoid_min_support=args.avoid_min_support,
                    clear_syndrome_avoid=args.clear_syndrome_avoid,
                )
            s_out = out_root / f"step_{step:04d}"
            arms = ["M0_S0", "M2_Skill_only", "M5_KG_FullSkill"] if step == steps[0] else ["M2_Skill_only", "M5_KG_FullSkill"]
            print(f"\n[curve] === Evaluating frozen snapshot step={step} ({snap_path}) ===", flush=True)
            summary = run_verification(
                cfg,
                kb,
                llm,
                graph,
                eval_cases,
                s_out,
                arms=arms,
                lib_path=str(snap_path),
                workers=args.workers,
                include_links=inc_links,
                link_min_score=args.link_min_score,
                bootstrap_samples=args.bootstrap,
                train_cases=splits["train"] if gate_enabled else None,
                avoid_min_support=args.avoid_min_support,
                clear_syndrome_avoid=args.clear_syndrome_avoid,
            )
            step_dirs[step] = s_out
            stats = _offline_card_stats(
                eval_graph, kb, eval_cases, min_score=min_sc, min_ev=min_ev, max_sk=max_sk, include_links=inc_links
            )
            row_entry = {
                "step": step,
                "library_path": str(snap_path),
                "library_stats": stats,
                "M2_Skill_only": summary["arm_summary"]["M2_Skill_only"],
                "M5_KG_FullSkill": summary["arm_summary"]["M5_KG_FullSkill"],
            }
            if gate_stats is not None:
                row_entry["evidence_gate"] = gate_stats
            curve_rows.append(row_entry)
    finally:
        llm.close()

    # Load per-case scores for step 0 (M0_S0) and every snapshot to compute clustered 10k bootstrap deltas!
    s0_p5, s0_r5, s0_f1 = _load_arm_case_scores(step_dirs[steps[0]], "M0_S0", gold_by_cid)
    m2_scores = {step: _load_arm_case_scores(step_dirs[step], "M2_Skill_only", gold_by_cid) for step in steps}
    m5_scores = {step: _load_arm_case_scores(step_dirs[step], "M5_KG_FullSkill", gold_by_cid) for step in steps}

    for row in curve_rows:
        st = row["step"]
        row["M2_vs_S0"] = {
            "p@5": clustered_paired_bootstrap(m2_scores[st][0], s0_p5, group_by_cid, samples=args.bootstrap, seed=42),
            "r@5": clustered_paired_bootstrap(m2_scores[st][1], s0_r5, group_by_cid, samples=args.bootstrap, seed=42),
            "f1@1": clustered_paired_bootstrap(m2_scores[st][2], s0_f1, group_by_cid, samples=args.bootstrap, seed=42),
        }
        row["M5_vs_S0"] = {
            "p@5": clustered_paired_bootstrap(m5_scores[st][0], s0_p5, group_by_cid, samples=args.bootstrap, seed=42),
            "r@5": clustered_paired_bootstrap(m5_scores[st][1], s0_r5, group_by_cid, samples=args.bootstrap, seed=42),
            "f1@1": clustered_paired_bootstrap(m5_scores[st][2], s0_f1, group_by_cid, samples=args.bootstrap, seed=42),
        }

    progression = {}
    first_st, last_st = steps[0], steps[-1]
    for label, a_st, b_st in [
        (f"{last_st}_vs_{first_st}", last_st, first_st),
        *([(f"{last_st}_vs_150", last_st, 150)] if 150 in step_dirs and last_st != 150 else []),
        *([(f"{last_st}_vs_250", last_st, 250)] if 250 in step_dirs and last_st != 250 else []),
    ]:
        progression[label] = {
            "M2_p@5": clustered_paired_bootstrap(m2_scores[a_st][0], m2_scores[b_st][0], group_by_cid, samples=args.bootstrap, seed=42),
            "M2_r@5": clustered_paired_bootstrap(m2_scores[a_st][1], m2_scores[b_st][1], group_by_cid, samples=args.bootstrap, seed=42),
            "M5_p@5": clustered_paired_bootstrap(m5_scores[a_st][0], m5_scores[b_st][0], group_by_cid, samples=args.bootstrap, seed=42),
            "M5_r@5": clustered_paired_bootstrap(m5_scores[a_st][1], m5_scores[b_st][1], group_by_cid, samples=args.bootstrap, seed=42),
        }

    s0_summary = {
        "p@5": round(sum(s0_p5.values()) / len(s0_p5), 4),
        "r@5": round(sum(s0_r5.values()) / len(s0_r5), 4),
        "f1@1": round(sum(s0_f1.values()) / len(s0_f1), 4),
    }

    report = {
        "n_cases": len(eval_cases),
        "n_text_groups": len(set(group_by_cid.values())),
        "retrieval_config": {
            "min_skill_score": min_sc,
            "min_skill_evidence": min_ev,
            "max_skills": max_sk,
            "include_links": inc_links,
            "link_min_score": args.link_min_score,
        },
        "baseline_M0_S0": s0_summary,
        "curve": curve_rows,
        "progression": progression,
    }
    if gate_enabled:
        report["evidence_gate_config"] = {
            "avoid_min_support": int(args.avoid_min_support),
            "clear_syndrome_avoid": bool(args.clear_syndrome_avoid),
            "herb_rule_gated": False,
        }
    save_json(Path(args.report_json), report)

    lines = [
        f"# P0-B：冻结技能库学习曲线（0 → {' → '.join(map(str, steps))} 例 · KECHUAN `{args.split}` n={len(eval_cases)}）",
        "",
        "> **核心科学检验**：随着流式病例反馈积累，在线演化沉淀的技能是否让未见病例表现**持续变好**（而不仅是卡变多）？",
        f"> - 严格中性槽位去混淆协议，**{len(set(group_by_cid.values()))} 个独立文本组 / {len(eval_cases)} 例**，10,000 次聚类配对 Bootstrap；",
        f"> - 检索参数：`{report['retrieval_config']}`；主方法观察对象：**`M2_Skill_only`（推理零 KG）**，知识增强版：**`M5_KG_FullSkill`**。",
        "",
        "## 1. 冻结学习曲线总表",
        "",
        "| 训练量 | 方证卡 (`ev≥2`/修订) | 药症卡 | H2/药症/任一覆盖 | 高重合方证覆盖 | **`M2_Skill_only` P@5 / R@5** | `M2 − S0` ΔP@5 (95% CI) | **`M5_KG_FullSkill` P@5 / R@5** | `M5 − S0` ΔP@5 (95% CI) |",
        "|---:|---|---:|---|---:|---|---|---|---|",
        f"| **0 (`S0`)** | 0 (0/0) | 0 | 0% / 0% / 0% | 0% | **{_pct(s0_summary['p@5'])}** / {_pct(s0_summary['r@5'])} | 基准 | **{_pct(s0_summary['p@5'])}** / {_pct(s0_summary['r@5'])} | 基准 |",
    ]
    for row in curve_rows:
        st = row["library_stats"]
        m2 = row["M2_Skill_only"]
        m5 = row["M5_KG_FullSkill"]
        d2 = row["M2_vs_S0"]["p@5"]
        d5 = row["M5_vs_S0"]["p@5"]
        lines.append(
            f"| **{row['step']}** | {st['syndrome_active']} ({st['syndrome_ev_ge2']}/{st['syndrome_revised']}) | "
            f"{st['herb_rule_active']} | {_pct(st['h2_cov'])} / {_pct(st['hr_cov'])} / {_pct(st['any_cov'])} | "
            f"{_pct(st['high_overlap_syn_cov'])} | "
            f"**{_pct(m2['p@5'])}** / {_pct(m2['r@5'])} | {_pp(d2['mean_difference'])} {_ci(d2)} | "
            f"**{_pct(m5['p@5'])}** / {_pct(m5['r@5'])} | {_pp(d5['mean_difference'])} {_ci(d5)} |"
        )
    lines.append("")
    lines.append("## 2. 规模推进净进步检验（后期快照 vs 早期快照，10,000 次聚类 Bootstrap）")
    lines.append("")
    lines.append("| 阶段对比 | `M2_Skill_only` ΔP@5 (95% CI) | `M2_Skill_only` ΔR@5 (95% CI) | `M5_KG_FullSkill` ΔP@5 (95% CI) | `M5_KG_FullSkill` ΔR@5 (95% CI) |")
    lines.append("|---|---|---|---|---|")
    for label, pr in progression.items():
        lines.append(
            f"| `{label}` | {_pp(pr['M2_p@5']['mean_difference'])} {_ci(pr['M2_p@5'])} | "
            f"{_pp(pr['M2_r@5']['mean_difference'])} {_ci(pr['M2_r@5'])} | "
            f"{_pp(pr['M5_p@5']['mean_difference'])} {_ci(pr['M5_p@5'])} | "
            f"{_pp(pr['M5_r@5']['mean_difference'])} {_ci(pr['M5_r@5'])} |"
        )
    lines.append("")
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"[curve] wrote {args.report_md} and {args.report_json}")


if __name__ == "__main__":
    main()
