#!/usr/bin/env python3
"""Zero-API Stage 3B retrieval sweep strictly on the VAL split (never touches test).

Compares pure-skill symbolic retrieval across (min_skill_score, max_skills, min_skill_evidence)
on KECHUAN val(100), reporting H2 coverage, true-positive coverage (best_card_acc >= 0.4),
card accuracy, false-retrieval rate (acc < 0.2), and library health.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.config import load_config
from tcm_evo.skill.graph import SkillGraph

KECHUAN_BLOCK_TERMS = ["咳嗽", "咳逆", "咳血", "喘", "哮", "肺痿", "肺痈"]


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def evaluate_library_on_val(
    label: str,
    lib_path: Path,
    kb,
    val_cases: list,
    *,
    score_grid: list[float],
    max_skills_grid: list[int],
    min_ev_grid: list[int],
) -> dict:
    graph = SkillGraph.load(lib_path)
    syn_active = [c for c in graph.cards.values() if c.status == "active" and c.kind == "syndrome"]
    hr_active = [c for c in graph.cards.values() if c.status == "active" and c.kind == "herb_rule"]
    ev_dist = dict(sorted(Counter(len(c.evidence) for c in syn_active).items()))
    ev_ge2 = sum(1 for c in syn_active if len(c.evidence) >= 2)
    revised = sum(1 for c in syn_active if len(c.history) > 0)
    used_train = sum(1 for c in syn_active if any(int(v.get("uses", 0)) > 0 for v in c.stats.values()))

    val_texts = [c.text for c in val_cases]
    all_trigs = [t for c in syn_active for t in c.trigger if t]
    zero_trigs = sum(1 for t in all_trigs if not any(t in txt for txt in val_texts))

    health = {
        "label": label,
        "library_path": str(lib_path),
        "syndrome_active": len(syn_active),
        "herb_rule_active": len(hr_active),
        "ev_ge2_count": ev_ge2,
        "ev_ge2_share": round(ev_ge2 / max(1, len(syn_active)), 4),
        "ev_dist": {str(k): v for k, v in ev_dist.items()},
        "revised_syndrome": revised,
        "used_in_train_syndrome": used_train,
        "avg_triggers_per_card": round(_mean([float(len(c.trigger)) for c in syn_active]), 2),
        "avg_trigger_chars": round(_mean([float(len(t)) for t in all_trigs]), 2),
        "zero_hit_triggers_on_val_share": round(zero_trigs / max(1, len(all_trigs)), 4),
    }

    # Precompute full ranked lists per val case for min_ev=1 and min_ev=2 (fast & deterministic).
    ranked_by_ev: dict[int, list[tuple[object, list[tuple[float, object]]]]] = {}
    for min_ev in sorted(set(min_ev_grid)):
        rows = []
        for case in val_cases:
            ranked = graph.retrieve_with_scores(
                case.text,
                kb,
                limit=max(max_skills_grid) + 4,
                include_links=True,
                exclude_cid=case.cid,
                min_score=0.0,
                min_evidence=min_ev,
                encoder=None,
            )
            rows.append((case, ranked))
        ranked_by_ev[min_ev] = rows

    grid_rows = []
    n_val = len(val_cases)
    for min_ev in min_ev_grid:
        for min_sc in score_grid:
            for max_k in max_skills_grid:
                h2_n = 0
                tp_cases = 0
                all_false_cases = 0
                card_accs: list[float] = []
                best_accs: list[float] = []
                false_cards = 0
                for case, ranked in ranked_by_ev[min_ev]:
                    # Re-apply exact min_score filtering on primary hits (links already follow primary hits)
                    hits = graph.retrieve_with_scores(
                        case.text,
                        kb,
                        limit=max_k,
                        include_links=True,
                        exclude_cid=case.cid,
                        min_score=min_sc,
                        min_evidence=min_ev,
                        encoder=None,
                    )
                    if not hits:
                        continue
                    h2_n += 1
                    gold_set = set(case.herbs)
                    accs = [
                        len(set(card.core_herbs) & gold_set) / max(1, len(set(card.core_herbs)))
                        for _, card in hits
                    ]
                    card_accs.extend(accs)
                    best_a = max(accs)
                    best_accs.append(best_a)
                    if best_a >= 0.40:
                        tp_cases += 1
                    if all(a < 0.20 for a in accs):
                        all_false_cases += 1
                    false_cards += sum(1 for a in accs if a < 0.20)
                grid_rows.append({
                    "min_evidence": min_ev,
                    "min_skill_score": min_sc,
                    "max_skills": max_k,
                    "h2_n": h2_n,
                    "h2_coverage": round(h2_n / max(1, n_val), 4),
                    "tp_cases_ge04": tp_cases,
                    "tp_coverage_ge04": round(tp_cases / max(1, n_val), 4),
                    "all_false_cases": all_false_cases,
                    "net_good_minus_false_cases": tp_cases - all_false_cases,
                    "avg_cards_per_h2": round(len(card_accs) / max(1, h2_n), 2),
                    "card_acc_mean": round(_mean(card_accs), 4),
                    "best_card_acc_mean": round(_mean(best_accs), 4),
                    "false_retrieval_rate_card": round(false_cards / max(1, len(card_accs)), 4),
                })

    return {"health": health, "grid": grid_rows}


def render_md(reports: list[dict], n_val: int) -> str:
    lines = [
        f"# Stage 3B Pure-Skill Retrieval Sweep (Strictly KECHUAN `val` n={n_val}, 0 API Calls)",
        "",
        "> **Split Discipline**: Evaluated strictly on `val` only; `test` is never touched.",
        "",
        "## 1. Library Health Comparison",
        "",
        "| Library | Active Syndrome | `ev≥2` (Share) | `ev` Dist | Revised | Used in Train | Avg Triggers / Chars | Zero-Hit Triggers on `val` |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for rep in reports:
        h = rep["health"]
        lines.append(
            f"| `{h['label']}` | {h['syndrome_active']} | {h['ev_ge2_count']} ({_pct(h['ev_ge2_share'])}) | "
            f"`{json.dumps(h['ev_dist'])}` | {h['revised_syndrome']} | {h['used_in_train_syndrome']} | "
            f"{h['avg_triggers_per_card']:.2f} / {h['avg_trigger_chars']:.2f} | {_pct(h['zero_hit_triggers_on_val_share'])} |"
        )
    lines.append("")
    lines.append("## 2. Retrieval Threshold & `max_skills` Sweep on `val`")
    lines.append("")
    for rep in reports:
        h = rep["health"]
        lines.append(f"### `{h['label']}` (`{h['library_path']}`)")
        lines.append("")
        lines.append("| `min_ev` | `min_score` | `max_k` | H2 Cov (n) | TP Cov `acc≥0.4` (n) | All-False Cases | Net `TP - False` | Card Acc | Best-Card Acc | False Card Rate |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in rep["grid"]:
            lines.append(
                f"| {row['min_evidence']} | {row['min_skill_score']:.2f} | {row['max_skills']} | "
                f"{_pct(row['h2_coverage'])} ({row['h2_n']}) | **{_pct(row['tp_coverage_ge04'])}** ({row['tp_cases_ge04']}) | "
                f"{row['all_false_cases']} | {row['net_good_minus_false_cases']:+d} | "
                f"{_pct(row['card_acc_mean'])} | {_pct(row['best_card_acc_mean'])} | {_pct(row['false_retrieval_rate_card'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Zero-API pure-skill retrieval sweep strictly on val")
    parser.add_argument(
        "--lib",
        action="append",
        default=[],
        help="label=path/to/library.json (repeatable)",
    )
    parser.add_argument("--n_val", type=int, default=100)
    parser.add_argument("--out_md", default="reports/sweep_pure_retrieval_val.md")
    parser.add_argument("--out_json", default="reports/sweep_pure_retrieval_val.json")
    args = parser.parse_args(argv)

    specs = []
    if args.lib:
        for item in args.lib:
            label, path = item.split("=", 1)
            specs.append((label, Path(path)))
    else:
        for label, path in [
            ("v51_150", Path("runs/kd_cse_v51_kechuan/library.json")),
            ("s3a_150", Path("runs/pure_skill_s3a_kechuan/library.json")),
        ]:
            if path.exists():
                specs.append((label, path))

    cfg = load_config(
        "configs/pure_skill.yaml",
        [
            f"data.block_terms={json.dumps(KECHUAN_BLOCK_TERMS, ensure_ascii=False)}",
            "data.n_train=0",
            f"data.n_val={args.n_val}",
            "data.n_test=0",
        ],
    )
    kb, splits, _ = resources_from_config(cfg)
    val_cases = splits["val"]

    reports = []
    for label, lib_path in specs:
        print(f"[sweep_val] evaluating {label} ({lib_path}) on val(n={len(val_cases)})...", flush=True)
        reports.append(
            evaluate_library_on_val(
                label,
                lib_path,
                kb,
                val_cases,
                score_grid=[0.10, 0.15, 0.20, 0.25],
                max_skills_grid=[2, 3, 5],
                min_ev_grid=[2, 1],
            )
        )

    out_md = Path(args.out_md)
    out_json = Path(args.out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"n_val": len(val_cases), "reports": reports}, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_md(reports, len(val_cases)), encoding="utf-8")
    print(f"[sweep_val] wrote {out_md} and {out_json}")


if __name__ == "__main__":
    main()
