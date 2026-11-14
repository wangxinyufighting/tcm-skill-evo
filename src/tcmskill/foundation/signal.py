"""先量信号再学习：只读训练运行的 steps/*.json，不调 API。

回答"这组候选里有没有可学的东西"：
- 各视角平均 F1（并区分普通候选 / 用了工作技能的探索候选）；
- k 选 1 上限（事后挑每例最好的候选）与平均 F1 之差；上限 − 平均 < 阈值（默认 0.05）即判定无可学内容；
- 全 0 病例占比（所有候选 F1 都是 0，组内比较没有信息）、所有候选处方完全相同的占比；
- 优劣对里两方只差一味药的占比（差异太小，优化器很难从中总结出可迁移的规律）。
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..metrics import bootstrap_ci


def _f1(candidate) -> float:
    scores = candidate.get("assessment", {}).get("scores", {})
    return float(scores.get("f1", 0.0) or 0.0)


def _view(candidate) -> str:
    packet = candidate.get("packet") or {}
    return str(packet.get("view") or candidate.get("output", {}).get("view") or "unknown")


def _herbs(candidate) -> frozenset:
    return frozenset(candidate.get("output", {}).get("herbs") or [])


def load_groups(run_dir) -> list[dict]:
    """按步骤顺序读出全部练习病例；同一 cid 只保留第一次出现。"""
    steps = sorted(Path(run_dir, "steps").glob("step_*.json"))
    if not steps:
        raise FileNotFoundError(f"{run_dir}/steps 下没有 step_*.json")
    seen, groups = set(), []
    for path in steps:
        row = json.loads(path.read_text(encoding="utf-8"))
        for g in row.get("groups", []):
            if g["cid"] in seen or not g.get("candidates"):
                continue
            seen.add(g["cid"])
            groups.append({**g, "_step": row.get("step")})
    return groups


def _pairs(group, min_gap):
    """已保存的优劣对；旧文件没有时按 F1 差 ≥ min_gap 重算（只用于计数，不影响训练）。"""
    if isinstance(group.get("preferences"), list):
        return [(p["better"], p["worse"], p.get("basis", "reference_f1")) for p in group["preferences"]]
    cands = group["candidates"]
    return [(i, j, "reference_f1") for i, a in enumerate(cands) for j, b in enumerate(cands)
            if i != j and _f1(a) - _f1(b) >= min_gap]


def measure_run(run_dir, threshold: float = 0.05, min_gap: float = 0.05) -> dict:
    groups = load_groups(run_dir)
    per_view, per_view_kind = defaultdict(list), defaultdict(list)
    case_mean, case_max, case_gap, sizes = [], [], [], Counter()
    all_zero = identical = 0
    for g in groups:
        cands = g["candidates"]
        f1s = [_f1(c) for c in cands]
        sizes[len(cands)] += 1
        for c, f in zip(cands, f1s):
            per_view[_view(c)].append(f)
            kind = "explore" if c.get("working_skill_id") else "base"
            per_view_kind[f"{_view(c)}/{kind}"].append(f)
        case_mean.append(float(np.mean(f1s)))
        case_max.append(max(f1s))
        case_gap.append(max(f1s) - float(np.mean(f1s)))
        all_zero += all(f <= 1e-12 for f in f1s)
        identical += len({_herbs(c) for c in cands}) == 1

    # 只有每例都有该视角时，"固定用某一视角"才可直接与上限比较
    views = sorted(per_view)
    best_view = max(views, key=lambda v: np.mean(per_view[v])) if views else None
    pairs = Counter()
    sym_sizes = Counter()
    one_herb = one_swap = total_pairs = 0
    one_by_basis = Counter()
    pair_f1_deltas = []
    for g in groups:
        cands = g["candidates"]
        for better, worse, basis in _pairs(g, min_gap):
            a, b = _herbs(cands[better]), _herbs(cands[worse])
            total_pairs += 1
            pairs[basis] += 1
            d = len(a ^ b)
            sym_sizes[min(d, 10)] += 1
            one_herb += d == 1
            one_by_basis[basis] += d == 1
            one_swap += max(len(a - b), len(b - a)) <= 1 and d > 0
            pair_f1_deltas.append(_f1(cands[better]) - _f1(cands[worse]))
    mean_f1, oracle = float(np.mean(case_mean)), float(np.mean(case_max))
    gap = oracle - mean_f1
    result = {
        "run_dir": str(run_dir), "n_cases": len(groups), "candidates_per_case": dict(sorted(sizes.items())),
        "per_view_f1": {v: {"mean": float(np.mean(x)), "n": len(x)} for v, x in sorted(per_view.items())},
        "per_view_kind_f1": {v: {"mean": float(np.mean(x)), "n": len(x)} for v, x in sorted(per_view_kind.items())},
        "mean_f1": mean_f1, "oracle_f1": oracle, "oracle_minus_mean": gap,
        "oracle_minus_mean_ci95": bootstrap_ci(case_gap),
        "best_view": best_view, "best_view_f1": float(np.mean(per_view[best_view])) if best_view else None,
        "oracle_minus_best_view": oracle - float(np.mean(per_view[best_view])) if best_view else None,
        "all_zero_rate": all_zero / len(groups) if groups else None,
        "identical_prescriptions_rate": identical / len(groups) if groups else None,
        "preference_pairs": total_pairs, "pairs_by_basis": dict(pairs),
        "pairs_one_herb_diff_rate": one_herb / total_pairs if total_pairs else None,
        "pairs_one_herb_diff_rate_by_basis": {b: one_by_basis[b] / n for b, n in pairs.items()},
        "pairs_at_most_one_swap_rate": one_swap / total_pairs if total_pairs else None,
        "pair_symmetric_diff_hist": {(f"{k}+" if k == 10 else str(k)): v for k, v in sorted(sym_sizes.items())},
        "pair_mean_f1_delta": float(np.mean(pair_f1_deltas)) if pair_f1_deltas else None,
        "cases_with_pairs_rate": sum(bool(_pairs(g, min_gap)) for g in groups) / len(groups) if groups else None,
        "threshold": threshold,
        "learnable": gap >= threshold - 1e-9,
    }
    return result


def signal_report(results: list[dict]) -> str:
    def f(x, d=3):
        return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))

    lines = ["# 候选信号测量（只读 steps，不调 API）", ""]
    lines.append("| run | 病例 | 平均 F1 | 上限 | 上限−平均 | 最好单视角 | 上限−最好视角 | 全 0 | 处方全同 | 优劣对 | 只差一味 | ≤一味替换 | 判断 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        verdict = "有可学差异" if r["learnable"] else f"无可学内容（< {r['threshold']:.2f}）"
        lines.append(f"| {Path(r['run_dir']).name} | {r['n_cases']} | {f(r['mean_f1'])} | {f(r['oracle_f1'])} | "
                     f"{f(r['oracle_minus_mean'])} | {r['best_view']} {f(r['best_view_f1'])} | {f(r['oracle_minus_best_view'])} | "
                     f"{f(r['all_zero_rate'])} | {f(r['identical_prescriptions_rate'])} | {r['preference_pairs']} | "
                     f"{f(r['pairs_one_herb_diff_rate'])} | {f(r['pairs_at_most_one_swap_rate'])} | {verdict} |")
    for r in results:
        lines += ["", f"## {Path(r['run_dir']).name}", "", "| 视角 / 来源 | 平均 F1 | 候选数 |", "|---|---|---|"]
        for name, v in {**r["per_view_f1"], **r["per_view_kind_f1"]}.items():
            lines.append(f"| {name} | {v['mean']:.3f} | {v['n']} |")
        lines.append("")
        lo, hi = r["oracle_minus_mean_ci95"]
        lines.append(f"- 上限−平均 95% CI：[{lo:.3f}, {hi:.3f}]；每例候选数：{r['candidates_per_case']}")
        by_basis = "；".join(f"{b} {v:.3f}" for b, v in r["pairs_one_herb_diff_rate_by_basis"].items())
        lines.append(f"- 只差一味药的占比（按来源）：{by_basis or '—'}（reference_f1 = F1 差 ≥ min_gap；knowledge_tiebreak = F1 相同、知识支持更好）")
        lines.append(f"- 优劣对来源：{r['pairs_by_basis']}；有优劣对的病例占比 {f(r['cases_with_pairs_rate'])}；"
                     f"优劣对平均 F1 差 {f(r['pair_mean_f1_delta'])}")
        lines.append(f"- 优劣对两方处方的对称差（味数）分布：{r['pair_symmetric_diff_hist']}")
    lines += ["", "说明：上限是事后按原方挑出的每例最好候选，不可部署；它只说明候选之间是否存在可被学习的差异。",
              "全 0 的病例里所有候选都与原方无交集，组内比较不提供信号；只差一味药的优劣对，差异多半来自单味药的偶然命中。"]
    return "\n".join(lines)
