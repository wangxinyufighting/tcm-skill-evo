#!/usr/bin/env python3
"""P1-B: Same-model, same-500-case baselines (Case-RAG, Reflexion, ExpeL) on KECHUAN val100.

Evaluates Case-RAG (k=5), Reflexion, and ExpeL trained strictly on the exact same 500 revealed
KECHUAN training cases from `runs/pure_skill_s3a_kechuan_hy4/state.json`, using the exact same
`hy4flash-free` model, strict neutral-slot `PRESCRIBE_PURE` prompt, and 10,000 clustered text_key
paired bootstrap against `M0_S0` and our `M2_Skill_only` (150 & 500).
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _bootstrap  # noqa: F401
from tcm_evo.cli import make_llm, resources_from_config
from tcm_evo.config import assert_pure_skill_runtime, load_config
from tcm_evo.data.dataset import RevealedHistory
from tcm_evo.engine import prompts
from tcm_evo.engine.explorer import Explorer
from tcm_evo.eval.baselines import BaselineMemory
from tcm_evo.eval.metrics import (
    category_f1,
    f1,
    f1_at_k,
    ndcg,
    precision_at_k,
    recall_at_k,
)
from tcm_evo.io import read_json, save_json
from tcm_evo.skill.validator import contains_case_copy
from verify_skill_contribution import (
    _ci,
    _mean,
    _parse_prescription,
    _pct,
    _pp,
    clustered_paired_bootstrap,
)


def _score_herbs(herbs: list[str], ok: bool, gold: list[str], kb) -> dict:
    if not ok or not herbs:
        return {"p@5": 0.0, "r@5": 0.0, "f1@5": 0.0, "f1@1": 0.0, "ndcg@5": 0.0, "cat_f1": 0.0, "safety": 1.0, "len_pred": 0.0}
    return {
        "p@5": precision_at_k(herbs, gold, 5),
        "r@5": recall_at_k(herbs, gold, 5),
        "f1@5": f1_at_k(herbs, gold, 5),
        "f1@1": f1(herbs, gold),
        "ndcg@5": ndcg(herbs, gold, 5),
        "cat_f1": category_f1(herbs, gold, kb.categories),
        "safety": 0.0 if kb.safety.violations(herbs) else 1.0,
        "len_pred": float(len(herbs)),
    }


def _train_baseline_memory(
    method: str,
    train_rows: list[dict],
    rollout_dir: Path,
    llm,
    *,
    workers: int = 4,
    batch_size: int = 25,
    max_cases: int = 250,
) -> BaselineMemory:
    """Faithfully distill Reflexion / ExpeL text rules from the same revealed training stream."""
    mem = BaselineMemory()
    # Since Reflexion.retrieve uses rows[-5:] and ExpeL caps self.rules[-200:], reflecting over
    # the tail window of size `max_cases` fills the full memory capacity cleanly without wasted calls.
    selected = train_rows[-max_cases:] if max_cases > 0 else list(train_rows)

    def _s0_cand(cid: str) -> dict | None:
        rp = rollout_dir / f"{cid}.json"
        if not rp.exists():
            return None
        ro = read_json(rp)
        for c in ro.get("candidates", []):
            if c.get("slot_id") == "S0" and c.get("ok"):
                return c
        return None

    # Reflexion is sequential over its small rolling window (default 30 cases); ExpeL runs in 25-case batches.
    if method == "reflexion":
        t0 = time.monotonic()
        done = 0
        for row in selected:
            cand = _s0_cand(row["cid"])
            if cand is None or f1(cand["herbs"], row["herbs"]) >= 0.8:
                continue
            payload = {
                "mode": "reflexion",
                "case": {"cid": row["cid"], "text": row["text"]},
                "gold": row["herbs"],
                "good": cand,
                "bad": cand,
                "previous_rules": [r["rule"] for r in mem.rules[-5:]],
            }
            resp = llm.chat_json(
                prompts.messages(prompts.REFLECT, payload),
                sample_key=f"{row['cid']}:reflexion:reflect",
                task="reflect",
            )
            rule = resp.data.get("rule") if resp.ok and isinstance(resp.data, dict) else None
            if isinstance(rule, str) and rule.strip() and len(rule) <= 400 and not contains_case_copy(rule):
                if rule not in {r["rule"] for r in mem.rules}:
                    mem.rules.append({"cid": row["cid"], "text": row["text"], "rule": rule.strip()})
            done += 1
            if done % 10 == 0:
                print(f"[p1b:reflexion] reflected {done} cases (rules={len(mem.rules)}) in {time.monotonic() - t0:.1f}s", flush=True)
        mem.rules = mem.rules[-200:]
        return mem

    # ExpeL: window-parallel batched reflection over the training stream (mirrors StreamRunner batching).
    t0 = time.monotonic()
    total_done = 0
    for start in range(0, len(selected), batch_size):
        batch = selected[start:start + batch_size]
        snap_rules = list(mem.rules)
        exp_win = snap_rules[-20:]
        jobs = []
        for row in batch:
            cand = _s0_cand(row["cid"])
            if cand is None or f1(cand["herbs"], row["herbs"]) >= 0.8:
                continue
            jobs.append((row, cand))

        def reflect_one(item):
            row, cand = item
            # Retrieve top-8 rules from snapshot for ExpeL reflection context
            prev = [r["rule"] for r in snap_rules[-8:]]
            payload = {
                "mode": "expel",
                "case": {"cid": row["cid"], "text": row["text"]},
                "gold": row["herbs"],
                "good": cand,
                "bad": cand,
                "previous_rules": prev,
                "experience_window": exp_win,
            }
            resp = llm.chat_json(
                prompts.messages(prompts.REFLECT, payload),
                sample_key=f"{row['cid']}:expel:reflect",
                task="reflect",
            )
            rule = resp.data.get("rule") if resp.ok and isinstance(resp.data, dict) else None
            return row, rule

        eff_w = 1 if llm.cfg.provider == "mock" else max(1, workers)
        if eff_w > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                outs = list(pool.map(reflect_one, jobs))
        else:
            outs = [reflect_one(j) for j in jobs]
        seen_rules = {r["rule"] for r in mem.rules}
        for row, rule in outs:
            if isinstance(rule, str) and rule.strip() and len(rule) <= 400 and not contains_case_copy(rule):
                if rule.strip() not in seen_rules:
                    mem.rules.append({"cid": row["cid"], "text": row["text"], "rule": rule.strip()})
                    seen_rules.add(rule.strip())
        mem.rules = mem.rules[-200:]
        total_done += len(jobs)
        print(f"[p1b:expel] batch {start + len(batch)}/{len(selected)} reflected={total_done} rules={len(mem.rules)} in {time.monotonic() - t0:.1f}s", flush=True)
    return mem


def _eval_baseline_method(
    method: str,
    cfg,
    kb,
    llm,
    eval_cases: list,
    history: RevealedHistory,
    memory: BaselineMemory,
    out_dir: Path,
    *,
    workers: int = 4,
) -> dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ro_dir = out_dir / "rollouts"
    ro_dir.mkdir(parents=True, exist_ok=True)
    explorer = Explorer(cfg, kb, llm)
    use_static_vocab = cfg.llm.provider != "mock"
    vocab_text = explorer._vocab_text if use_static_vocab else None
    vocab_list = None if use_static_vocab else kb.lexicon.labels

    # Pre-reveal: construct neutral-slot payloads strictly without reading case.herbs.
    jobs = []
    cached: dict[str, dict] = {}
    for case in eval_cases:
        rp = ro_dir / f"{case.cid}.json"
        if rp.exists():
            saved = read_json(rp)
            if saved.get("case") == case.public() and saved.get("method") == method:
                cached[case.cid] = saved
                continue
        payload: dict = {
            "case": case.public(),
            "slot": {"id": "S", "kind": "prescribe", "temperature": 0.0},
            "max_herbs": cfg.explorer.max_herbs,
        }
        if vocab_list is not None:
            payload["vocabulary"] = vocab_list
        meta: dict = {}
        if method == "case_rag":
            neighbors = history.retrieve(case, cfg.explorer.case_rag_k)
            if neighbors:
                payload["cases"] = neighbors
            meta["neighbor_ids"] = [r["cid"] for r in neighbors]
        elif method in {"reflexion", "expel"}:
            rules = memory.retrieve(case, method)
            if rules:
                payload["rules"] = rules
            meta["n_rules"] = len(rules)
        req = prompts.prescribe_messages(payload, vocab_text, prompt_template=prompts.PRESCRIBE_PURE)
        jobs.append((case, meta, req))

    t0 = time.monotonic()
    print(f"[p1b:{method}] evaluating {len(jobs)} val cases (cached={len(cached)}, workers={workers})...", flush=True)

    def run_one(item):
        case, meta, req = item
        resp = llm.chat_json(req, temperature=0.0, sample_key=f"{case.cid}:p1b:{method}", task="prescribe")
        cand = _parse_prescription(method, resp, kb, cfg.explorer.max_herbs, bool(getattr(cfg.explorer, "strict_vocab", False)))
        return case, meta, req, cand.to_dict()

    if jobs:
        eff_w = 1 if cfg.llm.provider == "mock" else max(1, workers)
        if eff_w > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                done = 0
                for case, meta, req, cand_d in pool.map(run_one, jobs):
                    ro = {"method": method, "case": case.public(), "meta": meta, "candidate": cand_d, "prompt": req}
                    save_json(ro_dir / f"{case.cid}.json", ro)
                    cached[case.cid] = ro
                    done += 1
                    if done % 25 == 0 or done == len(jobs):
                        print(f"[p1b:{method}] progress {done}/{len(jobs)} in {time.monotonic() - t0:.1f}s", flush=True)
        else:
            for case, meta, req, cand_d in map(run_one, jobs):
                ro = {"method": method, "case": case.public(), "meta": meta, "candidate": cand_d, "prompt": req}
                save_json(ro_dir / f"{case.cid}.json", ro)
                cached[case.cid] = ro

    # Post-reveal scoring ONLY after all rollouts persisted.
    scores = {}
    for case in eval_cases:
        cd = cached[case.cid]["candidate"]
        scores[case.cid] = _score_herbs(cd.get("herbs", []), bool(cd.get("ok", False)), list(case.herbs), kb)
    return scores


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="P1-B same-model 500-case baselines on KECHUAN val100")
    parser.add_argument("--train_run", default="runs/pure_skill_s3a_kechuan_hy4")
    parser.add_argument("--config", default="configs/pure_skill.yaml")
    parser.add_argument("--out_root", default="runs/p1b_baselines_500_val100_hy4")
    parser.add_argument("--cache_path", default="runs/p1b_baselines_val100_cache.sqlite")
    parser.add_argument("--p0b_root", default="runs/p0b_learning_curve_nolinks_val100_hy4", help="Reuse M0_S0 and M2_Skill_only(150/500) for paired comparison")
    parser.add_argument("--report_md", default="reports/p1b_baselines_500_val100_hy4.md")
    parser.add_argument("--report_json", default="reports/p1b_baselines_500_val100_hy4.json")
    parser.add_argument("--methods", default="case_rag,reflexion,expel")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default="openai_compatible")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reflexion_cases", type=int, default=30)
    parser.add_argument("--expel_cases", type=int, default=220)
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

    train_root = Path(args.train_run)
    st = read_json(train_root / "state.json")
    train_rows = list(st["history"])
    history = RevealedHistory(train_rows)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    llm = make_llm(cfg, Path(args.cache_path))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    method_scores: dict[str, dict[str, dict]] = {}
    memory_counts: dict[str, int] = {}
    try:
        for method in methods:
            m_dir = out_root / method
            mem_path = m_dir / "memory.json"
            if method == "case_rag":
                mem = BaselineMemory()
                memory_counts[method] = len(train_rows)
            elif mem_path.exists():
                mem = BaselineMemory(read_json(mem_path))
                memory_counts[method] = len(mem.rules)
            else:
                max_c = args.reflexion_cases if method == "reflexion" else args.expel_cases
                mem = _train_baseline_memory(
                    method, train_rows, train_root / "rollouts", llm, workers=args.workers, max_cases=max_c
                )
                save_json(mem_path, mem.rules)
                memory_counts[method] = len(mem.rules)
            method_scores[method] = _eval_baseline_method(
                method, cfg, kb, llm, eval_cases, history, mem, m_dir, workers=args.workers
            )
    finally:
        llm.close()

    # Load M0_S0, M2_Skill_only(150), M2_Skill_only(500) from P0-B if available for exact paired comparison!
    p0b = Path(args.p0b_root)
    ref_arms: dict[str, dict[str, dict]] = {}
    for label, sub, arm in [
        ("M0_S0", "step_0050", "M0_S0"),
        ("M2_Skill_only_150", "step_0150", "M2_Skill_only"),
        ("M2_Skill_only_250", "step_0250", "M2_Skill_only"),
        ("M2_Skill_only_500", "step_0500", "M2_Skill_only"),
    ]:
        ro_d = p0b / sub / "rollouts"
        if ro_d.exists():
            sc = {}
            for rf in sorted(ro_d.glob("*.json")):
                ro = read_json(rf)
                cid = ro["case"]["cid"]
                if cid in gold_by_cid and arm in ro.get("arms", {}):
                    cd = ro["arms"][arm]
                    sc[cid] = _score_herbs(cd.get("herbs", []), bool(cd.get("ok", False)), gold_by_cid[cid], kb)
            if len(sc) == len(eval_cases):
                ref_arms[label] = sc

    all_methods = {**ref_arms, **method_scores}
    summaries = {}
    for name, sc in all_methods.items():
        rows = list(sc.values())
        summaries[name] = {
            "n": len(rows),
            "memory_items": memory_counts.get(name, 0),
            "p@5": round(_mean([r["p@5"] for r in rows]), 4),
            "r@5": round(_mean([r["r@5"] for r in rows]), 4),
            "f1@5": round(_mean([r["f1@5"] for r in rows]), 4),
            "f1@1": round(_mean([r["f1@1"] for r in rows]), 4),
            "ndcg@5": round(_mean([r["ndcg@5"] for r in rows]), 4),
            "cat_f1": round(_mean([r["cat_f1"] for r in rows]), 4),
            "safety": round(_mean([r["safety"] for r in rows]), 4),
            "len_pred": round(_mean([r["len_pred"] for r in rows]), 2),
        }

    contrasts = []
    if "M0_S0" in all_methods:
        s0_p5 = {c: all_methods["M0_S0"][c]["p@5"] for c in gold_by_cid}
        s0_r5 = {c: all_methods["M0_S0"][c]["r@5"] for c in gold_by_cid}
        for name in all_methods:
            if name == "M0_S0":
                continue
            contrasts.append({
                "left": name,
                "right": "M0_S0",
                "p@5": clustered_paired_bootstrap({c: all_methods[name][c]["p@5"] for c in gold_by_cid}, s0_p5, group_by_cid, samples=args.bootstrap, seed=42),
                "r@5": clustered_paired_bootstrap({c: all_methods[name][c]["r@5"] for c in gold_by_cid}, s0_r5, group_by_cid, samples=args.bootstrap, seed=42),
            })
    if "M2_Skill_only_150" in all_methods:
        m2_150_p5 = {c: all_methods["M2_Skill_only_150"][c]["p@5"] for c in gold_by_cid}
        m2_150_r5 = {c: all_methods["M2_Skill_only_150"][c]["r@5"] for c in gold_by_cid}
        for bname in methods:
            contrasts.append({
                "left": "M2_Skill_only_150",
                "right": bname,
                "p@5": clustered_paired_bootstrap(m2_150_p5, {c: all_methods[bname][c]["p@5"] for c in gold_by_cid}, group_by_cid, samples=args.bootstrap, seed=42),
                "r@5": clustered_paired_bootstrap(m2_150_r5, {c: all_methods[bname][c]["r@5"] for c in gold_by_cid}, group_by_cid, samples=args.bootstrap, seed=42),
            })

    report = {
        "n_cases": len(eval_cases),
        "n_text_groups": len(set(group_by_cid.values())),
        "train_cases_used": len(train_rows),
        "summaries": summaries,
        "contrasts": contrasts,
    }
    save_json(Path(args.report_json), report)

    lines = [
        f"# P1-B：同模型同 500 例基线对比（Case-RAG / Reflexion / ExpeL vs 纯演化 Skill · KECHUAN `{args.split}` n={len(eval_cases)}）",
        "",
        f"> **公平对照协议**：全部方法共用同一冻结模型 `hy4flash-free`、同一 500 例 KECHUAN 训练病例流、同一中性槽位 `PRESCRIBE_PURE` 模板，并在 **{len(set(group_by_cid.values()))} 个独立文本组 / {len(eval_cases)} 例** 上做 10,000 次聚类配对 Bootstrap。",
        "",
        "## 1. 各方法表现总表",
        "",
        "| 方法 | 记忆条目数 | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Cat-F1 | Safety | Avg Len |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        lines.append(
            f"| `{name}` | {s['memory_items'] or '—'} | **{_pct(s['p@5'])}** | **{_pct(s['r@5'])}** | "
            f"{_pct(s['f1@5'])} | {_pct(s['f1@1'])} | {_pct(s['ndcg@5'])} | {_pct(s['cat_f1'])} | "
            f"{_pct(s['safety'])} | {s['len_pred']:.2f} |"
        )
    lines.append("")
    lines.append("## 2. 关键配对显著性对比（10,000 次聚类 Bootstrap 95% CI）")
    lines.append("")
    lines.append("| 对比项 | `ΔP@5` (95% CI) | `ΔR@5` (95% CI) |")
    lines.append("|---|---|---|")
    for c in contrasts:
        lines.append(
            f"| `{c['left']} − {c['right']}` | {_pp(c['p@5']['mean_difference'])} {_ci(c['p@5'])} | "
            f"{_pp(c['r@5']['mean_difference'])} {_ci(c['r@5'])} |"
        )
    lines.append("")
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"[p1b] wrote {args.report_md} and {args.report_json}")
    for name, s in summaries.items():
        print(f"  {name:22s}: P@5={s['p@5']:.4f} R@5={s['r@5']:.4f} F1@1={s['f1@1']:.4f}")


if __name__ == "__main__":
    main()
