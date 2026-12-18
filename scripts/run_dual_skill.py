#!/usr/bin/env python3
"""Dual-Process Autonomous Skill Evolution (DP-ASE) runner & SOTA benchmark suite.

Subcommands:
  train      Run strictly causal prequential skill evolution on training stream
  eval       Evaluate a frozen DP-ASE snapshot on val/test (zero updates, zero leakage)
  benchmark  Head-to-head comparison: DP-ASE vs SDPR, SMGCN, TFIDF-LR, Ridge, MLP,
             kNN, S0_clean, Case-RAG, KG-RAG, Dynamic Cheatsheet, ACE, ReasoningBank
  ablate     Component ablation & learning-curve evaluation across frozen snapshots
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.dual_skill.io_utils import load_dual_config, make_dual_llm, read_json, save_json
from tcm_evo.dual_skill.agent import (
    DualSkillStreamRunner,
    evaluate_dual_skill_frozen,
    score_prediction,
    summarize_metrics,
)
from tcm_evo.dual_skill.baselines import run_llm_agent_baselines, run_supervised_baselines
from tcm_evo.dual_skill.memory import DualSkillMemory
from tcm_evo.dual_skill.schema import DeliberativeOutput
from verify_skill_contribution import clustered_paired_bootstrap


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _pp(v: float) -> str:
    return f"{v * 100:+.2f}pp"


def _ci(b: dict | None) -> str:
    if not b or not b.get("n"):
        return "N/A"
    lo, hi = b["ci95"]
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f})"


def _top20_herbs(cases: list) -> set[str]:
    hc = collections.Counter(h for c in cases for h in set(c.herbs))
    return {h for h, _ in hc.most_common(20)}


def _memory_kwargs(cfg) -> dict:
    ds = cfg.dual_skill
    return {
        "min_concept_cases": ds.min_concept_cases,
        "max_pos_per_skill": ds.max_pos_per_skill,
        "max_neg_per_skill": ds.max_neg_per_skill,
        "min_skill_weight": ds.min_skill_weight,
        "max_sub_targets": ds.max_sub_targets,
        "lr": ds.lr,
        "l2": ds.l2,
        "recall_alpha": ds.recall_alpha,
        "replay_epochs": ds.replay_epochs,
        "include_llm_concepts": ds.include_llm_concepts,
        "include_conjunctions": ds.include_conjunctions,
        "include_substitutions": ds.include_substitutions,
        "include_pairs": ds.include_pairs,
        "include_self_cal": ds.include_self_cal,
        "episodic_weight": getattr(ds, "episodic_weight", 0.35),
        "episodic_k": getattr(ds, "episodic_k", 20),
        "tail_preserve": ds.tail_preserve,
        "seed": cfg.seed,
    }


def _select_eval_slice(splits: dict, split: str, start: int, count: int) -> list:
    rows = splits[split][start:]
    return rows[:count] if count > 0 else rows


def _cmd_train(args) -> None:
    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = resources_from_config(cfg)
    train_cases = splits["train"][: args.n_stream] if args.n_stream > 0 else splits["train"]
    out = Path(args.out) if args.out else Path("runs") / args.run_name
    cache_path = Path(args.cache_path) if args.cache_path else (out / "llm_cache.sqlite")
    llm = make_dual_llm(cfg, cache_path)
    try:
        runner = DualSkillStreamRunner(
            kb,
            llm,
            train_cases,
            out,
            memory_kwargs=_memory_kwargs(cfg),
            batch_size=cfg.dual_skill.batch_size,
            consolidate_every=cfg.dual_skill.consolidate_every,
            reflect_every=cfg.dual_skill.reflect_every,
            workers=args.workers or cfg.llm.workers,
            use_system2_skills=cfg.dual_skill.use_system2_skills,
            use_system1_exec=cfg.dual_skill.use_system1_exec,
        )
        summary = runner.run(stop_after=len(train_cases), verbose=True)
        print(f"[dp_ase:train] DONE n={summary['completed']} raw_P@5={summary['raw_p@5']*100:.2f}% "
              f"final_P@5={summary['final']['p@5']*100:.2f}% R@5={summary['final']['r@5']*100:.2f}% "
              f"F1@5={summary['final']['f1@5']*100:.2f}%", flush=True)
    finally:
        llm.close()


def _cmd_eval(args) -> None:
    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = resources_from_config(cfg)
    eval_cases = _select_eval_slice(splits, args.split, args.eval_start, args.n_eval)
    top20 = _top20_herbs(splits["train"][: max(500, args.top20_n)])

    mem_path = Path(args.memory)
    if mem_path.is_dir():
        mem_path = mem_path / "state.json"
    raw_obj = read_json(mem_path)
    mem = DualSkillMemory.from_dict(raw_obj["memory"] if "memory" in raw_obj else raw_obj)

    out = Path(args.out)
    cache_path = Path(args.cache_path) if args.cache_path else (out / "llm_cache.sqlite")
    llm = make_dual_llm(cfg, cache_path)
    try:
        res = evaluate_dual_skill_frozen(
            kb,
            llm,
            mem,
            eval_cases,
            out,
            workers=args.workers or cfg.llm.workers,
            use_system2_skills=not args.no_sys2,
            use_system1_exec=not args.no_sys1,
            top20=top20,
            verbose=True,
        )
        fs, rs = res["final_summary"], res["raw_summary"]
        print(f"[dp_ase:eval] split={args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}] (n={len(eval_cases)})")
        print(f"  System-2 Raw : P@5={rs['p@5']*100:.2f}% R@5={rs['r@5']*100:.2f}% F1@5={rs['f1@5']*100:.2f}% Tail={rs['tail_p@5']*100:.2f}%")
        print(f"  DP-ASE Final : P@5={fs['p@5']*100:.2f}% R@5={fs['r@5']*100:.2f}% F1@5={fs['f1@5']*100:.2f}% F1@1={fs['f1@1']*100:.2f}% Tail={fs['tail_p@5']*100:.2f}% Safety={fs['safety']*100:.2f}%")
    finally:
        llm.close()


def _cmd_benchmark(args) -> None:
    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = resources_from_config(cfg)
    train_cases = splits["train"][: args.n_train] if args.n_train > 0 else splits["train"]
    eval_cases = _select_eval_slice(splits, args.split, args.eval_start, args.n_eval)
    top20 = _top20_herbs(train_cases)
    group_by_cid = {c.cid: (getattr(c, "text_key", "") or c.cid) for c in eval_cases}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ptm_syms = [
        s.strip()
        for s in (Path(cfg.data.ptm_dir) / "symptom_contains.txt").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]

    all_methods: dict[str, dict] = {}

    # 1. Supervised & retrieval non-LLM baselines (incl. full-strength SMGCN & SDPR!)
    print(f"[bench] Running supervised baselines (n_train={len(train_cases)}, n_eval={len(eval_cases)})...", flush=True)
    sup = run_supervised_baselines(train_cases, eval_cases, kb, ptm_syms, top20=top20, seed=cfg.seed)
    for k, v in sup.items():
        all_methods[k] = v
        s = v["summary"]
        print(f"  {k:22s}: P@5={s['p@5']*100:.2f}% R@5={s['r@5']*100:.2f}% F1@5={s['f1@5']*100:.2f}% Tail={s['tail_p@5']*100:.2f}%", flush=True)

    # 2. Fair same-model LLM baselines
    cache_path = Path(args.cache_path) if args.cache_path else (out / "llm_cache.sqlite")
    llm = make_dual_llm(cfg, cache_path)
    try:
        llm_methods = [] if args.llm_baselines.strip().lower() in {"", "none"} else [m.strip() for m in args.llm_baselines.split(",") if m.strip()]
        if llm_methods:
            llm_res = run_llm_agent_baselines(
                train_cases,
                eval_cases,
                kb,
                llm,
                out / "llm_baselines",
                methods=llm_methods,
                workers=args.workers or cfg.llm.workers,
                top20=top20,
                verbose=True,
            )
            all_methods.update(llm_res)

        # 3. Evaluate DP-ASE checkpoint(s)
        if args.dp_memory:
            mem_path = Path(args.dp_memory)
            if mem_path.is_dir():
                mem_path = mem_path / "state.json"
            raw_obj = read_json(mem_path)
            mem = DualSkillMemory.from_dict(raw_obj["memory"] if "memory" in raw_obj else raw_obj)
            dp_res = evaluate_dual_skill_frozen(
                kb,
                llm,
                mem,
                eval_cases,
                out / "dp_ase_eval",
                workers=args.workers or cfg.llm.workers,
                top20=top20,
                verbose=True,
            )
            all_methods["DP-ASE_Sys2_Only"] = {"summary": dp_res["raw_summary"], "per_case": dp_res["raw_per_case"]}
            all_methods["DP-ASE_Full"] = {"summary": dp_res["final_summary"], "per_case": dp_res["final_per_case"]}
    finally:
        llm.close()

    # 4. 10,000-resample text_key-clustered paired bootstrap against DP-ASE_Full
    contrasts = []
    if "DP-ASE_Full" in all_methods:
        dp_pc = all_methods["DP-ASE_Full"]["per_case"]
        cids = sorted(dp_pc)
        for name, obj in all_methods.items():
            if name == "DP-ASE_Full":
                continue
            pc = obj["per_case"]
            contrasts.append({
                "left": "DP-ASE_Full",
                "right": name,
                "p@5": clustered_paired_bootstrap({c: dp_pc[c]["p@5"] for c in cids}, {c: pc[c]["p@5"] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42),
                "r@5": clustered_paired_bootstrap({c: dp_pc[c]["r@5"] for c in cids}, {c: pc[c]["r@5"] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42),
                "f1@5": clustered_paired_bootstrap({c: dp_pc[c]["f1@5"] for c in cids}, {c: pc[c]["f1@5"] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42),
                "tail_p@5": clustered_paired_bootstrap({c: dp_pc[c]["tail_p@5"] for c in cids}, {c: pc[c]["tail_p@5"] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42),
            })

    report = {
        "n_train": len(train_cases),
        "n_eval": len(eval_cases),
        "n_text_groups": len(set(group_by_cid.values())),
        "split": args.split,
        "summaries": {k: v["summary"] for k, v in all_methods.items()},
        "contrasts": contrasts,
    }
    save_json(out / "benchmark_report.json", report)

    lines = [
        f"# DP-ASE Benchmark Comparison ({args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}], n={len(eval_cases)}, {len(set(group_by_cid.values()))} text groups, n_train={len(train_cases)})",
        "",
        "| Method | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Head P@5 | Tail P@5 | Safety |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, obj in all_methods.items():
        s = obj["summary"]
        lines.append(
            f"| `{name}` | **{_pct(s['p@5'])}** | **{_pct(s['r@5'])}** | **{_pct(s['f1@5'])}** | "
            f"{_pct(s['f1@1'])} | {_pct(s['ndcg@5'])} | {_pct(s['head_p@5'])} | {_pct(s['tail_p@5'])} | {_pct(s['safety'])} |"
        )
    if contrasts:
        lines.extend([
            "",
            f"## Paired Clustered Bootstrap ({args.bootstrap} resamples, `DP-ASE_Full − Baseline`)",
            "",
            "| Comparison | ΔP@5 (95% CI) | ΔR@5 (95% CI) | ΔF1@5 (95% CI) | ΔTail P@5 (95% CI) |",
            "|---|---|---|---|---|",
        ])
        for ct in contrasts:
            lines.append(
                f"| `DP-ASE_Full − {ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} | "
                f"{_pp(ct['r@5']['mean_difference'])} {_ci(ct['r@5'])} | "
                f"{_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} | "
                f"{_pp(ct['tail_p@5']['mean_difference'])} {_ci(ct['tail_p@5'])} |"
            )
    md_path = out / "benchmark_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[bench] Wrote {md_path}", flush=True)


def _cmd_ablate(args) -> None:
    """Reproducible component ablation + monotonic learning curve over frozen snapshots."""
    import copy

    cfg = load_dual_config(args.config, list(args.set))
    kb, splits, _ = resources_from_config(cfg)
    eval_cases = _select_eval_slice(splits, args.split, args.eval_start, args.n_eval)
    top20 = _top20_herbs(splits["train"][: max(500, args.top20_n)])
    group_by_cid = {c.cid: (getattr(c, "text_key", "") or c.cid) for c in eval_cases}

    ro_dir = Path(args.eval_rollouts)
    if (ro_dir / "rollouts").is_dir():
        ro_dir = ro_dir / "rollouts"
    delib_by_cid = {
        c.cid: DeliberativeOutput.from_dict(read_json(ro_dir / f"{c.cid}.json")["deliberative"])
        for c in eval_cases
    }

    def _eval_mem(mem: DualSkillMemory, *, use_delib: bool = True, raw_only: bool = False) -> tuple[dict, dict]:
        pc = {}
        for c in eval_cases:
            d = delib_by_cid[c.cid] if use_delib else None
            if raw_only:
                herbs = d.herbs if (d is not None and d.ok) else []
            else:
                herbs, _ = mem.predict_with_trace(c.text, d, kb, top_k=10, exclude_cid=c.cid)
            pc[c.cid] = score_prediction(herbs, list(c.herbs), kb, top20=top20)
        return summarize_metrics(list(pc.values())), pc

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir)

    # 1. Monotonic learning curve across saved snapshots
    curve = []
    # N=0 cold-start System-2 Raw
    dummy_mem = DualSkillMemory(kb.lexicon.labels)
    s0_summ, _ = _eval_mem(dummy_mem, use_delib=True, raw_only=True)
    curve.append({"n_cases": 0, "snapshot": "N=0 (System-2 Raw)", "summary": s0_summ})
    snap_dir = run_dir / "snapshots"
    if snap_dir.is_dir():
        for sp in sorted(snap_dir.glob("memory_*.json")):
            raw_obj = read_json(sp)
            m = DualSkillMemory.from_dict(raw_obj["memory"] if "memory" in raw_obj else raw_obj)
            sm, _ = _eval_mem(m, use_delib=True, raw_only=False)
            curve.append({"n_cases": m.n_cases, "snapshot": sp.name, "summary": sm})

    # 2. Component ablation on final memory
    final_path = Path(args.memory) if args.memory else (run_dir / "state.json")
    raw_final = read_json(final_path)
    base_mem = DualSkillMemory.from_dict(raw_final["memory"] if "memory" in raw_final else raw_final)

    ablations: list[tuple[str, dict, dict]] = []
    full_sm, full_pc = _eval_mem(base_mem, use_delib=True, raw_only=False)
    ablations.append(("DP-ASE_Full", full_sm, full_pc))

    # w/o System-1 (System-2 Raw only)
    sm, pc = _eval_mem(base_mem, use_delib=True, raw_only=True)
    ablations.append(("w/o System-1 (System-2 Raw)", sm, pc))

    # w/o Episodic Analogy (Neocortical Semantic Skills only)
    m_no_ep = copy.deepcopy(base_mem)
    m_no_ep.episodic_weight = 0.0
    sm, pc = _eval_mem(m_no_ep, use_delib=True)
    ablations.append(("w/o Episodic Analogy (Semantic only)", sm, pc))

    # Re-consolidated clean ablations
    specs = [
        ("w/o Self-Calibration", {"include_self_cal": False}),
        ("w/o Herb-Pair Synergy", {"include_pairs": False}),
        ("w/o Habit-Substitutions", {"include_substitutions": False}),
        ("w/o Conjunctions", {"include_conjunctions": False}),
        ("w/o System-2 Diagnostic Concepts", {"include_llm_concepts": False}),
    ]
    for label, kw in specs:
        m_ab = copy.deepcopy(base_mem)
        for k, v in kw.items():
            setattr(m_ab, k, v)
        if "include_conjunctions" in kw or "include_llm_concepts" in kw:
            m_ab.refresh_episode_concepts(kb)
        m_ab.consolidate_replay(prune_sparse=True)
        sm, pc = _eval_mem(m_ab, use_delib=True)
        ablations.append((label, sm, pc))

    # w/o Concept Skills (SelfCal + Sub + Pair + Episodic only)
    m_noc = copy.deepcopy(base_mem)
    m_noc.w_concept = {}
    sm, pc = _eval_mem(m_noc, use_delib=True)
    ablations.append(("w/o Concept Skills", sm, pc))

    # w/o System-2 at test time (System-1 text concepts + episodic ONLY)
    sm, pc = _eval_mem(base_mem, use_delib=False)
    ablations.append(("w/o System-2 Deliberation (System-1 text only)", sm, pc))

    cids = sorted(full_pc)
    ab_rows = []
    for label, sm, pc in ablations:
        delta = None
        if label != "DP-ASE_Full":
            delta = clustered_paired_bootstrap(
                {c: full_pc[c]["p@5"] for c in cids},
                {c: pc[c]["p@5"] for c in cids},
                group_by_cid,
                samples=args.bootstrap,
                seed=42,
            )
        ab_rows.append({"variant": label, "summary": sm, "delta_vs_full_p5": delta})

    save_json(out / "ablation_report.json", {"learning_curve": curve, "ablations": ab_rows})

    lines = [
        f"# DP-ASE Learning Curve & Component Ablation ({args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}], n={len(eval_cases)})",
        "",
        "## Monotonic Learning Curve (Frozen Snapshots)",
        "",
        "| Revealed Train Cases | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | Safety |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in curve:
        s = row["summary"]
        lines.append(
            f"| {row['n_cases']} | **{_pct(s['p@5'])}** | {_pct(s['r@5'])} | {_pct(s['f1@5'])} | "
            f"{_pct(s['f1@1'])} | {_pct(s['tail_p@5'])} | {_pct(s['safety'])} |"
        )
    lines.extend([
        "",
        "## Component Ablation (`DP-ASE_Full − Variant`)",
        "",
        "| Variant | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | ΔP@5 vs Full (95% CI, p) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for row in ab_rows:
        s = row["summary"]
        d_str = "—" if row["delta_vs_full_p5"] is None else f"{_pp(-row['delta_vs_full_p5']['mean_difference'])} {_ci(row['delta_vs_full_p5'])}"
        lines.append(
            f"| `{row['variant']}` | **{_pct(s['p@5'])}** | {_pct(s['r@5'])} | {_pct(s['f1@5'])} | "
            f"{_pct(s['f1@1'])} | {_pct(s['tail_p@5'])} | {d_str} |"
        )
    md_path = out / "ablation_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ablate] Wrote {md_path}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DP-ASE Autonomous Skill Evolution Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--config", default="configs/dual_skill.yaml")
    p_tr.add_argument("--run_name", default="")
    p_tr.add_argument("--out", default="")
    p_tr.add_argument("--cache_path", default="")
    p_tr.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    p_tr.add_argument("--n_stream", type=int, default=500)
    p_tr.add_argument("--workers", type=int, default=0)
    p_tr.add_argument("--set", action="append", default=[])

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--config", default="configs/dual_skill.yaml")
    p_ev.add_argument("--memory", required=True)
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--cache_path", default="")
    p_ev.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    p_ev.add_argument("--split", choices=["val", "test"], default="val")
    p_ev.add_argument("--eval_start", type=int, default=100)
    p_ev.add_argument("--n_eval", type=int, default=0)
    p_ev.add_argument("--top20_n", type=int, default=500)
    p_ev.add_argument("--workers", type=int, default=0)
    p_ev.add_argument("--no_sys2", action="store_true")
    p_ev.add_argument("--no_sys1", action="store_true")
    p_ev.add_argument("--set", action="append", default=[])

    p_bn = sub.add_parser("benchmark")
    p_bn.add_argument("--config", default="configs/dual_skill.yaml")
    p_bn.add_argument("--dp_memory", default="")
    p_bn.add_argument("--out", required=True)
    p_bn.add_argument("--cache_path", default="")
    p_bn.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    p_bn.add_argument("--n_train", type=int, default=500)
    p_bn.add_argument("--split", choices=["val", "test"], default="val")
    p_bn.add_argument("--eval_start", type=int, default=100)
    p_bn.add_argument("--n_eval", type=int, default=0)
    p_bn.add_argument("--llm_baselines", default="S0_clean,Case_RAG,KG_RAG,Dynamic_Cheatsheet,ACE_Playbook,ReasoningBank")
    p_bn.add_argument("--workers", type=int, default=0)
    p_bn.add_argument("--bootstrap", type=int, default=10000)
    p_bn.add_argument("--set", action="append", default=[])

    p_ab = sub.add_parser("ablate")
    p_ab.add_argument("--config", default="configs/dual_skill.yaml")
    p_ab.add_argument("--run_dir", required=True)
    p_ab.add_argument("--memory", default="")
    p_ab.add_argument("--eval_rollouts", required=True)
    p_ab.add_argument("--out", required=True)
    p_ab.add_argument("--split", choices=["val", "test"], default="val")
    p_ab.add_argument("--eval_start", type=int, default=100)
    p_ab.add_argument("--n_eval", type=int, default=0)
    p_ab.add_argument("--top20_n", type=int, default=1000)
    p_ab.add_argument("--bootstrap", type=int, default=10000)
    p_ab.add_argument("--set", action="append", default=[])

    args = parser.parse_args(argv)
    if args.cmd == "train":
        _cmd_train(args)
    elif args.cmd == "eval":
        _cmd_eval(args)
    elif args.cmd == "benchmark":
        _cmd_benchmark(args)
    elif args.cmd == "ablate":
        _cmd_ablate(args)


if __name__ == "__main__":
    main()
