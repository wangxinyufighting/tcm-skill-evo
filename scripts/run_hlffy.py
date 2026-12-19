#!/usr/bin/env python3
"""Hierarchical Li-Fa-Fang-Yao Autonomous Skill Evolution (H-LFFY / DP-ASE v5) CLI & Benchmark Suite.

Subcommands:
  train      Run strictly causal prequential H-LFFY skill evolution on training stream
  export     Consolidate checkpoint & export doctor-readable skills_lffy_readable.json
  eval       Evaluate a frozen H-LFFY (or upgraded v4) checkpoint in 1call or dual mode
  benchmark  Head-to-head SOTA comparison with 10,000-resample clustered paired bootstrap
  ablate     Continual evolution curve (with card growth) + 4-stage LFFY component ablation
"""
from __future__ import annotations

import argparse
import collections
import copy
from pathlib import Path

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.dual_skill.agent import (
    evaluate_dual_skill_frozen,
    score_prediction,
    summarize_metrics,
)
from tcm_evo.dual_skill.baselines import (
    apply_safety_filter,
    run_llm_agent_baselines,
    run_llm_stacking_baselines,
    run_supervised_baselines,
)
from tcm_evo.dual_skill.hlffy import (
    CANONICAL_FA_SPECS,
    HLFFYMemory,
    HLFFYStreamRunner,
    evaluate_hlffy_frozen,
    evaluate_symbolic_card_transfer,
)
from tcm_evo.dual_skill.io_utils import (
    hydrate_kb_pharmacopoeia,
    load_dual_config,
    make_dual_llm,
    read_json,
    save_json,
)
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
    if "p_holm" in b:
        return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f}, p_holm={b['p_holm']:.4f})"
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f})"


def _apply_holm_bonferroni(contrasts: list[dict], metric_keys: tuple[str, ...] = ("p@5", "r@5", "f1@5", "tail_p@5")) -> None:
    """Attach step-down Holm-Bonferroni adjusted p-values (`p_holm`) per metric family."""
    for mk in metric_keys:
        items = [(i, float(ct[mk]["p_value"])) for i, ct in enumerate(contrasts) if ct.get(mk) and ct[mk].get("n")]
        m = len(items)
        if m == 0:
            continue
        items.sort(key=lambda kv: (kv[1], kv[0]))
        running = 0.0
        for rank, (idx, p) in enumerate(items):
            running = max(running, min(1.0, p * (m - rank)))
            contrasts[idx][mk]["p_holm"] = round(running, 4)


def _resources_hydrated(cfg):
    kb, splits, sigs = resources_from_config(cfg)
    hydrate_kb_pharmacopoeia(kb, fa_specs=CANONICAL_FA_SPECS)
    return kb, splits, sigs


def _top20_herbs(cases: list) -> set[str]:
    hc = collections.Counter(h for c in cases for h in set(c.herbs))
    return {h for h, _ in hc.most_common(20)}


def _select_eval_slice(splits: dict, split: str, start: int, count: int) -> list:
    rows = splits[split][start:]
    return rows[:count] if count > 0 else rows


def _hlffy_kwargs(cfg) -> dict:
    sec = getattr(cfg, "hlffy", None)
    if sec is None:
        return {"seed": getattr(cfg, "seed", 42)}
    return {
        "max_learned_signs": getattr(sec, "max_learned_signs", 3800),
        "min_sign_df": getattr(sec, "min_sign_df", 3),
        "max_named_cards": getattr(sec, "max_named_cards", 85),
        "macro_clusters": getattr(sec, "macro_clusters", 24),
        "max_micro_clusters": getattr(sec, "max_micro_clusters", 180),
        "phase1_epochs": getattr(sec, "phase1_epochs", 7),
        "phase2_epochs": getattr(sec, "phase2_epochs", 9),
        "lr": getattr(sec, "lr", 0.20),
        "l2": getattr(sec, "l2", 0.015),
        "episodic_k": getattr(sec, "episodic_k", 30),
        "episodic_power": getattr(sec, "episodic_power", 3.0),
        "episodic_floor_ratio": getattr(sec, "episodic_floor_ratio", 0.40),
        "li_mode": getattr(sec, "li_mode", "autonomous"),
        "seed": getattr(cfg, "seed", 42),
    }


def _load_hlffy_memory(path_str: str | Path, kb, cfg) -> HLFFYMemory:
    p = Path(path_str)
    if p.is_dir():
        p = p / "state.json"
    raw = read_json(p)
    m_obj = raw["memory"] if "memory" in raw else raw
    if m_obj.get("format") == "hlffy_v5":
        mem = HLFFYMemory.from_dict(m_obj, kb)
    else:
        dual_m = DualSkillMemory.from_dict(m_obj)
        kw = _hlffy_kwargs(cfg)
        kw.pop("seed", None)
        mem = HLFFYMemory.from_dual_memory(dual_m, kb, **kw)
    if not mem._ready and mem.n_cases >= 4:
        mem.consolidate_hierarchy(kb)
    return mem


def _cmd_train(args) -> None:
    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = _resources_hydrated(cfg)
    train_cases = splits["train"][: args.n_stream] if args.n_stream > 0 else splits["train"]
    out = Path(args.out) if args.out else Path("runs") / args.run_name
    cache_path = Path(args.cache_path) if args.cache_path else (out / "llm_cache.sqlite")
    sec = getattr(cfg, "hlffy", cfg)
    mode = args.consult_mode or getattr(sec, "consult_mode", "1call")
    llm = make_dual_llm(cfg, cache_path)
    try:
        runner = HLFFYStreamRunner(
            kb,
            llm,
            train_cases,
            out,
            memory_kwargs=_hlffy_kwargs(cfg),
            consult_mode=mode,
            batch_size=getattr(sec, "batch_size", 25),
            consolidate_every=getattr(sec, "consolidate_every", 50),
            reflect_every=getattr(sec, "reflect_every", 100),
            workers=args.workers or cfg.llm.workers,
        )
        summary = runner.run(stop_after=len(train_cases), verbose=True)
        print(
            f"[hlffy:train] DONE n={summary['completed']} cards={summary['n_formula_cards']} "
            f"signs={summary['n_learned_signs']} raw_P@5={summary['raw_p@5']*100:.2f}% "
            f"final_P@5={summary['final']['p@5']*100:.2f}% F1@5={summary['final']['f1@5']*100:.2f}%",
            flush=True,
        )
    finally:
        llm.close()


def _cmd_export(args) -> None:
    cfg = load_dual_config(args.config, list(args.set))
    kb, _, _ = _resources_hydrated(cfg)
    mem = _load_hlffy_memory(args.memory, kb, cfg)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    readable = mem.export_readable_lffy_skills()
    save_json(out, readable)
    print(f"[hlffy:export] Wrote {out} | summary={readable['summary_counts']}", flush=True)


def _cmd_eval(args) -> None:
    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = _resources_hydrated(cfg)
    eval_cases = _select_eval_slice(splits, args.split, args.eval_start, args.n_eval)
    top20 = _top20_herbs(splits["train"][: max(500, args.top20_n)])
    mem = _load_hlffy_memory(args.memory, kb, cfg)

    out = Path(args.out)
    cache_path = Path(args.cache_path) if args.cache_path else (out / "llm_cache.sqlite")
    llm = make_dual_llm(cfg, cache_path)
    try:
        res = evaluate_hlffy_frozen(
            kb,
            llm,
            mem,
            eval_cases,
            out,
            consult_mode=args.consult_mode,
            reuse_d1_rollouts=args.reuse_d1_rollouts or None,
            workers=args.workers or cfg.llm.workers,
            top20=top20,
            verbose=True,
        )
        fs, rs, d1s = res["final_summary"], res["raw_summary"], res["d1_raw_summary"]
        print(f"[hlffy:eval] mode={args.consult_mode} split={args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}] (n={len(eval_cases)}) | cards={res['n_formula_cards']}")
        print(f"  Sys2 d1 Raw  : P@5={d1s['p@5']*100:.2f}% R@5={d1s['r@5']*100:.2f}%")
        if args.consult_mode == "dual":
            print(f"  Sys2 Consult : P@5={rs['p@5']*100:.2f}% R@5={rs['r@5']*100:.2f}% (fired={res['consultation_fired']}/{len(eval_cases)}, fit={res['consultation_fit_counts']})")
        print(f"  H-LFFY Final : P@5={fs['p@5']*100:.2f}% R@5={fs['r@5']*100:.2f}% F1@5={fs['f1@5']*100:.2f}% F1@1={fs['f1@1']*100:.2f}% Tail={fs['tail_p@5']*100:.2f}% Safety={fs['safety']*100:.2f}%")
    finally:
        llm.close()


def _cmd_benchmark(args) -> None:
    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = _resources_hydrated(cfg)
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

    apply_safety = not bool(getattr(args, "no_unified_safety", False))
    all_methods: dict[str, dict] = {}
    print(f"[hlffy:bench] Supervised/GNN baselines (n_train={len(train_cases)}, n_eval={len(eval_cases)}, unified_safety={apply_safety})...", flush=True)
    sup = run_supervised_baselines(
        train_cases, eval_cases, kb, ptm_syms, top20=top20, apply_safety=apply_safety, seed=cfg.seed
    )
    for k, v in sup.items():
        all_methods[k] = v
        s = v["summary"]
        print(f"  {k:28s}: P@5={s['p@5']*100:.2f}% R@5={s['r@5']*100:.2f}% F1@5={s['f1@5']*100:.2f}% RawSafe={s.get('raw_safety', s['safety'])*100:.1f}%", flush=True)

    cache_path = Path(args.cache_path) if args.cache_path else (out / "llm_cache.sqlite")
    llm = make_dual_llm(cfg, cache_path)
    try:
        if args.import_llm_dirs:
            for raw_dir in [d.strip() for d in args.import_llm_dirs.split(",") if d.strip()]:
                bdir = Path(raw_dir)
                if (bdir / "llm_baselines").is_dir():
                    bdir = bdir / "llm_baselines"
                if not bdir.is_dir():
                    continue
                for sub_d in sorted(bdir.iterdir()):
                    if not sub_d.is_dir() or sub_d.name.startswith("_"):
                        continue
                    r_dir = sub_d / "rollouts"
                    if not r_dir.is_dir():
                        continue
                    pc_imp = {}
                    raw_safe_hits = 0
                    ok_all = True
                    for c in eval_cases:
                        rf = r_dir / f"{c.cid}.json"
                        if not rf.exists():
                            ok_all = False
                            break
                        saved = read_json(rf)
                        if saved.get("case") != c.public():
                            ok_all = False
                            break
                        raw_h = list(saved.get("raw_herbs") or saved.get("herbs") or [])
                        if not kb.safety.violations(raw_h):
                            raw_safe_hits += 1
                        eff_h = apply_safety_filter(raw_h, kb, top_k=10)[0] if apply_safety else raw_h
                        pc_imp[c.cid] = score_prediction(eff_h, list(c.herbs), kb, top20=top20)
                    if ok_all and pc_imp:
                        sm_imp = summarize_metrics(list(pc_imp.values()))
                        sm_imp["raw_safety"] = round(raw_safe_hits / max(1, len(eval_cases)), 4)
                        all_methods[sub_d.name] = {"summary": sm_imp, "per_case": pc_imp}
                        print(f"  {sub_d.name:28s}: P@5={sm_imp['p@5']*100:.2f}% F1@5={sm_imp['f1@5']*100:.2f}% (imported)", flush=True)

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
                apply_safety=apply_safety,
                max_memory_train=int(getattr(args, "max_memory_train", 0)),
                verbose=True,
            )
            all_methods.update(llm_res)

        if args.v4_memory:
            mp = Path(args.v4_memory)
            if mp.is_dir():
                mp = mp / "state.json"
            ro_v4 = read_json(mp)
            mem_v4 = DualSkillMemory.from_dict(ro_v4["memory"] if "memory" in ro_v4 else ro_v4)
            if args.reuse_d1_rollouts:
                # Score v4 directly on identical pre-reveal d1 rollouts for exact apples-to-apples comparison
                rdir = Path(args.reuse_d1_rollouts)
                rdir = (rdir / "rollouts") if (rdir / "rollouts").is_dir() else rdir
                v4_pc = {}
                raw_pc = {}
                v4_raw_safe_hits = 0
                raw_safe_hits = 0
                for c in eval_cases:
                    saved = read_json(rdir / f"{c.cid}.json")
                    d_obj = DeliberativeOutput.from_dict(saved["deliberative"])
                    pred_v4, tr_v4 = mem_v4.predict_with_trace(c.text, d_obj, kb, top_k=10, exclude_cid=c.cid)
                    if not (getattr(tr_v4, "safety_blocked", None) or (isinstance(tr_v4, dict) and tr_v4.get("safety_blocked"))):
                        v4_raw_safe_hits += 1
                    v4_pc[c.cid] = score_prediction(pred_v4, list(c.herbs), kb, top20=top20)
                    raw_h = d_obj.herbs if d_obj.ok else []
                    if not kb.safety.violations(raw_h):
                        raw_safe_hits += 1
                    eff_raw = apply_safety_filter(raw_h, kb, top_k=10)[0] if apply_safety else raw_h
                    raw_pc[c.cid] = score_prediction(eff_raw, list(c.herbs), kb, top20=top20)
                sm_raw = summarize_metrics(list(raw_pc.values()))
                sm_raw["raw_safety"] = round(raw_safe_hits / max(1, len(eval_cases)), 4)
                sm_v4 = summarize_metrics(list(v4_pc.values()))
                sm_v4["raw_safety"] = round(v4_raw_safe_hits / max(1, len(eval_cases)), 4)
                all_methods["DP-ASE_Sys2_Only"] = {"summary": sm_raw, "per_case": raw_pc}
                all_methods["DP-ASE_v4"] = {"summary": sm_v4, "per_case": v4_pc}
            else:
                dp_res = evaluate_dual_skill_frozen(kb, llm, mem_v4, eval_cases, out / "dp_ase_v4_eval", workers=args.workers or cfg.llm.workers, top20=top20)
                all_methods["DP-ASE_Sys2_Only"] = {"summary": dp_res["raw_summary"], "per_case": dp_res["raw_per_case"]}
                all_methods["DP-ASE_v4"] = {"summary": dp_res["final_summary"], "per_case": dp_res["final_per_case"]}

        primary_key = ""
        if args.hlffy_memory:
            hmem = _load_hlffy_memory(args.hlffy_memory, kb, cfg)
            save_json(out / "skills_lffy_readable.json", hmem.export_readable_lffy_skills())
            res_1c = evaluate_hlffy_frozen(
                kb,
                llm,
                hmem,
                eval_cases,
                out / "hlffy_1call_eval",
                consult_mode="1call",
                reuse_d1_rollouts=args.reuse_d1_rollouts or None,
                workers=args.workers or cfg.llm.workers,
                top20=top20,
                verbose=True,
            )
            if "DP-ASE_Sys2_Only" not in all_methods:
                all_methods["H-LFFY_Sys2_1Call"] = {"summary": res_1c["raw_summary"], "per_case": res_1c["raw_per_case"]}
            all_methods["H-LFFY_1Call"] = {"summary": res_1c["final_summary"], "per_case": res_1c["final_per_case"]}
            primary_key = "H-LFFY_1Call"
            print(f"  {'H-LFFY_1Call':28s}: P@5={res_1c['final_summary']['p@5']*100:.2f}% F1@5={res_1c['final_summary']['f1@5']*100:.2f}%", flush=True)

            eval_consulted_map: dict[str, list[str]] | None = None
            if args.run_dual_consult:
                res_2c = evaluate_hlffy_frozen(
                    kb,
                    llm,
                    hmem,
                    eval_cases,
                    out / "hlffy_dual_eval",
                    consult_mode="dual",
                    reuse_d1_rollouts=out / "hlffy_1call_eval" / "rollouts",
                    workers=args.workers or cfg.llm.workers,
                    top20=top20,
                    verbose=True,
                )
                all_methods["H-LFFY_Sys2_Consult"] = {"summary": res_2c["raw_summary"], "per_case": res_2c["raw_per_case"]}
                all_methods["H-LFFY_Dual_Consult"] = {"summary": res_2c["final_summary"], "per_case": res_2c["final_per_case"]}
                primary_key = "H-LFFY_Dual_Consult"
                print(
                    f"  {'H-LFFY_Sys2_Consult':28s}: P@5={res_2c['raw_summary']['p@5']*100:.2f}% "
                    f"(fired={res_2c['consultation_fired']}/{len(eval_cases)})",
                    flush=True,
                )
                print(f"  {'H-LFFY_Dual_Consult':28s}: P@5={res_2c['final_summary']['p@5']*100:.2f}% F1@5={res_2c['final_summary']['f1@5']*100:.2f}%", flush=True)
                dual_ro_dir = out / "hlffy_dual_eval" / "rollouts"
                eval_consulted_map = {}
                for c in eval_cases:
                    rf = dual_ro_dir / f"{c.cid}.json"
                    if rf.exists():
                        r_obj = read_json(rf)
                        if r_obj.get("consultation_fit") in {"high", "partial"} and r_obj.get("consulted_herbs"):
                            eval_consulted_map[c.cid] = list(r_obj["consulted_herbs"])

            # Crucible flat-stacking baselines using the EXACT same train & eval d1 rollouts!
            tr_delibs = {ep["cid"]: ep["delib"] for ep in hmem.episodes if "cid" in ep and "delib" in ep}
            ev_ro_dir = out / "hlffy_1call_eval" / "rollouts"
            ev_delibs = {}
            for c in eval_cases:
                rf = ev_ro_dir / f"{c.cid}.json"
                if rf.exists():
                    ev_delibs[c.cid] = read_json(rf).get("deliberative")
            if tr_delibs and ev_delibs:
                print("[hlffy:bench] Flat LLM-Draft Stacking baselines (TFIDF_Ridge/LR + LLM Draft)...", flush=True)
                stack_res = run_llm_stacking_baselines(
                    train_cases,
                    eval_cases,
                    tr_delibs,
                    ev_delibs,
                    kb,
                    eval_consulted=eval_consulted_map,
                    top20=top20,
                    apply_safety=apply_safety,
                    seed=cfg.seed,
                )
                for k, v in stack_res.items():
                    all_methods[k] = v
                    s = v["summary"]
                    print(f"  {k:28s}: P@5={s['p@5']*100:.2f}% R@5={s['r@5']*100:.2f}% F1@5={s['f1@5']*100:.2f}%", flush=True)
    finally:
        llm.close()

    contrasts = []
    if primary_key and primary_key in all_methods:
        prim_pc = all_methods[primary_key]["per_case"]
        cids = sorted(prim_pc)
        for name, obj in all_methods.items():
            if name == primary_key:
                continue
            pc = obj["per_case"]
            contrasts.append({
                "left": primary_key,
                "right": name,
                "p@5": clustered_paired_bootstrap({c: prim_pc[c]["p@5"] for c in cids}, {c: pc[c]["p@5"] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42),
                "r@5": clustered_paired_bootstrap({c: prim_pc[c]["r@5"] for c in cids}, {c: pc[c]["r@5"] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42),
                "f1@5": clustered_paired_bootstrap({c: prim_pc[c]["f1@5"] for c in cids}, {c: pc[c]["f1@5"] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42),
                "tail_p@5": clustered_paired_bootstrap({c: prim_pc[c]["tail_p@5"] for c in cids}, {c: pc[c]["tail_p@5"] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42),
            })
        _apply_holm_bonferroni(contrasts)

    report = {
        "n_train": len(train_cases),
        "n_eval": len(eval_cases),
        "n_text_groups": len(set(group_by_cid.values())),
        "split": args.split,
        "unified_safety": apply_safety,
        "primary_method": primary_key,
        "summaries": {k: v["summary"] for k, v in all_methods.items()},
        "contrasts": contrasts,
    }
    save_json(out / "benchmark_report.json", report)

    lines = [
        f"# H-LFFY Benchmark Comparison ({args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}], n={len(eval_cases)}, {len(set(group_by_cid.values()))} text groups, n_train={len(train_cases)}, unified_safety={apply_safety})",
        "",
        "| Method | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Head P@5 | Tail P@5 | Safety (Raw) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, obj in all_methods.items():
        s = obj["summary"]
        raw_sf_str = _pct(s["raw_safety"]) if "raw_safety" in s else "N/A"
        lines.append(
            f"| `{name}` | **{_pct(s['p@5'])}** | **{_pct(s['r@5'])}** | **{_pct(s['f1@5'])}** | "
            f"{_pct(s['f1@1'])} | {_pct(s['ndcg@5'])} | {_pct(s['head_p@5'])} | {_pct(s['tail_p@5'])} | {_pct(s['safety'])} ({raw_sf_str}) |"
        )
    if contrasts:
        lines.extend([
            "",
            f"## Paired Clustered Bootstrap with Holm-Bonferroni Correction ({args.bootstrap} resamples, `{primary_key} − Baseline`)",
            "",
            "| Comparison | ΔP@5 (95% CI, p / p_holm) | ΔR@5 (95% CI, p / p_holm) | ΔF1@5 (95% CI, p / p_holm) | ΔTail P@5 (95% CI, p / p_holm) |",
            "|---|---|---|---|---|",
        ])
        for ct in contrasts:
            lines.append(
                f"| `{ct['left']} − {ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} | "
                f"{_pp(ct['r@5']['mean_difference'])} {_ci(ct['r@5'])} | "
                f"{_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} | "
                f"{_pp(ct['tail_p@5']['mean_difference'])} {_ci(ct['tail_p@5'])} |"
            )
    md_path = out / "benchmark_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[hlffy:bench] Wrote {md_path}", flush=True)


def _cmd_ablate(args) -> None:
    cfg = load_dual_config(args.config, list(args.set))
    kb, splits, _ = _resources_hydrated(cfg)
    eval_cases = _select_eval_slice(splits, args.split, args.eval_start, args.n_eval)
    top20 = _top20_herbs(splits["train"][: max(500, args.top20_n)])
    group_by_cid = {c.cid: (getattr(c, "text_key", "") or c.cid) for c in eval_cases}

    ro_dir = Path(args.eval_rollouts)
    if (ro_dir / "rollouts").is_dir():
        ro_dir = ro_dir / "rollouts"

    rollout_by_cid = {c.cid: read_json(ro_dir / f"{c.cid}.json") for c in eval_cases}
    has_dual = any(ro.get("consultation_delib") is not None for ro in rollout_by_cid.values())

    def _eval_mem(mem: HLFFYMemory, *, ablate_flags: dict | None = None, raw_only: bool = False, sys1_text_only: bool = False) -> tuple[dict, dict]:
        pc = {}
        for c in eval_cases:
            ro = rollout_by_cid[c.cid]
            d1 = None if sys1_text_only else DeliberativeOutput.from_dict(ro["deliberative"])
            if raw_only:
                herbs = d1.herbs if (d1 is not None and d1.ok) else []
            else:
                d2_raw = ro.get("consultation_delib")
                d2 = DeliberativeOutput.from_dict(d2_raw) if (d2_raw and not sys1_text_only) else None
                herbs, _ = mem.predict_with_trace(
                    c.text,
                    d1,
                    kb,
                    d2=d2,
                    consulted_herbs=ro.get("consulted_herbs") or [],
                    fit_level=str(ro.get("consultation_fit", "mismatch")),
                    adopted_fids=ro.get("adopted_cards") or (),
                    consultation_fired=(ro.get("consultation_packet") is not None),
                    top_k=10,
                    exclude_cid=c.cid,
                    ablate_flags=ablate_flags,
                )
            pc[c.cid] = score_prediction(herbs, list(c.herbs), kb, top20=top20)
        return summarize_metrics(list(pc.values())), pc

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir)

    # 1. Monotonic Continual Evolution Curve across frozen snapshots (with Card & Sign growth!)
    curve = []
    dummy = HLFFYMemory(kb.lexicon.labels)
    s0_sm, _ = _eval_mem(dummy, raw_only=True)
    curve.append({
        "n_cases": 0,
        "snapshot": "N=0 (System-2 Raw)",
        "n_formula_cards": 0,
        "n_learned_signs": 0,
        "summary": s0_sm,
    })

    snap_dir = run_dir / "snapshots"
    snap_paths = sorted(snap_dir.glob("memory_*.json")) if snap_dir.is_dir() else []
    final_path = Path(args.memory) if args.memory else (run_dir / "state.json")
    base_mem = _load_hlffy_memory(final_path, kb, cfg)

    seen_ns = {0}
    for sp_file in snap_paths:
        m_snap = _load_hlffy_memory(sp_file, kb, cfg)
        seen_ns.add(m_snap.n_cases)
        # Evaluate curve snapshots in clean 1-Call mode so all N steps share exact deliberation budget
        sm, _ = _eval_mem(m_snap, ablate_flags={"use_dual_consult": False})
        curve.append({
            "n_cases": m_snap.n_cases,
            "snapshot": sp_file.name,
            "n_formula_cards": len(m_snap.grad_cards),
            "n_learned_signs": len(m_snap.learned_signs_list),
            "summary": sm,
        })
        print(f"[hlffy:curve] N={m_snap.n_cases:4d} | cards={len(m_snap.grad_cards):3d} | signs={len(m_snap.learned_signs_list):4d} | P@5={sm['p@5']*100:.2f}%", flush=True)

    if base_mem.n_cases not in seen_ns:
        sm_last, _ = _eval_mem(base_mem, ablate_flags={"use_dual_consult": False})
        curve.append({
            "n_cases": base_mem.n_cases,
            "snapshot": "final_state",
            "n_formula_cards": len(base_mem.grad_cards),
            "n_learned_signs": len(base_mem.learned_signs_list),
            "summary": sm_last,
        })

    # 2. Hierarchical Li-Fa-Fang-Yao 4-Stage Component Ablation
    ablations: list[tuple[str, dict, dict]] = []
    full_label = "H-LFFY Full (Dual-Consult)" if has_dual else "H-LFFY Full (1-Call)"
    full_sm, full_pc = _eval_mem(base_mem)
    ablations.append((full_label, full_sm, full_pc))

    if has_dual:
        sm, pc = _eval_mem(base_mem, ablate_flags={"use_dual_consult": False})
        ablations.append(("w/o Orthogonal Card Consultation (1-Call Mode)", sm, pc))

    variant_specs = [
        ("w/o LFFY Hierarchy (Flat JiaJian + SelfCal + Flat Episodic)", {"use_li_fa": False, "use_fang_cards": False, "use_diff_lffy_ep": False, "use_dual_consult": False}),
        ("w/o Multi-Scale FormulaSyndromeCards (Stage-3 Fang)", {"use_fang_cards": False, "use_dual_consult": False}),
        ("w/o Pathogenesis & Principle Layer (Stage-1/2 Li-Fa)", {"use_li_fa": False, "use_dual_consult": False}),
        ("w/o Residual Jia-Jian (Pure Li->Fa->Fang + SelfCal ONLY)", {"use_jiajian": False, "use_dual_consult": False}),
        ("w/o Autonomous Clinical Sign Lexicon (Stage-0 Signs)", {"use_learned_signs": False, "use_dual_consult": False}),
        ("w/o Monarch-Minister & Register Self-Calibration", {"use_self_cal": False, "use_dual_consult": False}),
        ("w/o Differential LFFY Precedent Memory (Neocortex ONLY)", {"use_episodic": False, "use_dual_consult": False}),
        ("w/o Neocortical LFFY & JiaJian (SelfCal + Episodic ONLY)", {"use_li_fa": False, "use_fang_cards": False, "use_jiajian": False, "use_dual_consult": False}),
    ]
    for label, flags in variant_specs:
        sm, pc = _eval_mem(base_mem, ablate_flags=flags)
        ablations.append((label, sm, pc))

    sm_raw, pc_raw = _eval_mem(base_mem, raw_only=True)
    ablations.append(("w/o System-1 (System-2 d1 Raw Only)", sm_raw, pc_raw))

    sm_nos2, pc_nos2 = _eval_mem(base_mem, sys1_text_only=True)
    ablations.append(("w/o System-2 Deliberation (System-1 Text LFFY Only)", sm_nos2, pc_nos2))

    # Compare Zero-Handcrafted-Rule Autonomous Li/Fa vs Handcrafted 36-Node Ontology Rules Li/Fa
    alt_li_mode = "ontology_rules" if base_mem.li_mode == "autonomous" else "autonomous"
    alt_mem = copy.deepcopy(base_mem)
    alt_mem.li_mode = alt_li_mode
    if alt_mem.n_cases >= 4:
        alt_mem.consolidate_hierarchy(kb)
    alt_label = (
        "Handcrafted 36-Node Ontology Rules Li-Fa (vs Pharmacopoeia-Grounded Autonomous)"
        if alt_li_mode == "ontology_rules"
        else "Pharmacopoeia-Grounded Autonomous Li-Fa (vs Handcrafted Ontology Rules)"
    )
    sm_alt, pc_alt = _eval_mem(alt_mem)
    ablations.append((alt_label, sm_alt, pc_alt))

    cids = sorted(full_pc)
    ab_rows = []
    for label, sm, pc in ablations:
        delta = None
        if label != full_label:
            delta = clustered_paired_bootstrap(
                {c: full_pc[c]["p@5"] for c in cids},
                {c: pc[c]["p@5"] for c in cids},
                group_by_cid,
                samples=args.bootstrap,
                seed=42,
            )
        ab_rows.append({"variant": label, "summary": sm, "delta_vs_full_p5": delta})
    _apply_holm_bonferroni([r for r in ab_rows if r["delta_vs_full_p5"] is not None], metric_keys=("delta_vs_full_p5",))

    save_json(out / "ablation_report.json", {
        "n_formula_cards": len(base_mem.grad_cards),
        "n_learned_signs": len(base_mem.learned_signs_list),
        "learning_curve": curve,
        "ablations": ab_rows,
    })

    lines = [
        f"# H-LFFY Continual Evolution Curve & 4-Stage LFFY Ablation ({args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}], n={len(eval_cases)})",
        "",
        "## Continual Skill Evolution Curve (Frozen Snapshots, 1-Call Mode)",
        "",
        "| Revealed Cases | Graduated 方证技能卡 | Learned 审症词 | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | Safety |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in curve:
        s = row["summary"]
        lines.append(
            f"| {row['n_cases']} | {row['n_formula_cards']} | {row['n_learned_signs']} | "
            f"**{_pct(s['p@5'])}** | {_pct(s['r@5'])} | {_pct(s['f1@5'])} | "
            f"{_pct(s['f1@1'])} | {_pct(s['tail_p@5'])} | {_pct(s['safety'])} |"
        )
    lines.extend([
        "",
        f"## Hierarchical Li–Fa–Fang–Yao Component Ablation (`{full_label} − Variant`)",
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
    print(f"[hlffy:ablate] Wrote {md_path}", flush=True)


def _cmd_transfer(args) -> None:
    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = _resources_hydrated(cfg)
    eval_cases = _select_eval_slice(splits, args.split, args.eval_start, args.n_eval)
    top20 = _top20_herbs(splits["train"][: max(500, args.top20_n)])
    group_by_cid = {c.cid: (getattr(c, "text_key", "") or c.cid) for c in eval_cases}

    skills_obj = read_json(Path(args.skills_json))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path) if args.cache_path else (out / "llm_cache.sqlite")
    llm = make_dual_llm(cfg, cache_path)
    try:
        res = evaluate_symbolic_card_transfer(
            kb,
            llm,
            skills_obj,
            eval_cases,
            out,
            workers=args.workers or cfg.llm.workers,
            top20=top20,
            verbose=True,
        )
    finally:
        llm.close()

    zs = res["zero_shot_summary"]
    st = res["symbolic_transfer_summary"]
    ot = res["orthogonal_symbolic_summary"]
    ca = res.get("card_assisted_orthogonal_summary", ot)
    z_pc = res["zero_shot_per_case"]
    s_pc = res["symbolic_transfer_per_case"]
    o_pc = res["orthogonal_symbolic_per_case"]
    ca_pc = res.get("card_assisted_orthogonal_per_case", o_pc)
    cids = sorted(z_pc)
    boot_1c = {
        m: clustered_paired_bootstrap({c: s_pc[c][m] for c in cids}, {c: z_pc[c][m] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42)
        for m in ("p@5", "r@5", "f1@5", "tail_p@5")
    }
    boot_2c = {
        m: clustered_paired_bootstrap({c: o_pc[c][m] for c in cids}, {c: z_pc[c][m] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42)
        for m in ("p@5", "r@5", "f1@5", "tail_p@5")
    }
    boot_ca = {
        m: clustered_paired_bootstrap({c: ca_pc[c][m] for c in cids}, {c: z_pc[c][m] for c in cids}, group_by_cid, samples=args.bootstrap, seed=42)
        for m in ("p@5", "r@5", "f1@5", "tail_p@5")
    }
    _apply_holm_bonferroni([boot_1c, boot_2c, boot_ca])
    report = {
        "target_model": cfg.llm.model,
        "source_skills_json": str(args.skills_json),
        "split": args.split,
        "n_eval": len(eval_cases),
        "n_text_groups": len(set(group_by_cid.values())),
        "n_transferred_cards": res["n_transferred_cards"],
        "symbolic_packets_fired": res["symbolic_packets_fired"],
        "consultation_fit_counts": res["consultation_fit_counts"],
        "zero_shot_summary": zs,
        "symbolic_transfer_1call_summary": st,
        "orthogonal_symbolic_2call_summary": ot,
        "card_assisted_orthogonal_summary": ca,
        "bootstrap_1call_vs_zeroshot": boot_1c,
        "bootstrap_2call_vs_zeroshot": boot_2c,
        "bootstrap_card_assisted_vs_zeroshot": boot_ca,
    }
    save_json(out / "transfer_report.json", report)

    lines = [
        f"# Zero-Weight Cross-Backbone Symbolic Skill-Card Transfer (`{cfg.llm.model}`, {args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}], n={len(eval_cases)})",
        "",
        f"- **Source Symbolic Skill Library**: `{args.skills_json}` (`{res['n_transferred_cards']}` cards, zero System-1 weights, zero training precedents, zero gradient updates)",
        f"- **Target Backbone**: `{cfg.llm.model}`",
        f"- **Symbolic Packets Fired**: `{res['symbolic_packets_fired']} / {len(eval_cases)}` (fit counts: `{res['consultation_fit_counts']}`)",
        "",
        "| Target Arm (Zero System-1 Weights) | Calls/Case | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `{cfg.llm.model} (Zero-Shot Deliberate)` | 1.00 | **{_pct(zs['p@5'])}** | {_pct(zs['r@5'])} | {_pct(zs['f1@5'])} | {_pct(zs['f1@1'])} | {_pct(zs['ndcg@5'])} | {_pct(zs['tail_p@5'])} | {_pct(zs['safety'])} |",
        f"| `{cfg.llm.model} + Symbolic Cards (1-Call Pure LLM)` | 1.00 | **{_pct(st['p@5'])}** | {_pct(st['r@5'])} | {_pct(st['f1@5'])} | {_pct(st['f1@1'])} | {_pct(st['ndcg@5'])} | {_pct(st['tail_p@5'])} | {_pct(st['safety'])} |",
        f"| `{cfg.llm.model} + Orthogonal Symbolic Cards (2-Call Pure LLM)` | 2.00 | **{_pct(ot['p@5'])}** | **{_pct(ot['r@5'])}** | **{_pct(ot['f1@5'])}** | {_pct(ot['f1@1'])} | {_pct(ot['ndcg@5'])} | {_pct(ot['tail_p@5'])} | {_pct(ot['safety'])} |",
        f"| `{cfg.llm.model} + Orthogonal Symbolic (2-Call Card-Assisted Aux)` | 2.00 | {_pct(ca['p@5'])} | {_pct(ca['r@5'])} | {_pct(ca['f1@5'])} | {_pct(ca['f1@1'])} | {_pct(ca['ndcg@5'])} | {_pct(ca['tail_p@5'])} | {_pct(ca['safety'])} |",
        "",
        f"- **1-Call Pure-LLM Symbolic ΔP@5 vs Zero-Shot**: {_pp(boot_1c['p@5']['mean_difference'])} {_ci(boot_1c['p@5'])}",
        f"- **2-Call Pure-LLM Orthogonal ΔP@5 vs Zero-Shot**: {_pp(boot_2c['p@5']['mean_difference'])} {_ci(boot_2c['p@5'])}",
        f"- **2-Call Pure-LLM Orthogonal ΔF1@5 vs Zero-Shot**: {_pp(boot_2c['f1@5']['mean_difference'])} {_ci(boot_2c['f1@5'])}",
    ]
    md_path = out / "transfer_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[hlffy:transfer] ZeroShot P@5={zs['p@5']*100:.2f}% -> 1Call P@5={st['p@5']*100:.2f}% ({_pp(boot_1c['p@5']['mean_difference'])}) "
        f"-> 2Call-Ortho P@5={ot['p@5']*100:.2f}% ({_pp(boot_2c['p@5']['mean_difference'])}) | Wrote {md_path}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="H-LFFY Hierarchical Li-Fa-Fang-Yao Skill Evolution Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--config", default="configs/hlffy.yaml")
    p_tr.add_argument("--run_name", default="")
    p_tr.add_argument("--out", default="")
    p_tr.add_argument("--cache_path", default="")
    p_tr.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    p_tr.add_argument("--consult_mode", choices=["", "1call", "dual"], default="")
    p_tr.add_argument("--n_stream", type=int, default=500)
    p_tr.add_argument("--workers", type=int, default=0)
    p_tr.add_argument("--set", action="append", default=[])

    p_ex = sub.add_parser("export")
    p_ex.add_argument("--config", default="configs/hlffy.yaml")
    p_ex.add_argument("--memory", required=True)
    p_ex.add_argument("--out", required=True)
    p_ex.add_argument("--set", action="append", default=[])

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--config", default="configs/hlffy.yaml")
    p_ev.add_argument("--memory", required=True)
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--cache_path", default="")
    p_ev.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    p_ev.add_argument("--consult_mode", choices=["1call", "dual"], default="1call")
    p_ev.add_argument("--reuse_d1_rollouts", default="")
    p_ev.add_argument("--split", choices=["val", "test"], default="val")
    p_ev.add_argument("--eval_start", type=int, default=0)
    p_ev.add_argument("--n_eval", type=int, default=0)
    p_ev.add_argument("--top20_n", type=int, default=1000)
    p_ev.add_argument("--workers", type=int, default=0)
    p_ev.add_argument("--set", action="append", default=[])

    p_bn = sub.add_parser("benchmark")
    p_bn.add_argument("--config", default="configs/hlffy.yaml")
    p_bn.add_argument("--hlffy_memory", required=True)
    p_bn.add_argument("--v4_memory", default="")
    p_bn.add_argument("--reuse_d1_rollouts", default="")
    p_bn.add_argument("--run_dual_consult", action="store_true")
    p_bn.add_argument("--out", required=True)
    p_bn.add_argument("--cache_path", default="")
    p_bn.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    p_bn.add_argument("--n_train", type=int, default=3000)
    p_bn.add_argument("--split", choices=["val", "test"], default="test")
    p_bn.add_argument("--eval_start", type=int, default=0)
    p_bn.add_argument("--n_eval", type=int, default=0)
    p_bn.add_argument("--llm_baselines", default="none")
    p_bn.add_argument("--import_llm_dirs", default="")
    p_bn.add_argument("--max_memory_train", type=int, default=0, help="0 = full train stream for verbal memory baselines")
    p_bn.add_argument("--no_unified_safety", action="store_true", help="Disable unified safety post-filter parity")
    p_bn.add_argument("--workers", type=int, default=0)
    p_bn.add_argument("--bootstrap", type=int, default=10000)
    p_bn.add_argument("--set", action="append", default=[])

    p_ab = sub.add_parser("ablate")
    p_ab.add_argument("--config", default="configs/hlffy.yaml")
    p_ab.add_argument("--run_dir", required=True)
    p_ab.add_argument("--memory", default="")
    p_ab.add_argument("--eval_rollouts", required=True)
    p_ab.add_argument("--out", required=True)
    p_ab.add_argument("--split", choices=["val", "test"], default="test")
    p_ab.add_argument("--eval_start", type=int, default=0)
    p_ab.add_argument("--n_eval", type=int, default=0)
    p_ab.add_argument("--top20_n", type=int, default=1000)
    p_ab.add_argument("--bootstrap", type=int, default=10000)
    p_ab.add_argument("--set", action="append", default=[])

    p_xf = sub.add_parser("transfer")
    p_xf.add_argument("--config", default="configs/hlffy.yaml")
    p_xf.add_argument("--skills_json", required=True)
    p_xf.add_argument("--out", required=True)
    p_xf.add_argument("--cache_path", default="")
    p_xf.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    p_xf.add_argument("--split", choices=["val", "test"], default="test")
    p_xf.add_argument("--eval_start", type=int, default=0)
    p_xf.add_argument("--n_eval", type=int, default=0)
    p_xf.add_argument("--top20_n", type=int, default=1000)
    p_xf.add_argument("--workers", type=int, default=0)
    p_xf.add_argument("--bootstrap", type=int, default=10000)
    p_xf.add_argument("--set", action="append", default=[])

    args = parser.parse_args(argv)
    if args.cmd == "train":
        _cmd_train(args)
    elif args.cmd == "export":
        _cmd_export(args)
    elif args.cmd == "eval":
        _cmd_eval(args)
    elif args.cmd == "benchmark":
        _cmd_benchmark(args)
    elif args.cmd == "ablate":
        _cmd_ablate(args)
    elif args.cmd == "transfer":
        _cmd_transfer(args)


if __name__ == "__main__":
    main()
