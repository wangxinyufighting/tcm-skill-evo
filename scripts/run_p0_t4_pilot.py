#!/usr/bin/env python3
"""P0 T4: 200-case Gancao-EMR val pilot with strict <=800 LLM call budget.

Runs 2 non-LLM baselines (GlobalFrequent, KNNVoting) + 4 DeepSeek conditions
(Zero-shot, Case-RAG k=5, Oracle Syndrome+Treatment, Oracle Syndrome+Treatment+Formula)
through the unified `rskill.OnlineEngine` with pre-reveal JSONL persistence, SQLite cache,
and hard `max_live_calls=800` guard.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import (
    CaseRAGBaseline,
    GlobalFrequentBaseline,
    KNNVotingBaseline,
    ZeroShotLLMBaseline,
)
from rskill.data import (
    HerbNormalizer,
    apply_saved_splits,
    build_group_splits,
    load_gancao_emr,
    save_splits,
)
from rskill.engine import OnlineEngine
from rskill.llm import CostLedger, MockRSkillLLM, RSkillLLMClient
from rskill.metrics import LLMRationaleJudge, evaluate_predictions
from rskill.schema import CaseGold, CaseInput, GoldStore, MemoryState
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni


def sample_val_cases(val_cases: list[CaseInput], *, n: int = 200, seed: int = 42) -> list[CaseInput]:
    """Deterministic doctor-stratified draw of `n` cases from canonical Gancao `val`."""
    by_doc: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in val_cases:
        by_doc[c.doctor_id].append(c)
    docs = sorted(by_doc)
    rng = random.Random(seed)
    per_doc = n // len(docs)
    rem = n % len(docs)
    picked: list[CaseInput] = []
    for idx, d in enumerate(docs):
        pool = sorted(by_doc[d], key=lambda c: c.case_id)
        rng.shuffle(pool)
        take = per_doc + (1 if idx < rem else 0)
        picked.extend(pool[:take])
    picked.sort(key=lambda c: c.case_id)
    assert len(picked) == n
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="runs/p0_t4_pilot")
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--knn_k", type=int, default=20)
    ap.add_argument("--rag_k", type=int, default=5)
    ap.add_argument("--base_url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--model", default="workbuddy-ai/deepseek-v4.1-flash")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_live_calls", type=int, default=0, help="0 = unlimited (for free magpie deepseek-v4.1-flash)")
    ap.add_argument("--run_llm_judge", action="store_true", default=True)
    ap.add_argument("--no_llm_judge", action="store_false", dest="run_llm_judge")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    split_path = ROOT / "data" / "gancao_emr_rskill" / "splits.json"
    if split_path.exists():
        splits = apply_saved_splits(gc_cases, split_path)
    else:
        splits = build_group_splits(gc_cases, val_frac=0.08, test_frac=0.20, seed=42, stratify_by_doctor=True)
        save_splits(splits, split_path, meta={"dataset": "Gancao-TCM-Instruct", "seed": 42})

    train_cases = splits["train"]
    val_cases = splits["val"]
    eval_cases = sample_val_cases(val_cases, n=args.n_val, seed=args.seed)

    # Audit the sampled 200-case subset
    sample_audit = {
        "n_cases": len(eval_cases),
        "seed": args.seed,
        "strategy": "doctor_stratified_uniform_random",
        "n_unique_text_keys": len({c.text_key for c in eval_cases}),
        "n_unique_patient_groups": len({c.patient_group_id for c in eval_cases}),
        "n_doctors": len({c.doctor_id for c in eval_cases}),
        "per_doctor_counts": dict(sorted(collections.Counter(c.doctor_id for c in eval_cases).items())),
        "fill_rates": {
            "herbs": sum(1 for c in eval_cases if len(gc_golds[c.case_id].herbs) > 0) / len(eval_cases),
            "syndrome": sum(1 for c in eval_cases if len(gc_golds[c.case_id].syndrome) > 0) / len(eval_cases),
            "treatment": sum(1 for c in eval_cases if len(gc_golds[c.case_id].treatment) > 0) / len(eval_cases),
            "formula": sum(1 for c in eval_cases if len(gc_golds[c.case_id].formula) > 0) / len(eval_cases),
            "disease": sum(1 for c in eval_cases if len(gc_golds[c.case_id].disease) > 0) / len(eval_cases),
        },
        "case_ids": [c.case_id for c in eval_cases],
    }
    print(f"[T4] Sampled {len(eval_cases)} val cases across {sample_audit['n_doctors']} doctors, "
          f"{sample_audit['n_unique_text_keys']} text_keys", flush=True)

    # Populate frozen train MemoryState (strictly WITHOUT hidden rationales)
    mem = MemoryState()
    train_vocab: set[str] = set()
    for c in train_cases:
        g = gc_golds[c.case_id]
        mem.add(c, g, include_rationale=False)
        train_vocab.update(g.herbs)
    mem.assert_disjoint_from(eval_cases)
    active_vocab_size = len(train_vocab)

    # Separate oracle hint dict (ONLY passed to oracle ablation agents, never attached to CaseInput)
    oracle_hints = {
        c.case_id: {
            "syndrome": list(gc_golds[c.case_id].syndrome),
            "treatment": list(gc_golds[c.case_id].treatment),
            "formula": list(gc_golds[c.case_id].formula),
        }
        for c in eval_cases
    }

    ledger = CostLedger()
    cap = args.max_live_calls if args.max_live_calls > 0 else None
    if args.mock:
        llm = MockRSkillLLM(ledger=ledger, max_live_calls=cap)
    else:
        llm = RSkillLLMClient(
            base_url=args.base_url,
            model=args.model,
            cache_path=out_dir / "llm_cache.sqlite",
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=120,
            max_retries=3,
            max_live_calls=cap,
            ledger=ledger,
        )

    agents = [
        ("global_freq", GlobalFrequentBaseline(top_k=15), 1),
        (f"knn_k{args.knn_k}", KNNVotingBaseline(k=args.knn_k, top_k=15, weighted=True), 1),
        ("zero_shot_llm", ZeroShotLLMBaseline(llm, normalizer=norm, oracle_mode=None, task_name="zero_shot_llm", temperature=args.temperature), args.workers),
        ("case_rag_k5", CaseRAGBaseline(llm, k=args.rag_k, normalizer=norm, task_name="case_rag_k5", temperature=args.temperature), args.workers),
        ("oracle_syn_trt", ZeroShotLLMBaseline(llm, normalizer=norm, oracle_mode="syndrome_treatment", oracle_hints=oracle_hints, task_name="oracle_syn_trt", temperature=args.temperature), args.workers),
        ("oracle_syn_trt_formula", ZeroShotLLMBaseline(llm, normalizer=norm, oracle_mode="syndrome_treatment_formula", oracle_hints=oracle_hints, task_name="oracle_syn_trt_formula", temperature=args.temperature), args.workers),
    ]

    engine = OnlineEngine(fsync=True)
    eval_results: dict[str, dict] = {}
    all_preds_by_arm: dict[str, dict] = {}

    for arm_name, agent, workers in agents:
        arm_t0 = time.monotonic()
        pred_file = out_dir / f"preds_{arm_name}.jsonl"
        print(f"[T4] Running arm={arm_name} (workers={workers})...", flush=True)
        # Pre-warm TF-IDF index on main thread before parallel worker pool if needed
        if hasattr(agent, "_index"):
            agent._index.ensure(mem)
        preds, revealed_golds = engine.run(
            eval_cases,
            GoldStore(gc_golds),
            agent,
            mem,
            pred_file,
            update=False,
            workers=1 if args.mock else workers,
            resume=True,
        )
        all_preds_by_arm[arm_name] = preds
        ev = evaluate_predictions(
            eval_cases,
            preds,
            revealed_golds,
            active_vocab_size=active_vocab_size,
            k=5,
            n_boot=5000,
            seed=42,
        )
        s = ev["summary"]
        print(
            f"     DONE {arm_name} in {time.monotonic()-arm_t0:.1f}s | "
            f"P@5={s['p@5']*100:.2f}% R@5={s['r@5']*100:.2f}% F1@5={s['f1@5']*100:.2f}% "
            f"NDCG@5={s['ndcg@5']*100:.2f}% MacroR@5={s['herb_macro_recall@5']*100:.2f}% "
            f"Cov@5={s['cov@5']*100:.2f}% ok={s['ok']*100:.1f}%",
            flush=True,
        )
        eval_results[arm_name] = ev

    # Run LLMRationaleJudge on Zero-shot and Case-RAG (syndrome & treatment) using free deepseek-v4.1-flash
    group_by_cid = {c.case_id: c.text_key for c in eval_cases}
    llm_judge_results: dict[str, dict] = {}
    if args.run_llm_judge:
        from concurrent.futures import ThreadPoolExecutor

        for arm_name in ("zero_shot_llm", "case_rag_k5"):
            jt0 = time.monotonic()
            judge = LLMRationaleJudge(llm, task_prefix=f"judge_{arm_name}")
            arm_preds = all_preds_by_arm[arm_name]
            print(f"[T4] Running LLMRationaleJudge on {arm_name} (syndrome & treatment)...", flush=True)

            def _judge_case(c: CaseInput) -> tuple[str, dict, dict]:
                p = arm_preds[c.case_id]
                g = gc_golds[c.case_id]
                rs = judge.judge(f"{arm_name}:{c.case_id}", "syndrome", p.syndrome, g.syndrome)
                rt = judge.judge(f"{arm_name}:{c.case_id}", "treatment", p.treatment, g.treatment)
                return c.case_id, rs, rt

            per_c_judge: dict[str, dict] = {}
            jw = 1 if args.mock else args.workers
            if jw > 1:
                with ThreadPoolExecutor(max_workers=jw) as pool:
                    for cid, rs, rt in pool.map(_judge_case, eval_cases):
                        per_c_judge[cid] = {"syndrome": rs, "treatment": rt}
            else:
                for c in eval_cases:
                    cid, rs, rt = _judge_case(c)
                    per_c_judge[cid] = {"syndrome": rs, "treatment": rt}

            syn_eq = {cid: (1.0 if d["syndrome"]["equivalent"] else 0.0) for cid, d in per_c_judge.items()}
            syn_sc = {cid: float(d["syndrome"]["score"]) for cid, d in per_c_judge.items()}
            trt_eq = {cid: (1.0 if d["treatment"]["equivalent"] else 0.0) for cid, d in per_c_judge.items()}
            trt_sc = {cid: float(d["treatment"]["score"]) for cid, d in per_c_judge.items()}
            b_syn_eq = cluster_bootstrap_ci(syn_eq, group_by_cid, n_boot=5000, seed=42)
            b_syn_sc = cluster_bootstrap_ci(syn_sc, group_by_cid, n_boot=5000, seed=42)
            b_trt_eq = cluster_bootstrap_ci(trt_eq, group_by_cid, n_boot=5000, seed=42)
            b_trt_sc = cluster_bootstrap_ci(trt_sc, group_by_cid, n_boot=5000, seed=42)
            llm_judge_results[arm_name] = {
                "syndrome_equiv_rate": b_syn_eq,
                "syndrome_score": b_syn_sc,
                "treatment_equiv_rate": b_trt_eq,
                "treatment_score": b_trt_sc,
                "ok_rate_syndrome": sum(1 for d in per_c_judge.values() if d["syndrome"]["ok"]) / len(eval_cases),
                "ok_rate_treatment": sum(1 for d in per_c_judge.values() if d["treatment"]["ok"]) / len(eval_cases),
                "shortcuts_syndrome": sum(1 for d in per_c_judge.values() if d["syndrome"].get("shortcut")),
                "shortcuts_treatment": sum(1 for d in per_c_judge.values() if d["treatment"].get("shortcut")),
                "per_case": per_c_judge,
            }
            print(
                f"     DONE Judge({arm_name}) in {time.monotonic()-jt0:.1f}s | "
                f"SynEquiv={b_syn_eq['mean']*100:.2f}% (score={b_syn_sc['mean']*100:.2f}%) | "
                f"TrtEquiv={b_trt_eq['mean']*100:.2f}% (score={b_trt_sc['mean']*100:.2f}%)",
                flush=True,
            )
        # Paired contrast of Case-RAG vs Zero-shot on LLM Judge scores
        j_contrasts = {}
        j_pvals = {}
        for fld, subk in (("syndrome", "equivalent"), ("syndrome", "score"), ("treatment", "equivalent"), ("treatment", "score")):
            la = {cid: float(llm_judge_results["case_rag_k5"]["per_case"][cid][fld][subk]) for cid in group_by_cid}
            rb = {cid: float(llm_judge_results["zero_shot_llm"]["per_case"][cid][fld][subk]) for cid in group_by_cid}
            ck = f"{fld}_{subk}"
            j_contrasts[ck] = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=5000, seed=42)
            j_pvals[ck] = j_contrasts[ck]["p_value"]
        for ck, apv in holm_bonferroni(j_pvals).items():
            j_contrasts[ck]["p_holm"] = apv
        llm_judge_results["contrasts_rag_vs_zs"] = j_contrasts

    # Paired cluster bootstrap contrasts + Holm-Bonferroni on P@5 and F1@5
    knn_name = f"knn_k{args.knn_k}"
    contrast_pairs = [
        ("zero_shot_llm", knn_name, "Zero-shot vs kNN"),
        ("case_rag_k5", "zero_shot_llm", "Case-RAG vs Zero-shot"),
        ("case_rag_k5", knn_name, "Case-RAG vs kNN"),
        ("oracle_syn_trt", "zero_shot_llm", "Oracle(Syn+Trt) vs Zero-shot"),
        ("oracle_syn_trt", "case_rag_k5", "Oracle(Syn+Trt) vs Case-RAG"),
        ("oracle_syn_trt", knn_name, "Oracle(Syn+Trt) vs kNN"),
        ("oracle_syn_trt_formula", "zero_shot_llm", "Oracle(Syn+Trt+Frm) vs Zero-shot"),
        ("oracle_syn_trt_formula", "oracle_syn_trt", "Oracle(Syn+Trt+Frm) vs Oracle(Syn+Trt)"),
        ("oracle_syn_trt_formula", "case_rag_k5", "Oracle(Syn+Trt+Frm) vs Case-RAG"),
        ("oracle_syn_trt_formula", knn_name, "Oracle(Syn+Trt+Frm) vs kNN"),
    ]
    group_by_cid = {c.case_id: c.text_key for c in eval_cases}
    contrasts: dict[str, dict] = {}
    for metric in ("p@5", "f1@5", "ndcg@5"):
        raw_c = {}
        pvals = {}
        for a, b, label in contrast_pairs:
            la = {cid: eval_results[a]["per_case"][cid][metric] for cid in group_by_cid}
            rb = {cid: eval_results[b]["per_case"][cid][metric] for cid in group_by_cid}
            res = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=5000, seed=42)
            key = f"{a}__vs__{b}"
            raw_c[key] = {"label": label, **res}
            pvals[key] = res["p_value"]
        adj = holm_bonferroni(pvals)
        for key, apv in adj.items():
            raw_c[key]["p_holm"] = apv
        contrasts[metric] = raw_c

    # Estimate optional LLMRationaleJudge budget needed for Zero-shot + Case-RAG
    judge_budget = {}
    for arm in ("zero_shot_llm", "case_rag_k5"):
        pc = eval_results[arm]["per_case"]
        syn_non_exact = sum(1 for v in pc.values() if v["syn_em_exact_set"] < 1.0)
        trt_non_exact = sum(1 for v in pc.values() if v["trt_em_exact_set"] < 1.0)
        judge_budget[arm] = {
            "syndrome_calls_needed": syn_non_exact,
            "treatment_calls_needed": trt_non_exact,
            "total_calls_needed": syn_non_exact + trt_non_exact,
        }

    if hasattr(llm, "close"):
        llm.close()

    report_payload = {
        "config": {
            "model": args.model,
            "base_url": args.base_url,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "knn_k": args.knn_k,
            "rag_k": args.rag_k,
            "max_live_calls": args.max_live_calls,
            "mock": args.mock,
            "n_train_memory": len(train_cases),
            "active_vocab_size": active_vocab_size,
        },
        "sample_audit": sample_audit,
        "arms": {k: v["summary"] for k, v in eval_results.items()},
        "llm_rationale_judge": {
            k: ({sk: sv for sk, sv in v.items() if sk != "per_case"} if isinstance(v, dict) else v)
            for k, v in llm_judge_results.items()
        },
        "contrasts": contrasts,
        "cost_ledger": ledger.summary(),
        "optional_llm_judge_budget_estimate": judge_budget,
        "total_elapsed_sec": round(time.monotonic() - t0, 2),
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[T4 DONE] Saved results to {res_path}", flush=True)
    print("CostLedger totals:", json.dumps(ledger.summary()["totals"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
