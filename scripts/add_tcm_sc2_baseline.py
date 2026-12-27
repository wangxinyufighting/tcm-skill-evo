#!/usr/bin/env python3
"""Add compute-matched Self_Consistency_2Call (2.00 calls/case) to saved TCM blind test[0:200] runs.

Reuses the saved S0_ZeroShot_1Call rollout as Call #1, runs an independent Call #2 (temperature=0.7),
merges via RRF, applies the unified safety post-filter, scores all metrics + true pre-filter RawSafe,
and runs paired clustered bootstrap (SymbolicCard_Gated_2Call_Adaptive - Self_Consistency_2Call).
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
import run_tcm_rolesep_symbolic_bench as TCM
from tcm_evo.cli import resources_from_config
from tcm_evo.data.dataset import text_key
from tcm_evo.dual_skill.agent import install_mock_handlers, score_prediction, summarize_metrics
from tcm_evo.dual_skill.baselines import apply_safety_filter
from tcm_evo.dual_skill.hlffy import CANONICAL_FA_SPECS
from tcm_evo.dual_skill.io_utils import digest, hydrate_kb_pharmacopoeia, load_dual_config, make_dual_llm, read_json, save_json
from verify_skill_contribution import clustered_paired_bootstrap


def _rrf_merge(h1: list[str], h2: list[str]) -> list[str]:
    sc: dict[str, float] = {}
    for i, h in enumerate(h1[:12]):
        sc[h] = sc.get(h, 0.0) + 1.0 / (3.0 + i)
    for i, h in enumerate(h2[:12]):
        sc[h] = sc.get(h, 0.0) + 0.92 / (3.0 + i)
    return [h for h, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))][:10]


def main() -> None:
    parser = argparse.ArgumentParser(description="Add Self_Consistency_2Call to saved TCM blind test runs")
    parser.add_argument("--domain", choices=["kechuan", "ptm_full"], required=True)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n_eval", type=int, default=200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default="openai_compatible")
    args = parser.parse_args()

    cfg_path = "configs/hlffy_kechuan.yaml" if args.domain == "kechuan" else "configs/hlffy.yaml"
    n_tr = 3556 if args.domain == "kechuan" else 3000
    cfg = load_dual_config(cfg_path, [f"llm.provider={args.llm}", f"llm.model={args.model}"])
    kb, splits, _ = resources_from_config(cfg)
    hydrate_kb_pharmacopoeia(kb, fa_specs=CANONICAL_FA_SPECS)

    train_cases = list(splits["train"][:n_tr])
    train_keys = {text_key(c.text) for c in train_cases}
    eval_cases = [c for c in splits["test"] if text_key(c.text) not in train_keys][: args.n_eval]
    vocab = sorted(kb.lexicon.labels)
    top20 = TCM._top20(train_cases)
    ips_w, active_vocab = TCM._train_herb_stats(train_cases, vocab)
    group_by_cid = {c.cid: text_key(c.text) for c in eval_cases}

    run_dir = Path(args.run_dir)
    s0_dir = run_dir / "S0_ZeroShot_1Call" / "rollouts"
    ours_dir = run_dir / "SymbolicCard_Gated_2Call_Adaptive" / "rollouts"
    sc2_dir = run_dir / "Self_Consistency_2Call" / "rollouts"
    sc2_dir.mkdir(parents=True, exist_ok=True)

    S0_SYS = """你是中医临床辨证与遣药专家。请根据患者病案 `case_text` 独立辨明病位病机，给出第二意见规范处方。
输出 **8~10 味** 规范常用中药（`herbs`，按临床核心必中度降序，最核心 5 味排前 5 位），严守十八反十九畏。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过60字依据"}"""

    llm = make_dual_llm(cfg, run_dir / "llm_cache_sc2.sqlite")
    if args.llm == "mock":
        install_mock_handlers(llm)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))

    def _one(c):
        rp = sc2_dir / f"{c.cid}.json"
        if rp.exists():
            saved = read_json(rp)
            if saved.get("case") == c.public():
                return saved
        s0_ro = read_json(s0_dir / f"{c.cid}.json")
        h1 = list(s0_ro.get("herbs") or [])
        pl = {"case_text": c.text, "perspective": "独立第二意见临床辨证遣药"}
        msgs = [{"role": "system", "content": S0_SYS}, {"role": "user", "content": json.dumps(pl, ensure_ascii=False, sort_keys=True)}]
        resp = llm.chat_json(msgs, temperature=0.7, sample_key=f"{c.cid}:{args.domain}:sc2:{digest(pl)[:6]}", task="tcm_sc2")
        if getattr(resp, "request_failed", False):
            raise RuntimeError(f"Transport failure on {c.cid}: {resp.error}")
        h2 = TCM._parse_herbs(resp, kb)
        merged = _rrf_merge(h1, h2) or h1
        ro = {"case": c.public(), "herbs": merged, "calls": 2.0, "prompt_chars": len(msgs[0]["content"]) + len(msgs[1]["content"])}
        save_json(rp, ro)
        return ro

    t0 = time.monotonic()
    try:
        if eff_w > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                ros = list(pool.map(_one, eval_cases))
        else:
            ros = [_one(c) for c in eval_cases]
    finally:
        llm.close()

    def _eval_rollouts(ro_list):
        per_case = {}
        gold_cnt, hit_cnt = collections.Counter(), collections.Counter()
        rec_top5 = set()
        raw_safe = 0
        for c, ro in zip(eval_cases, ro_list):
            rh = list(ro.get("herbs") or [])
            if not kb.safety.violations(rh[:10]):
                raw_safe += 1
            sh = apply_safety_filter(rh, kb, top_k=10)[0]
            gold = list(c.herbs)
            gset = set(gold)
            top5 = set(sh[:5])
            rec_top5.update(top5)
            for h in gset:
                gold_cnt[h] += 1
                if h in top5:
                    hit_cnt[h] += 1
            sc = score_prediction(sh, gold, kb, top20=top20)
            sc["ips_p@5"] = sum(ips_w.get(h, 1.0) for h in (top5 & gset)) / 5.0
            per_case[c.cid] = sc
        summ = summarize_metrics(list(per_case.values()))
        summ["ips_p@5"] = round(float(np.mean([r["ips_p@5"] for r in per_case.values()])), 4)
        summ["macro_r@5"] = round(float(np.mean([hit_cnt[h] / n for h, n in gold_cnt.items() if n >= 1])), 4)
        summ["cov@5"] = round(len(rec_top5) / max(1, active_vocab), 4)
        summ["raw_safe"] = round(raw_safe / max(1, len(eval_cases)), 4)
        summ["calls_per_case"] = 2.0
        return summ, per_case

    sc2_summ, sc2_pc = _eval_rollouts(ros)
    ours_ros = [read_json(ours_dir / f"{c.cid}.json") for c in eval_cases]
    _, ours_pc = _eval_rollouts(ours_ros)
    cids = sorted(group_by_cid)
    ct = {}
    for mk in ("p@5", "f1@5", "tail_p@5", "ips_p@5", "ndcg@5"):
        ct[mk] = clustered_paired_bootstrap(
            {cid: ours_pc[cid][mk] for cid in cids},
            {cid: sc2_pc[cid][mk] for cid in cids},
            group_by_cid,
            samples=10000,
            seed=42,
        )
    out = {"domain": args.domain, "model": args.model, "sc2_summary": sc2_summ, "ours_minus_sc2": ct}
    save_json(run_dir / "sc2_audit_summary.json", out)
    print(
        f"[SC2-{args.domain.upper()}-{args.model}] P@5={sc2_summ['p@5']*100:.2f}% Head={sc2_summ['head_p@5']*100:.2f}% "
        f"Tail={sc2_summ['tail_p@5']*100:.2f}% F1@5={sc2_summ['f1@5']*100:.2f}% IPS={sc2_summ['ips_p@5']*100:.2f}% "
        f"MacroR={sc2_summ['macro_r@5']*100:.2f}% RawSafe={sc2_summ['raw_safe']*100:.2f}% ({time.monotonic()-t0:.1f}s) | "
        f"Ours-SC2: dP5={ct['p@5']['mean_difference']*100:+.2f}pp (p={ct['p@5']['p_value']:.4f}), "
        f"dIPS={ct['ips_p@5']['mean_difference']*100:+.2f}pp (p={ct['ips_p@5']['p_value']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
