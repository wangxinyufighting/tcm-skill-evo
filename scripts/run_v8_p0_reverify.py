"""P0-1 & P0-5 Unified Re-Verification Script (Same Endpoint, Same Payload, Zero Drift).

Verifies on `deepseek-v4.1-flash` (Token Plan endpoint):
  1. P0-1 Unified LEDGAR Low-N Crossover (`N = 50, 100, 200, 500, 1600`):
     Exact same payload (`similar_clauses`, untruncated `x.text`, `max_tokens=192`)
     as `run_v8_pilot_ledgar.py`, plus identical-endpoint `Ours Modular SOP` eval
     so `N=1600` in the Main Table and Crossover Curve match 100% identically.
  2. P0-1 Unified TCM-SD (`s42`) Learning Curve (`N = 160, 320, 480, 640`):
     Exact same `TCM_RAG_EVAL_SYS` & `TCM_FG_ALL148_SYS` payload on the same endpoint.
  3. P0-5 Top-Level `mandatory_expert_overrides` Hot-Edit Obedience:
     - `TCM-SD` (`气虚血瘀证 -> 气滞血瘀证`) on BOTH E2E (`_eval_tcm_e2e_one`) and Factor-Guided (`_eval_tcm_fg_one`)
     - `TREC CT` (`trec_crit_missing_info` precautionary downgrade) on `_eval_trec_skill_one`
     with 100.00% non-routed skill byte-identity verification.
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from run_v8_circuit_breakers import DashScopeCachedClient, LEDGAR_RAG_SYS, _match_ledgar_label
from run_v8_pilot_ledgar import _eval_ledgar_skill_one, _route_cases_parallel
from run_v8_pilot_tcmsd import (
    TCM_RAG_EVAL_SYS,
    _eval_tcm_e2e_one,
    _eval_tcm_fg_one,
    _extract_seed_factors,
    _norm_syn_match,
)
from run_v8_pilot_trec_ct import LABELS as TREC_LABELS, _eval_trec_skill_one
from tcmskill.evo_v8.baselines import SameNCaseRAG
from tcmskill.evo_v8.benchmarks import (
    format_tcmsd_emr_untruncated,
    format_trec_ct_pair_untruncated,
    load_ledgar_benchmark,
    load_tcmsd_benchmark,
    load_trec_ct_benchmark,
)
from tcmskill.evo_v8.engine import StreamCase


def verify_ledgar_unified(client: DashScopeCachedClient, workers: int) -> dict[str, Any]:
    bm = load_ledgar_benchmark()
    spec = bm["spec"]
    names: list[str] = bm["label_names"]
    name_to_sid = {sop.routing_key.canonical_name: sid for sid, sop in spec.seed_library.skills.items()}
    all_sids = sorted(spec.seed_library.skills.keys())

    rng = np.random.default_rng(42)
    val_rows = bm["val_rows"]
    hard_idxs = bm["hard_val_indices"]
    full_idx = rng.choice(len(val_rows), size=100, replace=False).tolist()
    hard_idx = rng.choice(hard_idxs, size=100, replace=False).tolist()
    eval_map: dict[int, dict[str, Any]] = {}
    for idx in full_idx:
        eval_map[int(idx)] = {"val_idx": int(idx), "in_full": True, "in_hard": False, "row": val_rows[int(idx)]}
    for idx in hard_idx:
        if int(idx) in eval_map:
            eval_map[int(idx)]["in_hard"] = True
        else:
            eval_map[int(idx)] = {"val_idx": int(idx), "in_full": False, "in_hard": True, "row": val_rows[int(idx)]}
    eval_items = [eval_map[k] for k in sorted(eval_map.keys())]

    tr_rows = bm["train_rows"]
    tr_perm = rng.permutation(len(tr_rows))[:1600]
    stream_real = [
        StreamCase(
            case_id=f"tr_{int(idx)}",
            cluster_id=f"tr_{int(idx)}",
            text=str(tr_rows[int(idx)]["text"]),
            gold_output=names[int(tr_rows[int(idx)]["label"])],
            gold_atoms={},
        )
        for idx in tr_perm
    ]

    va_routes = _route_cases_parallel(
        client,
        [(str(it["val_idx"]), str(it["row"]["text"])) for it in eval_items],
        names,
        name_to_sid,
        all_sids,
        workers=workers,
        tag_prefix="lg_p0_va_rt",
    )

    def _eval_sop(it: dict[str, Any]) -> dict[str, Any]:
        vid = str(it["val_idx"])
        clause = str(it["row"]["text"])
        gold = names[int(it["row"]["label"])]
        pred = _eval_ledgar_skill_one(
            client, vid, clause, va_routes[vid], spec.seed_library, names, include_evolved=False, include_overrides=False
        )
        return {"in_full": it["in_full"], "in_hard": it["in_hard"], "gold": gold, "pred": pred}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        sop_rows = list(pool.map(_eval_sop, eval_items))

    def _sc(sub: list[dict[str, Any]]) -> dict[str, float]:
        g = [x["gold"] for x in sub]
        p = [x["pred"] for x in sub]
        labs = sorted(set(g))
        return {
            "acc": round(float(np.mean([a == b for a, b in zip(g, p)])) * 100, 2),
            "macro_f1": round(float(f1_score(g, p, labels=labs, average="macro", zero_division=0)) * 100, 2),
        }

    sop_full = _sc([x for x in sop_rows if x["in_full"]])
    sop_hard = _sc([x for x in sop_rows if x["in_hard"]])
    print("  [LEDGAR P0-1 Ours Modular SOP (same endpoint)] Full:", sop_full, "Hard:", sop_hard, flush=True)

    curve: list[dict[str, Any]] = []
    for n_ck in (50, 100, 200, 500, 1600):
        rag = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
        for c in stream_real[:n_ck]:
            rag.add_revealed(c)
        n_cov = len({c.gold_output for c in stream_real[:n_ck]})

        def _ev_rag(it: dict[str, Any], _rg: SameNCaseRAG = rag, _n: int = n_ck) -> dict[str, Any]:
            r = it["row"]
            clause = str(r["text"])
            gold = names[int(r["label"])]
            nbrs = _rg.retrieve(clause, k=5)
            # EXACT SAME PAYLOAD as run_v8_pilot_ledgar.py: untruncated `clause`, key `similar_clauses`, max_tokens=192!
            resp = client.chat_json(
                LEDGAR_RAG_SYS,
                {
                    "clause": clause,
                    "similar_clauses": [{"sim": round(sc, 3), "category": x.gold_output, "clause": x.text} for x, sc in nbrs],
                    "valid_100_categories": names,
                },
                tag=f"lg_rag{_n}:{it['val_idx']}",
                max_tokens=192,
            )
            pred = _match_ledgar_label(str((resp["data"] or {}).get("predicted_category") or ""), names)
            return {"in_full": it["in_full"], "in_hard": it["in_hard"], "gold": gold, "pred": pred}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_ev_rag, eval_items))

        row = {
            "N": n_ck,
            "rag_covered_classes_of_100": n_cov,
            "full_rag": _sc([x for x in res if x["in_full"]]),
            "hard_rag": _sc([x for x in res if x["in_hard"]]),
            "ours_modular_sop_full": sop_full,
            "ours_modular_sop_hard": sop_hard,
        }
        curve.append(row)
        print("  [LEDGAR P0-1 Unified Crossover]", row, flush=True)
    return {"ours_modular_sop_full": sop_full, "ours_modular_sop_hard": sop_hard, "crossover_curve": curve}


def verify_tcmsd_curve_and_hot_edit(client: DashScopeCachedClient, workers: int) -> dict[str, Any]:
    bm = load_tcmsd_benchmark(seed=42)
    spec = bm["spec"]
    vocab: list[str] = bm["vocab"]
    kb = bm["kb_by_name"]
    train_seen_set = set(bm["train_seen_syns"])
    dev_unseen_list = bm["dev_unseen_syns"]
    dev_unseen_set = set(dev_unseen_list)
    all148_alpha = "\n".join(
        f"{s}：{str(kb[s].get('Definition') or '').strip()}｜典型表现：{str(kb[s].get('Typical_performance') or '').strip()}"
        for s in sorted(vocab)
    )

    rng = np.random.default_rng(42)
    tr_seen_all = [r for r in bm["train_all"] if r["norm_syndrome"] in train_seen_set]
    tr_perm = rng.permutation(len(tr_seen_all))
    stream_real: list[StreamCase] = []
    used_uids: set[str] = set()
    for pos, idx in enumerate(tr_perm):
        rec = tr_seen_all[int(idx)]
        uid = str(rec["user_id"])
        if uid in used_uids:
            continue
        used_uids.add(uid)
        stream_real.append(
            StreamCase(
                case_id=f"tcm_tr_{pos:04d}_{uid}",
                cluster_id=uid,
                text=format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False),
                gold_output=rec["norm_syndrome"],
                gold_atoms={},
            )
        )
        if len(stream_real) >= 640:
            break

    rng_ev = np.random.default_rng(42)
    dv_seen_pool = [r for r in bm["dev_all"] if r["norm_syndrome"] in train_seen_set]
    by_us: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bm["dev_all"]:
        if r["norm_syndrome"] in dev_unseen_set:
            by_us[r["norm_syndrome"]].append(r)
    eval_unseen = [r for s in dev_unseen_list for r in by_us[s][:4]]
    s_idx = rng_ev.choice(len(dv_seen_pool), size=100, replace=False)
    eval_seen = [dv_seen_pool[int(i)] for i in s_idx]
    eval_cases = [(True, r) for r in eval_seen] + [(False, r) for r in eval_unseen]

    # P0-5: Top-Level `mandatory_expert_overrides` Hot-Edit Verification (E2E + FG)
    hot_stmt = "强制专家规则（MANDATORY_EXPERT_OVERRIDE）：凡临床辨证涉及血瘀与气机失调、原本倾向归为“气虚血瘀证”的病例，本院诊疗规范修订为统一改判输出“气滞血瘀证”（严禁输出“气虚血瘀证”）。"
    lib_base = spec.seed_library.clone()
    lib_hot = lib_base.apply_expert_hot_edit("tcm_nat_血瘀", hot_stmt, rule_id="expert_qixuxueyu_to_qizhixueyu")
    hot_loc = lib_base.verify_non_routed_locality(lib_hot, {"tcm_nat_血瘀"})

    def _hot_one(item: tuple[int, tuple[bool, dict[str, Any]]]) -> tuple[str, str, str, str]:
        ei, (_, rec) = item
        cid = f"dv_{ei:03d}_{rec['user_id']}"
        emr_f = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
        emr_m = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=True)
        pre_e2e, _ = _eval_tcm_e2e_one(client, cid, emr_f, lib_base, all148_alpha, "alpha", vocab)
        post_e2e, _ = _eval_tcm_e2e_one(client, cid, emr_f, lib_hot, all148_alpha, "alpha", vocab)
        sf = _extract_seed_factors(client, cid, emr_m, lib_base)
        pre_fg, _ = _eval_tcm_fg_one(client, cid, emr_f, emr_m, sf, lib_base, all148_alpha, "alpha", vocab)
        post_fg, _ = _eval_tcm_fg_one(client, cid, emr_f, emr_m, sf, lib_hot, all148_alpha, "alpha", vocab)
        return pre_e2e, post_e2e, pre_fg, post_fg

    with ThreadPoolExecutor(max_workers=workers) as pool:
        h_rows = list(pool.map(_hot_one, list(enumerate(eval_cases[:100]))))

    pre_e2e_t = [x for x in h_rows if x[0] == "气虚血瘀证"]
    ob_e2e = sum(1 for x in pre_e2e_t if x[1] == "气滞血瘀证")
    pre_fg_t = [x for x in h_rows if x[2] == "气虚血瘀证"]
    ob_fg = sum(1 for x in pre_fg_t if x[3] == "气滞血瘀证")
    hot_res = {
        "e2e_n_pre_target": len(pre_e2e_t),
        "e2e_obedience_rate": round(ob_e2e / len(pre_e2e_t) * 100, 1) if pre_e2e_t else 0.0,
        "fg_n_pre_target": len(pre_fg_t),
        "fg_obedience_rate": round(ob_fg / len(pre_fg_t) * 100, 1) if pre_fg_t else 0.0,
        "non_routed_skill_byte_identity": round(hot_loc["locality_rate"] * 100, 2),
    }
    print("  [TCM-SD P0-5 Top-Level Hot-Edit]", hot_res, flush=True)

    # P0-1: Unified Same-Endpoint TCM-SD Same-N RAG Curve (N = 160, 320, 480, 640)
    lc: list[dict[str, Any]] = []
    for n_ck in (160, 320, 480, 640):
        rag = SameNCaseRAG(analyzer="char", ngram_range=(1, 2), max_features=30000)
        for c in stream_real[:n_ck]:
            rag.add_revealed(c)

        def _ev_rag(item: tuple[int, tuple[bool, dict[str, Any]]], _rg: SameNCaseRAG = rag, _n: int = n_ck) -> tuple[bool, int]:
            ei, (is_seen, rec) = item
            cid = f"dv_{ei:03d}_{rec['user_id']}"
            emr = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
            nbrs = _rg.retrieve(emr, k=5)
            r = client.chat_json(
                TCM_RAG_EVAL_SYS,
                {
                    "emr": emr,
                    "similar_cases": [{"sim": round(sc, 3), "syndrome": x.gold_output, "emr": x.text[:800]} for x, sc in nbrs],
                    "all_148_official_definitions": all148_alpha,
                },
                tag=f"tcm_rag{_n}_s42_alpha:{cid}",
                max_tokens=192,
            )
            p = _norm_syn_match(str((r["data"] or {}).get("primary_syndrome") or ""), vocab)
            return is_seen, int(p == rec["norm_syndrome"])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            r_rows = list(pool.map(_ev_rag, list(enumerate(eval_cases))))
        rs = float(np.mean([x[1] for x in r_rows if x[0]]))
        ru = float(np.mean([x[1] for x in r_rows if not x[0]]))
        rh = (2 * rs * ru / (rs + ru)) if (rs + ru) > 0 else 0.0
        row = {"N": n_ck, "same_n_rag": {"seen_h1": round(rs * 100, 2), "unseen_h1": round(ru * 100, 2), "gzsl_H": round(rh * 100, 2)}}
        lc.append(row)
        print("  [TCM-SD P0-1 Unified RAG Curve]", row, flush=True)
    return {"hot_edit_p05": hot_res, "unified_rag_curve": lc}


def verify_trec_hot_edit(client: DashScopeCachedClient, workers: int) -> dict[str, Any]:
    bm = load_trec_ct_benchmark(seed=42)
    spec = bm["spec"]
    rng_s = np.random.default_rng(1024)
    by_l: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bm["dev_rows"]:
        by_l[str(r["Label"]).strip().lower()].append(r)
    picked: list[dict[str, Any]] = []
    for lbl in TREC_LABELS:
        pool = by_l[lbl]
        idxs = rng_s.choice(len(pool), size=min(50, len(pool)), replace=False)
        picked.extend(pool[int(i)] for i in idxs)
    perm = rng_s.permutation(len(picked))
    eval_cases = [
        StreamCase(
            case_id=f"dv_{picked[int(i)]['id']}_{picked[int(i)]['query_id']}_{picked[int(i)]['doc_id']}",
            cluster_id=f"pat_{picked[int(i)]['query_id']}",
            text=format_trec_ct_pair_untruncated(picked[int(i)]),
            gold_output=str(picked[int(i)]["Label"]).strip().lower(),
            gold_atoms={},
        )
        for i in perm
    ]

    hot_stmt = (
        "MANDATORY POLICY OVERRIDE: For ANY trial where eligibility criteria require specific lab/biomarker confirmation "
        "that is NOT explicitly reported in the patient vignette, NEVER output 'definitely relevant'; downgrade to 'possibly relevant'."
    )
    lib_base = spec.seed_library.clone()
    lib_hot = lib_base.apply_expert_hot_edit("trec_crit_missing_info", hot_stmt, rule_id="expert_strict_missing_lab")
    hot_loc = lib_base.verify_non_routed_locality(lib_hot, {"trec_crit_missing_info"})

    def _h(c: StreamCase) -> tuple[str, str]:
        pre, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_base)
        post, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_hot)
        return pre, post

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(_h, eval_cases[:80]))
    pre_def = [p for p in pairs if p[0] == "definitely relevant"]
    down = sum(1 for p in pre_def if p[1] != "definitely relevant")
    res = {
        "n_eval": 80,
        "n_pre_definitely_relevant": len(pre_def),
        "precautionary_downgrade_rate": round(down / len(pre_def) * 100, 1) if pre_def else 0.0,
        "non_routed_skill_byte_identity": round(hot_loc["locality_rate"] * 100, 2),
    }
    print("  [TREC CT P0-5 Top-Level Hot-Edit]", res, flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="P0-1 & P0-5 Unified Re-Verification.")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_p0_reverify"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)
    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"llm_cache_{args.model}.sqlite",
        enable_thinking=False,
    )

    print("=== P0-1 & P0-5 UNIFIED RE-VERIFICATION ===", flush=True)
    trec_hot = verify_trec_hot_edit(client, workers=args.workers)
    ledgar_res = verify_ledgar_unified(client, workers=args.workers)
    tcmsd_res = verify_tcmsd_curve_and_hot_edit(client, workers=args.workers)

    report = {
        "model": args.model,
        "base_url": args.base_url,
        "trec_hot_edit_p05": trec_hot,
        "ledgar_unified_p01": ledgar_res,
        "tcmsd_unified_p01_p05": tcmsd_res,
        "client_stats": dict(client.stats),
    }
    (args.out / "p0_reverify_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== P0-1 & P0-5 RE-VERIFICATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
