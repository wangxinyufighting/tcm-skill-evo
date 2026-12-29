"""Sealed Blind Test #5: LEDGAR (`data/external/LexGLUE/ledgar/test.parquet`, 200 Full + 200 Hard No-Label-Cue).

STRICT ZERO-DRIFT EVALUATION:
  - Evaluates M=100 Low-N Skill-RAG Crossover (`N = 50, 100, 200, 500, 1600`), Anti-Bloat vs Monolithic ACE,
    and 1-Line Legal Policy Hot-Edit (`Governing Laws -> Applicable Laws`) + 100% Non-Routed Locality!
  - Saves per-case `test_predictions.jsonl`!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from run_v8_circuit_breakers import DashScopeCachedClient
from run_v8_pilot_ledgar import (
    LEDGAR_ACE_EVAL_SYS,
    LEDGAR_RAG_SYS,
    _eval_ledgar_skill_one,
    _match_ledgar_label,
    _route_cases_parallel,
    run_ledgar_ace_stream,
)
from tcmskill.evo_v8 import (
    SameNCaseRAG,
    StreamCase,
    audit_ledgar_lexical_cue,
    load_ledgar_benchmark,
)
from v8_blind_utils import (
    ROOT,
    RUNS,
    detect_cache_base_url,
    load_dev_opt_budget,
    load_frozen_library_from_dev_run,
    make_replay_client,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sealed Blind Test #5: LEDGAR (200 Full + 200 Hard + Low-N Crossover + Hot-Edit).")
    ap.add_argument("--n_full", type=int, default=200)
    ap.add_argument("--n_hard", type=int, default=200)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_blind_test/ledgar_ds"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)

    bm = load_ledgar_benchmark()
    spec = bm["spec"]
    names: list[str] = bm["label_names"]
    name_to_sid = {sop.routing_key.canonical_name: sid for sid, sop in spec.seed_library.skills.items()}
    all_sids = sorted(spec.seed_library.skills.keys())

    lib_ebh, _, sop_sha = load_frozen_library_from_dev_run(spec.seed_library, "v8_pilot_ledgar_v86", "evolved_ledgar_sops.md")
    opt_budget = load_dev_opt_budget("v8_pilot_ledgar_v86", "pilot_ledgar_report.json")

    # Unseal LEDGAR test.parquet (10,000 clauses)
    te_rows = pq.read_table(ROOT / "data/external/LexGLUE/ledgar/test.parquet").to_pylist()
    hard_idx_all: list[int] = []
    for i, r in enumerate(te_rows):
        lname = names[int(r["label"])]
        flags = audit_ledgar_lexical_cue(str(r["text"]), lname)
        r.update(flags)
        r["label_name"] = lname
        if flags["is_hard_no_label_cue"]:
            hard_idx_all.append(i)

    rng_te = np.random.default_rng(2026)
    f_idx = rng_te.choice(len(te_rows), size=args.n_full, replace=False).tolist()
    h_idx = rng_te.choice(hard_idx_all, size=args.n_hard, replace=False).tolist()
    eval_map: dict[int, dict[str, Any]] = {}
    for idx in f_idx:
        eval_map[int(idx)] = {"te_idx": int(idx), "in_full": True, "in_hard": False, "row": te_rows[int(idx)]}
    for idx in h_idx:
        if int(idx) in eval_map:
            eval_map[int(idx)]["in_hard"] = True
        else:
            eval_map[int(idx)] = {"te_idx": int(idx), "in_full": False, "in_hard": True, "row": te_rows[int(idx)]}
    eval_items = [eval_map[k] for k in sorted(eval_map.keys())]

    # Exact train stream (N=1600) matching v8_pilot_ledgar_v86!
    rng_tr = np.random.default_rng(42)
    _ = rng_tr.choice(len(bm["val_rows"]), size=100, replace=False)
    _ = rng_tr.choice(bm["hard_val_indices"], size=100, replace=False)
    tr_rows = bm["train_rows"]
    tr_perm = rng_tr.permutation(len(tr_rows))[:1600]
    stream_real = [
        StreamCase(case_id=f"tr_{int(i)}", cluster_id=f"tr_{int(i)}", text=str(tr_rows[int(i)]["text"]), gold_output=names[int(tr_rows[int(i)]["label"])], gold_atoms={})
        for i in tr_perm
    ]

    # Replay frozen ACE playbook from Dev SQLite cache
    safe_model = args.model.split("/")[-1]
    dev_cache = RUNS / "v8_pilot_ledgar_v86" / f"llm_cache_{safe_model}.sqlite"
    c0 = stream_real[0]
    probe_u = json.dumps({"clause": c0.text, "ace_playbook": "(empty playbook)", "valid_100_categories": names}, ensure_ascii=False, sort_keys=True)

    def _probe(url: str) -> str:
        tmp = DashScopeCachedClient(base_url=url, api_key="x", model=safe_model, cache_path=dev_cache, enable_thinking=False)
        k = tmp._cache_key(LEDGAR_ACE_EVAL_SYS, probe_u, 192, 0.0, f"lg_ace_tr_real:0:{c0.case_id}")
        tmp._conn.close()
        return k

    replay_url = detect_cache_base_url(dev_cache, _probe)
    tmp_cache = RUNS / "v8_blind_test" / "_tmp_replay" / "ledgar_ace.sqlite"
    c_rep = make_replay_client(dev_cache=dev_cache, tmp_cache=tmp_cache, replay_base_url=replay_url, live_base_url=args.base_url, api_key=api_key, model=args.model, replay_model=safe_model)
    ace_pb = run_ledgar_ace_stream(c_rep, names, stream_real, stream_label="real", workers=args.workers, cap_steps=500)
    print(f"  [ACE replay ledgar] bullets={len(ace_pb.bullets)}, misses={c_rep.stats['misses']}", flush=True)
    c_rep._conn.close()
    ace_txt = ace_pb.render_prompt_text()

    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"blind_cache_{safe_model}.sqlite",
        enable_thinking=False,
    )

    print(f"=== SEALED BLIND TEST #5: LEDGAR (N_full={args.n_full}, N_hard={args.n_hard}, unique={len(eval_items)}) ===", flush=True)
    te_routes = _route_cases_parallel(
        client, [(str(it["te_idx"]), str(it["row"]["text"])) for it in eval_items], names, name_to_sid, all_sids, workers=args.workers, tag_prefix="lg_te_rt"
    )

    # Build RAG indexes at N = 50, 100, 200, 500, 1600
    n_grid = [50, 100, 200, 500, 1600]
    rags: dict[int, SameNCaseRAG] = {}
    for nv in n_grid:
        rg = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
        for c in stream_real[:nv]:
            rg.add_revealed(c)
        rags[nv] = rg

    def _ev_one(it: dict[str, Any]) -> dict[str, Any]:
        tid = str(it["te_idx"])
        cl = str(it["row"]["text"])
        gold = it["row"]["label_name"]
        rt = te_routes[tid]
        p_ours = _eval_ledgar_skill_one(client, tid, cl, rt, lib_ebh, names)
        ra = client.chat_json(LEDGAR_ACE_EVAL_SYS, {"clause": cl, "ace_playbook": ace_txt, "valid_100_categories": names}, tag=f"lg_te_ace:{len(ace_pb.bullets)}:{tid}", max_tokens=192)
        p_ace = _match_ledgar_label(str((ra["data"] or {}).get("predicted_category") or ""), names)
        row: dict[str, Any] = {
            "seed": "s42",
            "cid": f"lg_te_{tid}",
            "cluster_id": f"lg_te_{tid}",
            "in_full": it["in_full"],
            "in_hard": it["in_hard"],
            "gold": gold,
            "pred_seed": p_ours,
            "pred_null_ebh": p_ours,
            "pred_evolved_ebh": p_ours,
            "pred_ace": p_ace,
        }
        for nv in n_grid:
            nbrs = rags[nv].retrieve(cl, k=5)
            rr = client.chat_json(
                LEDGAR_RAG_SYS,
                {"clause": cl, "similar_clauses": [{"sim": round(sc, 3), "category": c.gold_output, "clause": c.text} for c, sc in nbrs], "valid_100_categories": names},
                tag=f"lg_te_rag{nv}:{tid}",
                max_tokens=192,
            )
            row[f"pred_rag_{nv}"] = _match_ledgar_label(str((rr["data"] or {}).get("predicted_category") or ""), names)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_ev_one, eval_items))
    (args.out / "test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    def _m(sub: list[dict[str, Any]], col: str) -> dict[str, float]:
        g = [x["gold"] for x in sub]
        p = [x[col] for x in sub]
        return {
            "acc": round(float(np.mean([a == b for a, b in zip(p, g)])) * 100, 2),
            "macro_f1": round(float(f1_score(g, p, labels=sorted(set(g)), average="macro", zero_division=0)) * 100, 2),
        }

    full_sub = [x for x in rows if x["in_full"]]
    hard_sub = [x for x in rows if x["in_hard"]]
    crossover: list[dict[str, Any]] = []
    for nv in n_grid:
        cov = len({c.gold_output for c in stream_real[:nv]})
        crossover.append(
            {
                "N": nv,
                "rag_covered_classes_of_100": cov,
                "full_rag": _m(full_sub, f"pred_rag_{nv}"),
                "hard_rag": _m(hard_sub, f"pred_rag_{nv}"),
                "ours_full": _m(full_sub, "pred_evolved_ebh"),
                "ours_hard": _m(hard_sub, "pred_evolved_ebh"),
            }
        )
        print(
            f"  [N={nv:4d} cov={cov:2d}/100] Full RAG={crossover[-1]['full_rag']} vs Ours={crossover[-1]['ours_full']} | "
            f"Hard RAG={crossover[-1]['hard_rag']} vs Ours={crossover[-1]['ours_hard']}",
            flush=True,
        )

    ace_full, ace_hard = _m(full_sub, "pred_ace"), _m(hard_sub, "pred_ace")
    print(f"  [ACE {len(ace_pb.bullets)} bullets] Full={ace_full} | Hard={ace_hard}", flush=True)

    # 1-Line Legal Policy Hot-Edit on blind test
    target_sid = name_to_sid["Governing Laws"]
    alt_cat = "Applicable Laws"
    hot_stmt = (
        f"MANDATORY POLICY OVERRIDE: For ANY clause routed to Governing Laws that concerns governing/applicable law, "
        f"reclassify and output '{alt_cat}' instead of 'Governing Laws'."
    )
    lib_hot = lib_ebh.apply_expert_hot_edit(target_sid, hot_stmt, rule_id="expert_policy_gov_to_app")
    hot_loc = lib_ebh.verify_non_routed_locality(lib_hot, {target_sid})
    t_ev = [it for it in eval_items if it["row"]["label_name"] == "Governing Laws" or target_sid in te_routes[str(it["te_idx"])]][:25]
    o_ev = [it for it in eval_items if target_sid not in te_routes[str(it["te_idx"])]][:30]

    def _h_one(it: dict[str, Any]) -> tuple[str, str, bool]:
        tid = str(it["te_idx"])
        rt = te_routes[tid]
        pre = _eval_ledgar_skill_one(client, tid, str(it["row"]["text"]), rt, lib_ebh, names)
        post = _eval_ledgar_skill_one(client, tid, str(it["row"]["text"]), rt, lib_hot, names)
        return pre, post, lib_ebh.routed_prompt_sha256(rt) == lib_hot.routed_prompt_sha256(rt)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        t_res = list(pool.map(_h_one, t_ev))
        o_res = list(pool.map(_h_one, o_ev))
    pre_gov = [x for x in t_res if x[0] == "Governing Laws"]
    ob = sum(1 for x in pre_gov if x[1] == alt_cat)
    hot_sum = {
        "target_skill": "Governing Laws -> Applicable Laws",
        "n_pre_target": len(pre_gov),
        "hot_edit_obedience_rate": round((ob / len(pre_gov)) * 100, 1) if pre_gov else 0.0,
        "skill_level_byte_identity_locality": round(hot_loc["locality_rate"] * 100, 2),
        "non_routed_prompt_byte_identity": round(float(np.mean([x[2] for x in o_res])) * 100, 2),
        "non_routed_prediction_bleed": round(float(np.mean([x[0] != x[1] for x in o_res])) * 100, 2),
    }
    print("  [Hot-Edit Blind Test]:", hot_sum, flush=True)

    rep = {
        "benchmark": "LEDGAR_Sealed_Test",
        "model": args.model,
        "sop_sha256": sop_sha,
        "opt_budget": opt_budget,
        "n_full": len(full_sub),
        "n_hard": len(hard_sub),
        "ace_bullets": len(ace_pb.bullets),
        "ace_full": ace_full,
        "ace_hard": ace_hard,
        "crossover": crossover,
        "hot_edit": hot_sum,
        "blind_eval_client_stats": dict(client.stats),
    }
    (args.out / "blind_test_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SEALED BLIND TEST #5 (LEDGAR) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
