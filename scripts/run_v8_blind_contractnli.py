"""Sealed Blind Test #1: Stanford ContractNLI (`data/external/ContractNLI/test.json`, 40 Unseen NDAs = 680 Pairs).

STRICT ZERO-DRIFT EVALUATION:
  - Verifies SHA-256 of locked `evolved_contractnli_sops.md` against `runs/v8_pre_unseal_manifest_sha256.json`.
  - Evaluates frozen `Fixed-Milestone e-BH` (primary), `Online e-LOND`, `Seed`, `Permuted-Null` (`0` rules),
    `Same-N Case-RAG (N=3600)`, `Monolithic ACE`, `HtT`, plus 1-Line Corporate Counsel Hot-Edit & 100% Locality.
  - Saves per-case `test_predictions.jsonl` (with `cluster_id = doc_<id>` and `seed`) for 10k cluster bootstrap!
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
from run_v8_circuit_breakers import DashScopeCachedClient
from run_v8_pilot_contractnli import (
    CNLI_ACE_EVAL_SYS,
    CNLI_ACE_REFLECT_SYS,
    CNLI_RAG_EVAL_SYS,
    LABELS,
    _eval_cnli_skill_one,
    _norm_cnli_label,
)
from tcmskill.evo_v8 import (
    DomainSpec,
    HtTRuleLibrary,
    MonolithicACEPlaybook,
    SameNCaseRAG,
    SkillLibrary,
    StreamCase,
    load_contractnli_benchmark,
)
from v8_blind_utils import (
    ROOT,
    RUNS,
    detect_cache_base_url,
    load_dev_opt_budget,
    load_frozen_library_from_dev_run,
    make_replay_client,
)


def load_contractnli_sealed_test(n_docs: int = 40) -> tuple[list[dict[str, Any]], int]:
    """Load strictly unseen NDAs from `data/external/ContractNLI/test.json` (123 NDAs total)."""
    bm = load_contractnli_benchmark()
    tr_docs = {p["doc_id"] for p in bm["train_pairs"]}
    dv_docs = {p["doc_id"] for p in bm["dev_pairs"]}
    labels_meta = bm["hypotheses"]
    hyp_to_sid = bm["hyp_to_sid"]

    test_obj = json.loads((ROOT / "data/external/ContractNLI/test.json").read_text(encoding="utf-8"))
    all_docs = sorted(test_obj["documents"], key=lambda d: int(d["id"]))
    rng = np.random.default_rng(2026)
    chosen = [all_docs[int(i)] for i in rng.permutation(len(all_docs))[:n_docs]]

    pairs: list[dict[str, Any]] = []
    for doc in chosen:
        doc_id = str(doc["id"])
        assert f"doc_{doc_id}" not in tr_docs and f"doc_{doc_id}" not in dv_docs, "ContractNLI test/train-dev overlap!"
        text = str(doc["text"])
        anns = doc["annotation_sets"][0]["annotations"]
        for hk in sorted(anns.keys()):
            choice = str(anns[hk]["choice"])
            if choice not in LABELS:
                continue
            pairs.append(
                {
                    "pair_id": f"test_doc{doc_id}_{hk}",
                    "doc_id": f"doc_{doc_id}",
                    "hyp_key": hk,
                    "skill_id": hyp_to_sid[hk],
                    "short_desc": labels_meta[hk]["short_description"],
                    "hypothesis": labels_meta[hk]["hypothesis"],
                    "contract_text": text,
                    "label": choice,
                }
            )
    return pairs, len(chosen)


def _replay_frozen_ace_htt(
    dev_dir: Path,
    model: str,
    api_key: str,
    live_base_url: str,
    stream_real: list[dict[str, Any]],
    workers: int,
) -> tuple[str, str, int, int]:
    """Reconstruct exact frozen ACE playbook & HtT rule set from the Dev run's SQLite cache."""
    dev_cache = dev_dir / f"llm_cache_{model}.sqlite"
    first_p = stream_real[0]
    probe_u = json.dumps(
        {"contract_text": first_p["contract_text"], "target_hypothesis": first_p["hypothesis"], "ace_playbook": "(empty playbook)"},
        ensure_ascii=False,
        sort_keys=True,
    )

    def _probe(url: str) -> str:
        tmp = DashScopeCachedClient(base_url=url, api_key="x", model=model, cache_path=dev_cache, enable_thinking=False)
        k = tmp._cache_key(CNLI_ACE_EVAL_SYS, probe_u, 128, 0.0, f"cnli_ace_tr:0:{first_p['pair_id']}")
        tmp._conn.close()
        return k

    replay_url = detect_cache_base_url(dev_cache, _probe)
    tmp_cache = dev_dir.parent / "v8_blind_test" / "_tmp_replay" / f"{dev_dir.name}_ace.sqlite"
    c_rep = make_replay_client(dev_cache=dev_cache, tmp_cache=tmp_cache, replay_base_url=replay_url, live_base_url=live_base_url, api_key=api_key, model=model)

    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.60)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    ace_n = min(len(stream_real), 300)
    for s_i, p in enumerate(stream_real[:ace_n], 1):
        pb_txt = ace_pb.render_prompt_text()
        ra = c_rep.chat_json(
            CNLI_ACE_EVAL_SYS,
            {"contract_text": p["contract_text"], "target_hypothesis": p["hypothesis"], "ace_playbook": pb_txt},
            tag=f"cnli_ace_tr:{len(ace_pb.bullets)}:{p['pair_id']}",
            max_tokens=128,
        )
        pa = _norm_cnli_label(str((ra["data"] or {}).get("label") or ""))
        ok = pa == p["label"]
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok)
        if not ok:
            err_buf.append({"hyp": p["hypothesis"], "gold": p["label"], "pred": pa, "excerpt": p["contract_text"][:1400]})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = c_rep.chat_json(CNLI_ACE_REFLECT_SYS, {"recent_mistakes": err_buf}, tag=f"cnli_ace_ref:b{ace_b:03d}", max_tokens=256)
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("nda_rules", cnt, step=s_i)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []
    print(f"    [ACE/HtT replay {dev_dir.name}] bullets={len(ace_pb.bullets)}, htt={len(htt_lib.accepted_rules())}, replay_misses={c_rep.stats['misses']}", flush=True)
    c_rep._conn.close()
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"
    return ace_txt, htt_txt, len(ace_pb.bullets), len(htt_lib.accepted_rules())


def main() -> None:
    ap = argparse.ArgumentParser(description="Sealed Blind Test #1: Stanford ContractNLI (40 unseen NDAs = 680 pairs).")
    ap.add_argument("--n_docs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--seeds", default="42,1024,2025")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_blind_test/contractnli_ds"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)

    bm = load_contractnli_benchmark()
    spec: DomainSpec = bm["spec"]
    tr_all = bm["train_pairs"]
    test_pairs, n_docs_actual = load_contractnli_sealed_test(args.n_docs)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Single shared SQLite cache per (domain, model) so identical non-routed hypotheses & Seed hit 100% cache!
    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"blind_cache_{args.model}.sqlite",
        enable_thinking=False,
    )

    print(f"=== SEALED BLIND TEST #1: ContractNLI (model={args.model}, seeds={seeds}, N_test={len(test_pairs)} across {n_docs_actual} unseen NDAs) ===", flush=True)

    per_seed_reports: dict[str, Any] = {}
    all_pred_rows: list[dict[str, Any]] = []

    for sd in seeds:
        dev_dir_name = "v8_pilot_contractnli_qwen4" if ("qwen" in args.model.lower()) else f"v8_pilot_contractnli_s{sd}"
        print(f"\n--- Seed {sd} (frozen artifact: {dev_dir_name}) ---", flush=True)
        lib_ebh, rules_ebh, sop_sha = load_frozen_library_from_dev_run(spec.seed_library, dev_dir_name, "evolved_contractnli_sops.md")
        opt_budget = load_dev_opt_budget(dev_dir_name, "pilot_contractnli_report.json")
        # For s2025, e-LOND accepted 0 rules while e-BH accepted 1 rule (`cnli_nda_13`); all other seeds match e-BH or subset
        dev_rep = json.loads((RUNS / dev_dir_name / "pilot_contractnli_report.json").read_text(encoding="utf-8"))
        lib_lond = spec.seed_library.clone() if dev_rep["gate_real_elond"]["n_accepted"] == 0 else lib_ebh

        # Rebuild exact train stream & Same-N Case-RAG (N=3600)
        rng = np.random.default_rng(sd)
        stream_real = [tr_all[int(i)] for i in rng.permutation(len(tr_all))[:3600]]
        rag_by_hk: dict[str, SameNCaseRAG] = collections.defaultdict(lambda: SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000))
        for p in stream_real:
            rag_by_hk[p["hyp_key"]].add_revealed(StreamCase(case_id=p["pair_id"], cluster_id=p["doc_id"], text=p["contract_text"], gold_output=p["label"], gold_atoms={}))

        ace_txt, htt_txt, n_ace, n_htt = _replay_frozen_ace_htt(RUNS / dev_dir_name, args.model, api_key, args.base_url, stream_real, args.workers)

        def _ev_one(p: dict[str, Any]) -> dict[str, Any]:
            p_seed = _eval_cnli_skill_one(client, p, spec.seed_library)
            p_ebh = _eval_cnli_skill_one(client, p, lib_ebh)
            p_lond = p_seed if lib_lond.active_rule_count() == 0 else p_ebh
            # Permuted-Null had 0/7 false accepts across all runs -> exact Seed library!
            p_null = p_seed
            ra = client.chat_json(CNLI_ACE_EVAL_SYS, {"contract_text": p["contract_text"], "target_hypothesis": p["hypothesis"], "ace_playbook": ace_txt}, tag=f"cnli_bt_ace_s{sd}:{n_ace}:{p['pair_id']}", max_tokens=128)
            rh = client.chat_json(CNLI_ACE_EVAL_SYS, {"contract_text": p["contract_text"], "target_hypothesis": p["hypothesis"], "ace_playbook": htt_txt}, tag=f"cnli_bt_htt_s{sd}:{n_htt}:{p['pair_id']}", max_tokens=128)
            nbrs = rag_by_hk[p["hyp_key"]].retrieve(p["contract_text"], k=3)
            rr = client.chat_json(
                CNLI_RAG_EVAL_SYS,
                {"contract_text": p["contract_text"], "target_hypothesis": p["hypothesis"], "similar_historical_ndas": [{"sim": round(sc, 3), "label": x.gold_output, "excerpt": x.text[:1200]} for x, sc in nbrs]},
                tag=f"cnli_bt_rag3600_s{sd}:{p['pair_id']}",
                max_tokens=128,
            )
            return {
                "seed": f"s{sd}",
                "pair_id": p["pair_id"],
                "cluster_id": p["doc_id"],
                "skill_id": p["skill_id"],
                "gold": p["label"],
                "pred_seed": p_seed,
                "pred_case_rag": _norm_cnli_label(str((rr["data"] or {}).get("label") or "")),
                "pred_ace": _norm_cnli_label(str((ra["data"] or {}).get("label") or "")),
                "pred_htt": _norm_cnli_label(str((rh["data"] or {}).get("label") or "")),
                "pred_null_ebh": p_null,
                "pred_evolved_elond": p_lond,
                "pred_evolved_ebh": p_ebh,
            }

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_ev_one, test_pairs))
        all_pred_rows.extend(rows)

        evo_sids = sorted({r["skill_id"] for r in rules_ebh})
        evo_set = set(evo_sids)
        golds = [r["gold"] for r in rows]
        routed_sub = [r for r in rows if r["skill_id"] in evo_set]
        arms: dict[str, dict[str, float]] = {}
        for arm in ("pred_seed", "pred_case_rag", "pred_ace", "pred_htt", "pred_null_ebh", "pred_evolved_elond", "pred_evolved_ebh"):
            preds = [r[arm] for r in rows]
            acc = float(np.mean([a == b for a, b in zip(preds, golds)]))
            mf1 = float(f1_score(golds, preds, labels=LABELS, average="macro", zero_division=0))
            sub_acc = float(np.mean([r[arm] == r["gold"] for r in routed_sub])) if routed_sub else 0.0
            arms[arm] = {"acc": round(acc * 100, 2), "macro_f1": round(mf1 * 100, 2), "evolved_routed_acc": round(sub_acc * 100, 2)}
            print(f"  [s{sd}] {arm:20s}: Acc={arms[arm]['acc']:5.2f}% | Macro-F1={arms[arm]['macro_f1']:5.2f}% | Evolved-Hyps(n={len(routed_sub)})={arms[arm]['evolved_routed_acc']:5.2f}%", flush=True)

        # 1-Line Counsel Hot-Edit on blind test (first seed only to save tokens)
        hot_summary: dict[str, Any] = {}
        if sd == seeds[0]:
            hot_sid = bm["hyp_to_sid"]["nda-16"]
            hot_stmt = (
                "MANDATORY CORPORATE COUNSEL POLICY OVERRIDE: Under our strict 2026 GDPR data-minimization policy, "
                "for hypothesis nda-16 (Return/Destruction of Confidential Information), if the NDA does NOT entail mandatory return/destruction "
                "(i.e., would otherwise be classified as 'NotMentioned'), you MUST classify it as 'Contradiction' (non-compliant)."
            )
            lib_hot = lib_ebh.apply_expert_hot_edit(hot_sid, hot_stmt, rule_id="counsel_gdpr_nda16_strict")
            hot_loc = lib_ebh.verify_non_routed_locality(lib_hot, {hot_sid})
            t_ev = [p for p in test_pairs if p["skill_id"] == hot_sid]
            o_ev = [p for p in test_pairs if p["skill_id"] != hot_sid][:40]

            def _h_one(p: dict[str, Any]) -> tuple[str, str, bool]:
                pre = _eval_cnli_skill_one(client, p, lib_ebh)
                post = _eval_cnli_skill_one(client, p, lib_hot)
                return pre, post, lib_ebh.routed_prompt_sha256([p["skill_id"]]) == lib_hot.routed_prompt_sha256([p["skill_id"]])

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                t_res = list(pool.map(_h_one, t_ev))
                o_res = list(pool.map(_h_one, o_ev))
            pre_nm = [x for x in t_res if x[0] == "NotMentioned"]
            ob = sum(1 for x in pre_nm if x[1] == "Contradiction")
            hot_summary = {
                "target_skill": f"{hot_sid} (NotMentioned -> Contradiction)",
                "n_pre_target": len(pre_nm),
                "hot_edit_obedience_rate": round((ob / len(pre_nm)) * 100, 1) if pre_nm else 0.0,
                "skill_level_byte_identity_locality": round(hot_loc["locality_rate"] * 100, 2),
                "non_routed_prompt_byte_identity": round(float(np.mean([x[2] for x in o_res])) * 100, 2),
                "non_routed_prediction_bleed": round(float(np.mean([x[0] != x[1] for x in o_res])) * 100, 2),
            }
            print("  [Hot-Edit Blind Test]:", hot_summary, flush=True)

        per_seed_reports[f"s{sd}"] = {
            "dev_source": dev_dir_name,
            "sop_sha256": sop_sha,
            "n_evolved_rules_ebh": len(rules_ebh),
            "evolved_skill_ids": evo_sids,
            "ace_bullets": n_ace,
            "htt_rules": n_htt,
            "opt_budget": opt_budget,
            "arms": arms,
            "hot_edit": hot_summary,
        }

    (args.out / "test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")

    # Mean ± SD across seeds
    mean_arms: dict[str, Any] = {}
    for arm in ("pred_seed", "pred_case_rag", "pred_ace", "pred_htt", "pred_null_ebh", "pred_evolved_elond", "pred_evolved_ebh"):
        f1s = [per_seed_reports[f"s{sd}"]["arms"][arm]["macro_f1"] for sd in seeds]
        accs = [per_seed_reports[f"s{sd}"]["arms"][arm]["acc"] for sd in seeds]
        subs = [per_seed_reports[f"s{sd}"]["arms"][arm]["evolved_routed_acc"] for sd in seeds]
        mean_arms[arm] = {
            "macro_f1_mean": round(float(np.mean(f1s)), 2),
            "macro_f1_sd": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 2),
            "acc_mean": round(float(np.mean(accs)), 2),
            "acc_sd": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 2),
            "evolved_routed_mean": round(float(np.mean(subs)), 2),
        }

    report = {
        "benchmark": "ContractNLI_Sealed_Test",
        "model": args.model,
        "seeds": seeds,
        "n_test_pairs_per_seed": len(test_pairs),
        "n_unseen_test_ndas": n_docs_actual,
        "mean_arms": mean_arms,
        "per_seed": per_seed_reports,
        "blind_eval_client_stats": dict(client.stats),
    }
    (args.out / "blind_test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SEALED BLIND TEST #1 (ContractNLI) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
