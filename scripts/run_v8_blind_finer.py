"""Sealed Blind Test #4: FiNER-139 (`data/external/FiNER-139/test.jsonl`, Expanded N_test=1,200 Sentence-Disjoint Spans).

STRICT ZERO-DRIFT EVALUATION (carbon Constraint #3: N_test >= 1,000 to eliminate rare-tag Macro-F1 jitter!):
  - Verifies SHA-256 of locked `evolved_finer_sops.md` against `runs/v8_pre_unseal_manifest_sha256.json`.
  - Runs immutable Frozen-Key Top-10 Router ONCE per backbone; non-routed spans hit 100% Seed cache automatically!
  - Reports `Macro-F1`, `Micro-F1 / Acc`, and `Evolved-Routed Subset Acc`, saving `test_predictions.jsonl`!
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
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from run_v8_circuit_breakers import DashScopeCachedClient
from run_v8_pilot_finer import (
    FINER_ACE_EVAL_SYS,
    FINER_ACE_REFLECT_SYS,
    FINER_RAG_EVAL_SYS,
    _eval_finer_skill_one,
    _match_tag,
    _route_finer_parallel,
)
from tcmskill.evo_v8 import (
    DomainSpec,
    HtTRuleLibrary,
    MonolithicACEPlaybook,
    SameNCaseRAG,
    StreamCase,
    load_finer139_benchmark,
)
from tcmskill.evo_v8.benchmarks import _extract_finer_spans_from_jsonl
from v8_blind_utils import (
    ROOT,
    RUNS,
    detect_cache_base_url,
    load_dev_opt_budget,
    load_frozen_library_from_dev_run,
    make_replay_client,
)


def _replay_finer_ace_htt(
    dev_dir: Path,
    model: str,
    api_key: str,
    live_base_url: str,
    tags: list[str],
    stream_real: list[StreamCase],
) -> tuple[str, str, int, int]:
    safe_m = model.split("/")[-1]
    dev_cache = dev_dir / f"llm_cache_{safe_m}.sqlite"
    c0 = stream_real[0]
    probe_u = json.dumps({"marked_sentence": c0.text, "ace_playbook": "", "valid_139_tags": tags}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def _probe(url: str) -> str:
        tmp = DashScopeCachedClient(base_url=url, api_key="x", model=safe_m, cache_path=dev_cache, enable_thinking=False)
        k = tmp._cache_key(FINER_ACE_EVAL_SYS, probe_u, 128, 0.0, f"fn_ace_tr:0:{c0.case_id}")
        tmp._conn.close()
        return k

    replay_url = detect_cache_base_url(dev_cache, _probe)
    tmp_cache = RUNS / "v8_blind_test" / "_tmp_replay" / f"{dev_dir.name}_ace.sqlite"
    c_rep = make_replay_client(dev_cache=dev_cache, tmp_cache=tmp_cache, replay_base_url=replay_url, live_base_url=live_base_url, api_key=api_key, model=model, replay_model=safe_m)

    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.65)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    for step_idx, c in enumerate(stream_real[:400], 1):
        pb_txt = ace_pb.render_prompt_text()
        ra = c_rep.chat_json(FINER_ACE_EVAL_SYS, {"marked_sentence": c.text, "ace_playbook": pb_txt, "valid_139_tags": tags}, tag=f"fn_ace_tr:{len(ace_pb.bullets)}:{c.case_id}", max_tokens=128)
        pa = _match_tag(str((ra["data"] or {}).get("predicted_tag") or ""), tags)
        ok_a = pa == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pa, "sent": c.text})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = c_rep.chat_json(FINER_ACE_REFLECT_SYS, {"recent_mistakes": err_buf}, tag=f"fn_ace_ref:b{ace_b:03d}", max_tokens=256)
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("us_gaap_heuristics", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []
    print(f"    [ACE/HtT replay {dev_dir.name}] bullets={len(ace_pb.bullets)}, htt={len(htt_lib.accepted_rules())}, misses={c_rep.stats['misses']}", flush=True)
    c_rep._conn.close()
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"
    return ace_txt, htt_txt, len(ace_pb.bullets), len(htt_lib.accepted_rules())


def main() -> None:
    ap = argparse.ArgumentParser(description="Sealed Blind Test #4: FiNER-139 (Expanded N_test=1,200 spans).")
    ap.add_argument("--n_test", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--seeds", default="42,1024,2025")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_blind_test/finer139_ds"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)

    bm = load_finer139_benchmark(max_train_spans=12000, max_val_spans=200)
    spec: DomainSpec = bm["spec"]
    tags: list[str] = bm["tags"]
    tag_to_sid = {sop.routing_key.canonical_name: sid for sid, sop in spec.seed_library.skills.items()}
    all_sids = sorted(spec.seed_library.skills.keys())

    # Unseal FiNER-139 test.jsonl -> 1,200 sentence-disjoint numeric spans
    te_spans = _extract_finer_spans_from_jsonl(ROOT / "data/external/FiNER-139/test.jsonl", max_spans=12000)
    rng_te = np.random.default_rng(2026)
    test_cases: list[StreamCase] = []
    used_sent: set[str] = set()
    for idx in rng_te.permutation(len(te_spans)):
        sp = te_spans[int(idx)]
        if sp["sent_id"] in used_sent:
            continue
        used_sent.add(sp["sent_id"])
        test_cases.append(StreamCase(case_id=f"fte_{sp['span_id']}", cluster_id=sp["sent_id"], text=sp["marked_sentence"], gold_output=sp["tag"], gold_atoms={}))
        if len(test_cases) >= args.n_test:
            break

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    safe_model = args.model.split("/")[-1]
    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"blind_cache_{safe_model}.sqlite",
        enable_thinking=False,
    )

    print(f"=== SEALED BLIND TEST #4: FiNER-139 (model={args.model}, seeds={seeds}, N_test={len(test_cases)} spans) ===", flush=True)
    print("Step 1: Immutable Frozen-Key Top-10 US-GAAP Routing (run once per backbone)...", flush=True)
    te_routes = _route_finer_parallel(
        client, [(c.case_id, c.text) for c in test_cases], tags, tag_to_sid, all_sids, workers=args.workers, tag_prefix="fn_te_rt"
    )
    te_rec10 = float(np.mean([tag_to_sid[str(c.gold_output)] in te_routes[c.case_id] for c in test_cases]))
    print(f"  Frozen-Key Router Test Recall@10 = {te_rec10*100:.2f}%", flush=True)

    per_seed: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    tr_spans = bm["train_spans"]

    for sd in seeds:
        is_qwen = "qwen" in args.model.lower()
        dev_dir_name = "v8_p0_finer_qwen4" if is_qwen else ("v8_pilot_finer_v86" if sd == 42 else f"v8_pilot_finer_v86_s{sd}")
        print(f"\n--- Seed {sd} (frozen artifact: {dev_dir_name}) ---", flush=True)
        lib_ebh, rules_ebh, sop_sha = load_frozen_library_from_dev_run(spec.seed_library, dev_dir_name, "evolved_finer_sops.md")
        opt_budget = load_dev_opt_budget(dev_dir_name, "pilot_finer_report.json")

        # Rebuild exact train stream (N=1800) & Same-N Case-RAG
        rng_tr = np.random.default_rng(sd)
        stream_real: list[StreamCase] = []
        u_tr: set[str] = set()
        for idx in rng_tr.permutation(len(tr_spans)):
            sp = tr_spans[int(idx)]
            if sp["sent_id"] in u_tr:
                continue
            u_tr.add(sp["sent_id"])
            stream_real.append(StreamCase(case_id=f"ftr_{sp['span_id']}", cluster_id=sp["sent_id"], text=sp["marked_sentence"], gold_output=sp["tag"], gold_atoms={}))
            if len(stream_real) >= 1800:
                break

        rag_n = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
        for c in stream_real:
            rag_n.add_revealed(c)
        ace_txt, htt_txt, n_ace, n_htt = _replay_finer_ace_htt(RUNS / dev_dir_name, args.model, api_key, args.base_url, tags, stream_real)

        def _ev_one(c: StreamCase) -> dict[str, Any]:
            rt = te_routes[c.case_id]
            p_seed = _eval_finer_skill_one(client, c.case_id, c.text, rt, spec.seed_library, tags)
            p_ebh = _eval_finer_skill_one(client, c.case_id, c.text, rt, lib_ebh, tags)
            r_a = client.chat_json(FINER_ACE_EVAL_SYS, {"marked_sentence": c.text, "ace_playbook": ace_txt, "valid_139_tags": tags}, tag=f"fn_te_ace_s{sd}:{n_ace}:{c.case_id}", max_tokens=128)
            r_h = client.chat_json(FINER_ACE_EVAL_SYS, {"marked_sentence": c.text, "ace_playbook": htt_txt, "valid_139_tags": tags}, tag=f"fn_te_htt_s{sd}:{n_htt}:{c.case_id}", max_tokens=128)
            nbrs = rag_n.retrieve(c.text, k=5)
            r_r = client.chat_json(
                FINER_RAG_EVAL_SYS,
                {"marked_sentence": c.text, "similar_tagged_examples": [{"sim": round(sc, 3), "tag": x.gold_output, "sent": x.text} for x, sc in nbrs], "valid_139_tags": tags},
                tag=f"fn_te_rag1800_s{sd}:{c.case_id}",
                max_tokens=128,
            )
            return {
                "seed": f"s{sd}",
                "cid": c.case_id,
                "cluster_id": c.cluster_id,
                "routed": rt,
                "gold": str(c.gold_output),
                "pred_seed": p_seed,
                "pred_case_rag": _match_tag(str((r_r["data"] or {}).get("predicted_tag") or ""), tags),
                "pred_ace": _match_tag(str((r_a["data"] or {}).get("predicted_tag") or ""), tags),
                "pred_htt": _match_tag(str((r_h["data"] or {}).get("predicted_tag") or ""), tags),
                "pred_null_ebh": p_seed,
                "pred_evolved_ebh": p_ebh,
            }

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_ev_one, test_cases))
        all_rows.extend(rows)

        golds = [r["gold"] for r in rows]
        uniq_g = sorted(set(golds))
        evo_sids = sorted({r["skill_id"] for r in rules_ebh})
        evo_set = set(evo_sids)
        routed_sub = [r for r in rows if set(r["routed"]) & evo_set]

        arms: dict[str, dict[str, float]] = {}
        for arm in ("pred_seed", "pred_case_rag", "pred_ace", "pred_htt", "pred_null_ebh", "pred_evolved_ebh"):
            preds = [r[arm] for r in rows]
            acc = float(np.mean([a == b for a, b in zip(preds, golds)]))
            mf1 = float(f1_score(golds, preds, labels=uniq_g, average="macro", zero_division=0))
            sub_acc = float(np.mean([r[arm] == r["gold"] for r in routed_sub])) if routed_sub else 0.0
            arms[arm] = {
                "acc_micro_f1": round(acc * 100, 2),
                "macro_f1": round(mf1 * 100, 2),
                "evolved_routed_subset_acc": round(sub_acc * 100, 2),
            }
            print(
                f"  [s{sd}] {arm:18s}: Micro/Acc={arms[arm]['acc_micro_f1']:5.2f}% | Macro-F1={arms[arm]['macro_f1']:5.2f}% "
                + (f"| Evolved-Routed(n={len(routed_sub)})={arms[arm]['evolved_routed_subset_acc']:5.2f}%" if routed_sub else ""),
                flush=True,
            )

        per_seed[f"s{sd}"] = {
            "dev_source": dev_dir_name,
            "sop_sha256": sop_sha,
            "n_rules_ebh": len(rules_ebh),
            "n_evolved_routed_test": len(routed_sub),
            "n_unique_gold_tags": len(uniq_g),
            "ace_bullets": n_ace,
            "htt_rules": n_htt,
            "opt_budget": opt_budget,
            "arms": arms,
        }

    (args.out / "test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")

    mean_arms: dict[str, Any] = {}
    for arm in ("pred_seed", "pred_case_rag", "pred_ace", "pred_htt", "pred_null_ebh", "pred_evolved_ebh"):
        f1s = [per_seed[f"s{sd}"]["arms"][arm]["macro_f1"] for sd in seeds]
        accs = [per_seed[f"s{sd}"]["arms"][arm]["acc_micro_f1"] for sd in seeds]
        subs = [per_seed[f"s{sd}"]["arms"][arm]["evolved_routed_subset_acc"] for sd in seeds if per_seed[f"s{sd}"]["n_evolved_routed_test"] > 0]
        mean_arms[arm] = {
            "macro_f1_mean": round(float(np.mean(f1s)), 2),
            "macro_f1_sd": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 2),
            "acc_micro_f1_mean": round(float(np.mean(accs)), 2),
            "acc_micro_f1_sd": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 2),
            "evolved_routed_mean": round(float(np.mean(subs)), 2) if subs else 0.0,
        }

    report = {
        "benchmark": "FiNER_139_Sealed_Test",
        "model": args.model,
        "seeds": seeds,
        "n_test_spans": len(test_cases),
        "test_router_recall10": round(te_rec10 * 100, 2),
        "mean_arms": mean_arms,
        "per_seed": per_seed,
        "blind_eval_client_stats": dict(client.stats),
    }
    (args.out / "blind_test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SEALED BLIND TEST #4 (FiNER-139) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
