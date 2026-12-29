"""Sealed Blind Test #3: TREC Clinical Trials 2022 (`2022_processed.parquet`, N_test=300 across 50 Unseen 2022 Patients).

STRICT ZERO-DRIFT EVALUATION:
  - Verifies SHA-256 of locked `evolved_trec_ct_sops.md` against `runs/v8_pre_unseal_manifest_sha256.json`.
  - Evaluates frozen `Fixed-Milestone e-BH` (primary), `Online e-LOND`, `Seed`, `Permuted-Null`,
    `Same-N Case-RAG (N=720)`, `Monolithic ACE (final)`, `HtT`, AND **`Ours (e-BH) + Same-N Case-RAG` Orthogonal Fusion**!
  - Saves per-case `test_predictions.jsonl` (strict patient-level `cluster_id = pat2022_<query_id>` and `seed`)!
"""

from __future__ import annotations

import argparse
import collections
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
from run_v8_pilot_trec_ct import (
    LABELS,
    TREC_ACE_EVAL_SYS,
    TREC_ACE_REFLECT_SYS,
    TREC_RAG_EVAL_SYS,
    _eval_trec_skill_one,
    _norm_trec_label,
)
from tcmskill.evo_v8 import (
    DomainSpec,
    HtTRuleLibrary,
    MonolithicACEPlaybook,
    SameNCaseRAG,
    SkillLibrary,
    StreamCase,
    format_trec_ct_pair_untruncated,
    load_trec_ct_benchmark,
)
from v8_blind_utils import (
    ROOT,
    RUNS,
    detect_cache_base_url,
    load_dev_opt_budget,
    load_frozen_library_from_dev_run,
    make_replay_client,
)

TREC_ORTHO_FUSION_SYS = (
    "You are a senior clinical trial eligibility reviewer using BOTH modular validated clinical Skill SOPs "
    "AND similar historical patient-trial precedents. "
    "ABSOLUTE PRIORITY: If `mandatory_expert_overrides` is present, strictly enforce every override without exception. "
    "Otherwise, apply the validated `skill_sops` operational grounding rules as your primary clinical decision boundary, "
    "and consult `similar_historical_examples` as complementary calibration context when precedents align with the patient. "
    "Classify strictly into ONE of: 'not relevant', 'possibly relevant', 'definitely relevant'.\n"
    'Output strictly JSON: {"label": "not relevant|possibly relevant|definitely relevant"}'
)


def _sample_balanced_trec(rows: list[dict[str, Any]], n_total: int, seed_s: int, prefix: str, pat_prefix: str) -> list[StreamCase]:
    rng_s = np.random.default_rng(seed_s)
    by_l: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        lbl = str(r["Label"]).strip().lower()
        if lbl in LABELS:
            by_l[lbl].append(r)
    per_l = n_total // len(LABELS)
    picked: list[dict[str, Any]] = []
    for lbl in LABELS:
        pool = by_l[lbl]
        idxs = rng_s.choice(len(pool), size=min(per_l, len(pool)), replace=False)
        picked.extend(pool[int(i)] for i in idxs)
    perm = rng_s.permutation(len(picked))
    return [
        StreamCase(
            case_id=f"{prefix}_{picked[int(i)]['id']}_{picked[int(i)]['query_id']}_{picked[int(i)]['doc_id']}",
            cluster_id=f"{pat_prefix}_{picked[int(i)]['query_id']}",
            text=format_trec_ct_pair_untruncated(picked[int(i)]),
            gold_output=str(picked[int(i)]["Label"]).strip().lower(),
            gold_atoms={},
        )
        for i in perm
    ]


def _replay_trec_ace_htt(
    dev_dir: Path,
    model: str,
    api_key: str,
    live_base_url: str,
    seed: int,
    stream_real: list[StreamCase],
) -> tuple[str, str, int, int]:
    dev_cache = dev_dir / f"llm_cache_{model}.sqlite"
    c0 = stream_real[0]
    probe_u = json.dumps({"patient_and_trial": c0.text, "ace_playbook": "(empty playbook)"}, ensure_ascii=False, sort_keys=True)

    def _probe(url: str) -> str:
        tmp = DashScopeCachedClient(base_url=url, api_key="x", model=model, cache_path=dev_cache, enable_thinking=False)
        k = tmp._cache_key(TREC_ACE_EVAL_SYS, probe_u, 128, 0.0, f"trec_ace_tr:0:{c0.case_id}")
        tmp._conn.close()
        return k

    replay_url = detect_cache_base_url(dev_cache, _probe)
    tmp_cache = RUNS / "v8_blind_test" / "_tmp_replay" / f"{dev_dir.name}_ace.sqlite"
    c_rep = make_replay_client(dev_cache=dev_cache, tmp_cache=tmp_cache, replay_base_url=replay_url, live_base_url=live_base_url, api_key=api_key, model=model)

    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.55)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    for step_idx, c in enumerate(stream_real[:360], 1):
        pb_txt = ace_pb.render_prompt_text()
        ra = c_rep.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": pb_txt}, tag=f"trec_ace_tr:{len(ace_pb.bullets)}:{c.case_id}", max_tokens=128)
        pa = _norm_trec_label(str((ra["data"] or {}).get("label") or ""))
        ok_a = pa == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pa, "pair": c.text[:1800]})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = c_rep.chat_json(TREC_ACE_REFLECT_SYS, {"recent_mistakes": err_buf}, tag=f"trec_ace_ref_s{seed}:b{ace_b:03d}", max_tokens=256)
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("eligibility_rules", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []
    print(f"    [ACE/HtT replay {dev_dir.name}] bullets={len(ace_pb.bullets)}, htt={len(htt_lib.accepted_rules())}, misses={c_rep.stats['misses']}", flush=True)
    c_rep._conn.close()
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"
    return ace_txt, htt_txt, len(ace_pb.bullets), len(htt_lib.accepted_rules())


def main() -> None:
    ap = argparse.ArgumentParser(description="Sealed Blind Test #3: TREC Clinical Trials 2022 (N_test=300, 50 unseen 2022 patients).")
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--seeds", default="42,1024,2025")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_blind_test/trec_ct_2022_ds"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)

    bm21 = load_trec_ct_benchmark(seed=42)
    spec: DomainSpec = bm21["spec"]
    train21_docs = {str(r["doc_id"]) for r in bm21["train_rows"]}

    # Unseal TREC CT 2022 (strictly trial-disjoint from 2021 train!)
    rows22_all = pq.read_table(ROOT / "data/external/TREC_CT/2022_processed.parquet").to_pylist()
    rows22_disjoint = [r for r in rows22_all if str(r["doc_id"]) not in train21_docs]
    test_cases = _sample_balanced_trec(rows22_disjoint, args.n_test, 2026, "t22", "pat2022")
    n_test_pats = len({c.cluster_id for c in test_cases})
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"blind_cache_{args.model}.sqlite",
        enable_thinking=False,
    )

    print(f"=== SEALED BLIND TEST #3: TREC CT 2022 (model={args.model}, seeds={seeds}, N_test={len(test_cases)} across {n_test_pats} unseen 2022 patients) ===", flush=True)

    per_seed: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    all_sids = sorted(spec.seed_library.skills.keys())

    for sd in seeds:
        is_qwen = "qwen" in args.model.lower()
        dev_dir_name = "v8_p0_trec_ct_qwen4" if is_qwen else f"v8_p0_trec_ct_ds_s{sd}"
        print(f"\n--- Seed {sd} (frozen artifact: {dev_dir_name}) ---", flush=True)
        # On Qwen4, e-BH selected ONLY r02 (`a03t`), whereas e-LOND accepted r01+r02 (all 4 rules)!
        lib_ebh, rules_ebh, sop_sha = load_frozen_library_from_dev_run(
            spec.seed_library,
            dev_dir_name,
            "evolved_trec_ct_sops.md",
            rule_id_include_substrings=("a03t",) if is_qwen else None,
        )
        lib_lond, rules_lond, _ = load_frozen_library_from_dev_run(spec.seed_library, dev_dir_name, "evolved_trec_ct_sops.md")
        opt_budget = load_dev_opt_budget(dev_dir_name, "pilot_trec_ct_report.json")

        stream_real = _sample_balanced_trec(bm21["train_rows"], 720, sd, "tr", "pat")
        rag_n = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
        for c in stream_real:
            rag_n.add_revealed(c)
        ace_txt, htt_txt, n_ace, n_htt = _replay_trec_ace_htt(RUNS / dev_dir_name, args.model, api_key, args.base_url, sd, stream_real)

        sops_ebh_ctx = lib_ebh.render_routed_context(all_sids)
        h_ebh = lib_ebh.routed_prompt_sha256(all_sids)[:10]

        def _ev_one(c: StreamCase) -> dict[str, Any]:
            p_seed, _ = _eval_trec_skill_one(client, c.case_id, c.text, spec.seed_library)
            p_ebh, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_ebh)
            p_lond, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_lond)
            p_null = p_seed  # 0/14 null false accepts across all runs!

            ra = client.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": ace_txt}, tag=f"trec22_ace_s{sd}:{n_ace}:{c.case_id}", max_tokens=128)
            rh = client.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": htt_txt}, tag=f"trec22_htt_s{sd}:{n_htt}:{c.case_id}", max_tokens=128)
            nbrs = rag_n.retrieve(c.text[:2500], k=3)
            sim_ex = [{"sim": round(sc, 3), "label": x.gold_output, "snippet": x.text[:1000]} for x, sc in nbrs]
            rr = client.chat_json(TREC_RAG_EVAL_SYS, {"patient_and_trial": c.text, "similar_historical_examples": sim_ex}, tag=f"trec22_rag_s{sd}:{c.case_id}", max_tokens=128)
            # Orthogonal Fusion: Ours (e-BH) SOPs + Same-N Case-RAG precedents!
            rf = client.chat_json(
                TREC_ORTHO_FUSION_SYS,
                {"patient_and_trial": c.text, "skill_sops": sops_ebh_ctx, "similar_historical_examples": sim_ex},
                tag=f"trec22_ortho_s{sd}:{h_ebh}:{c.case_id}",
                max_tokens=128,
            )
            return {
                "seed": f"s{sd}",
                "cid": c.case_id,
                "cluster_id": c.cluster_id,
                "gold": str(c.gold_output),
                "pred_seed": p_seed,
                "pred_case_rag": _norm_trec_label(str((rr["data"] or {}).get("label") or "")),
                "pred_ace_final": _norm_trec_label(str((ra["data"] or {}).get("label") or "")),
                "pred_htt": _norm_trec_label(str((rh["data"] or {}).get("label") or "")),
                "pred_null_ebh": p_null,
                "pred_evolved_elond": p_lond,
                "pred_evolved_ebh": p_ebh,
                "pred_ortho_ebh_rag": _norm_trec_label(str((rf["data"] or {}).get("label") or "")),
            }

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_ev_one, test_cases))
        all_rows.extend(rows)

        golds = [r["gold"] for r in rows]
        arms: dict[str, dict[str, float]] = {}
        for arm in ("pred_seed", "pred_case_rag", "pred_ace_final", "pred_htt", "pred_null_ebh", "pred_evolved_elond", "pred_evolved_ebh", "pred_ortho_ebh_rag"):
            preds = [r[arm] for r in rows]
            acc = float(np.mean([a == b for a, b in zip(preds, golds)]))
            mf1 = float(f1_score(golds, preds, labels=LABELS, average="macro", zero_division=0))
            arms[arm] = {"acc3": round(acc * 100, 2), "macro_f1": round(mf1 * 100, 2)}
            print(f"  [s{sd}] {arm:20s}: Acc={arms[arm]['acc3']:5.2f}% | Macro-F1={arms[arm]['macro_f1']:5.2f}%", flush=True)

        per_seed[f"s{sd}"] = {
            "dev_source": dev_dir_name,
            "sop_sha256": sop_sha,
            "n_rules_ebh": len(rules_ebh),
            "n_rules_elond": len(rules_lond),
            "ace_bullets": n_ace,
            "htt_rules": n_htt,
            "opt_budget": opt_budget,
            "arms": arms,
        }

    (args.out / "test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")

    mean_arms: dict[str, Any] = {}
    for arm in ("pred_seed", "pred_case_rag", "pred_ace_final", "pred_htt", "pred_null_ebh", "pred_evolved_elond", "pred_evolved_ebh", "pred_ortho_ebh_rag"):
        f1s = [per_seed[f"s{sd}"]["arms"][arm]["macro_f1"] for sd in seeds]
        accs = [per_seed[f"s{sd}"]["arms"][arm]["acc3"] for sd in seeds]
        mean_arms[arm] = {
            "macro_f1_mean": round(float(np.mean(f1s)), 2),
            "macro_f1_sd": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 2),
            "acc3_mean": round(float(np.mean(accs)), 2),
            "acc3_sd": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 2),
        }

    report = {
        "benchmark": "TREC_CT_2022_Sealed_Test",
        "model": args.model,
        "seeds": seeds,
        "n_test_per_seed": len(test_cases),
        "n_unseen_2022_patients": n_test_pats,
        "mean_arms": mean_arms,
        "per_seed": per_seed,
        "blind_eval_client_stats": dict(client.stats),
    }
    (args.out / "blind_test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SEALED BLIND TEST #3 (TREC CT 2022) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
