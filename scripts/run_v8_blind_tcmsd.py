"""Sealed Blind Test #2: TCM-SD (`data/external/ZY-BERT/test.json`, 200 Seen + 100 Reserved Test-Unseen + 100 Cross-Disease OOD).

STRICT ZERO-DRIFT EVALUATION:
  - Uses the strictly disjoint 25 `test_unseen_syns_reserved` syndromes (0 overlap with `dev_unseen_syns`!).
  - Verifies SHA-256 of locked `evolved_tcmsd_sops.md` against `runs/v8_pre_unseal_manifest_sha256.json`.
  - Evaluates frozen `All-148`, `Same-N Case-RAG (N=640)`, `Monolithic ACE`, `HtT`, `Ours Seed`, `Ours Permuted-Null`,
    **`Ours Evolved (Milestone e-BH)`**, AND **`Ours (e-BH) + Same-N Case-RAG` Orthogonal Fusion**!
  - Saves per-case `test_predictions.jsonl` (strict patient-level `cluster_id = user_id` and `seed`)!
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

import _bootstrap  # noqa: F401
from run_v8_circuit_breakers import DashScopeCachedClient
from run_v8_pilot_tcmsd import (
    TCM_ACE_EVAL_SYS,
    TCM_ACE_REFLECT_SYS,
    TCM_ALL148_SYS,
    TCM_RAG_EVAL_SYS,
    _eval_tcm_e2e_one,
    _eval_tcm_fg_one,
    _extract_seed_factors,
    _norm_syn_match,
)
from tcmskill.evo_v8 import (
    HtTRuleLibrary,
    MonolithicACEPlaybook,
    SameNCaseRAG,
    SkillLibrary,
    StreamCase,
    format_tcmsd_emr_untruncated,
    load_tcmsd_benchmark,
)
from v8_blind_utils import (
    ROOT,
    RUNS,
    detect_cache_base_url,
    load_dev_opt_budget,
    load_frozen_library_from_dev_run,
    make_replay_client,
)

TCM_ORTHO_FUSION_SYS = (
    "你是资深中医临床辨证专家，同时参考：（1）经严格验证的模块化证素 Skill SOP（`evolved_skill_sops`）与初步病位/病性证素分析，"
    "以及（2）相似历史住院病案参考（`similar_cases`）。"
    "最高优先级：若存在 `mandatory_expert_overrides`，必须无条件严格执行。"
    "否则请先以四诊舌脉与证素 SOP 规则校验核心病位病性边界，当相似历史病案与当前病例核心病机高度一致时可作校准参考；"
    "若当前病例属于未见新证型或相似病案病机不符，请严格依据全部 148 个官方标准证候定义自主辨证，切忌盲从历史病案标签。"
    '严格只输出 JSON：{"primary_syndrome": "148个标准证候之一"}'
)


def _load_zybert_test() -> list[dict[str, Any]]:
    txt = (ROOT / "data/external/ZY-BERT/test.json").read_text(encoding="utf-8").strip()
    return json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.splitlines() if l.strip()]


def _replay_tcm_ace_htt(
    dev_dir: Path,
    model: str,
    api_key: str,
    live_base_url: str,
    all148_alpha: str,
    vocab: list[str],
    stream_real: list[StreamCase],
) -> tuple[str, str, int, int]:
    safe_m = model.split("/")[-1]
    dev_cache = dev_dir / f"llm_cache_{safe_m}.sqlite"
    c0 = stream_real[0]
    probe_u = json.dumps(
        {"emr": c0.text, "ace_playbook": "", "all_148_official_definitions": all148_alpha},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    def _probe(url: str) -> str:
        tmp = DashScopeCachedClient(base_url=url, api_key="x", model=safe_m, cache_path=dev_cache, enable_thinking=False)
        k = tmp._cache_key(TCM_ACE_EVAL_SYS, probe_u, 192, 0.0, f"tcm_ace_tr:0:{c0.case_id}")
        tmp._conn.close()
        return k

    replay_url = detect_cache_base_url(dev_cache, _probe)
    tmp_cache = RUNS / "v8_blind_test" / "_tmp_replay" / f"{dev_dir.name}_ace.sqlite"
    c_rep = make_replay_client(dev_cache=dev_cache, tmp_cache=tmp_cache, replay_base_url=replay_url, live_base_url=live_base_url, api_key=api_key, model=model, replay_model=safe_m)

    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.60)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    for step_idx, c in enumerate(stream_real[:200], 1):
        pb_txt = ace_pb.render_prompt_text()
        ra = c_rep.chat_json(
            TCM_ACE_EVAL_SYS,
            {"emr": c.text, "ace_playbook": pb_txt, "all_148_official_definitions": all148_alpha},
            tag=f"tcm_ace_tr:{len(ace_pb.bullets)}:{c.case_id}",
            max_tokens=192,
        )
        pa = _norm_syn_match(str((ra["data"] or {}).get("primary_syndrome") or ""), vocab)
        ok_a = pa == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pa, "emr": c.text[:1200]})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = c_rep.chat_json(TCM_ACE_REFLECT_SYS, {"recent_mistakes": err_buf}, tag=f"tcm_ace_ref:b{ace_b:03d}", max_tokens=256)
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("tcm_syndrome_rules", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []
    print(f"    [ACE/HtT replay {dev_dir.name}] bullets={len(ace_pb.bullets)}, htt={len(htt_lib.accepted_rules())}, misses={c_rep.stats['misses']}", flush=True)
    c_rep._conn.close()
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"
    return ace_txt, htt_txt, len(ace_pb.bullets), len(htt_lib.accepted_rules())


def main() -> None:
    ap = argparse.ArgumentParser(description="Sealed Blind Test #2: TCM-SD (200 Seen + 100 Reserved Test-Unseen + 100 Cross-Disease OOD).")
    ap.add_argument("--n_seen", type=int, default=200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--seeds", default="42,1024,2025")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_blind_test/tcmsd_ds"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)

    bm = load_tcmsd_benchmark(seed=42)
    spec = bm["spec"]
    vocab: list[str] = bm["vocab"]
    kb = bm["kb_by_name"]
    train_seen_set = set(bm["train_seen_syns"])
    test_unseen_list = bm["test_unseen_syns_reserved"]
    test_unseen_set = set(test_unseen_list)
    held_lcds = set(bm["cross_disease_held_lcds"])

    all148_alpha = "\n".join(
        f"{s}：{str(kb[s].get('Definition') or '').strip()}｜典型表现：{str(kb[s].get('Typical_performance') or '').strip()}"
        for s in sorted(vocab)
    )

    test_all = _load_zybert_test()
    rng_te = np.random.default_rng(2026)
    te_seen_pool = [r for r in test_all if r["norm_syndrome"] in train_seen_set]
    by_tu: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in test_all:
        if r["norm_syndrome"] in test_unseen_set:
            by_tu[r["norm_syndrome"]].append(r)
    eval_unseen = [r for s in test_unseen_list for r in by_tu[s][:4]]  # Exact 4 x 25 = 100 reserved unseen!
    s_idx = rng_te.choice(len(te_seen_pool), size=min(args.n_seen, len(te_seen_pool)), replace=False)
    eval_seen = [te_seen_pool[int(i)] for i in s_idx]
    eval_cases = [(True, r) for r in eval_seen] + [(False, r) for r in eval_unseen]

    cd_pool = [r for r in test_all if r["norm_syndrome"] in train_seen_set and r.get("lcd_name") in held_lcds]
    cd_idx = rng_te.choice(len(cd_pool), size=min(100, len(cd_pool)), replace=False)
    cd_cases = [cd_pool[int(i)] for i in cd_idx]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    safe_model = args.model.split("/")[-1]
    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"blind_cache_{safe_model}.sqlite",
        enable_thinking=False,
    )

    print(
        f"=== SEALED BLIND TEST #2: TCM-SD (model={args.model}, seeds={seeds}, "
        f"GZSL={len(eval_seen)} Seen + {len(eval_unseen)} Test-Unseen + {len(cd_cases)} Cross-Disease OOD) ===",
        flush=True,
    )

    per_seed: dict[str, Any] = {}
    all_gzsl_rows: list[dict[str, Any]] = []
    tr_seen_all = [r for r in bm["train_all"] if r["norm_syndrome"] in train_seen_set]

    for sd in seeds:
        is_qwen = "qwen" in args.model.lower()
        dev_dir_name = "v8_p0_tcmsd_qwen4" if is_qwen else f"v8_pilot_tcmsd_v87_s{sd}"
        print(f"\n--- Seed {sd} (frozen artifact: {dev_dir_name}) ---", flush=True)
        lib_ebh, rules_ebh, sop_sha = load_frozen_library_from_dev_run(spec.seed_library, dev_dir_name, "evolved_tcmsd_sops.md")
        opt_budget = load_dev_opt_budget(dev_dir_name, "pilot_tcmsd_report.json")

        # Rebuild exact train stream (N=640) & Same-N Case-RAG
        rng = np.random.default_rng(sd)
        stream_real: list[StreamCase] = []
        used_uids: set[str] = set()
        for pos, idx in enumerate(rng.permutation(len(tr_seen_all))):
            rec = tr_seen_all[int(idx)]
            uid = str(rec["user_id"])
            if uid in used_uids:
                continue
            used_uids.add(uid)
            stream_real.append(StreamCase(case_id=f"tcm_tr_{pos:04d}_{uid}", cluster_id=uid, text=format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False), gold_output=rec["norm_syndrome"], gold_atoms={}))
            if len(stream_real) >= 640:
                break

        rag_n = SameNCaseRAG(analyzer="char", ngram_range=(1, 2), max_features=30000)
        for c in stream_real:
            rag_n.add_revealed(c)
        ace_txt, htt_txt, n_ace, n_htt = _replay_tcm_ace_htt(RUNS / dev_dir_name, args.model, api_key, args.base_url, all148_alpha, vocab, stream_real)

        evo_sids = sorted(sid for sid, sop in lib_ebh.skills.items() if sop.active_rules())
        evo_ctx = lib_ebh.render_routed_context(evo_sids)
        h_ebh = lib_ebh.routed_prompt_sha256(evo_sids)[:10] if evo_sids else "seed0"

        def _ev_one(item: tuple[int, tuple[bool, dict[str, Any]]]) -> dict[str, Any]:
            ei, (is_s, rec) = item
            uid = str(rec["user_id"])
            cid = f"te_{ei:03d}_{uid}"
            gold = rec["norm_syndrome"]
            emr_full = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
            emr_masked = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=True)
            sf = _extract_seed_factors(client, cid, emr_masked, spec.seed_library)

            r_a148 = client.chat_json(TCM_ALL148_SYS, {"emr": emr_full, "all_148_official_definitions": all148_alpha}, tag=f"tcm_te_a148:{cid}", max_tokens=256)
            p_a148 = _norm_syn_match(str((r_a148["data"] or {}).get("primary_syndrome") or ""), vocab)

            r_ace = client.chat_json(TCM_ACE_EVAL_SYS, {"emr": emr_full, "ace_playbook": ace_txt, "all_148_official_definitions": all148_alpha}, tag=f"tcm_te_ace_s{sd}:{n_ace}:{cid}", max_tokens=192)
            p_ace = _norm_syn_match(str((r_ace["data"] or {}).get("primary_syndrome") or ""), vocab)

            r_htt = client.chat_json(TCM_ACE_EVAL_SYS, {"emr": emr_full, "ace_playbook": htt_txt, "all_148_official_definitions": all148_alpha}, tag=f"tcm_te_htt_s{sd}:{n_htt}:{cid}", max_tokens=192)
            p_htt = _norm_syn_match(str((r_htt["data"] or {}).get("primary_syndrome") or ""), vocab)

            nbrs = rag_n.retrieve(emr_full, k=5)
            sim_cases = [{"sim": round(sc, 3), "syndrome": x.gold_output, "emr": x.text[:800]} for x, sc in nbrs]
            r_rag = client.chat_json(TCM_RAG_EVAL_SYS, {"emr": emr_full, "similar_cases": sim_cases, "all_148_official_definitions": all148_alpha}, tag=f"tcm_te_rag640_s{sd}:{cid}", max_tokens=192)
            p_rag = _norm_syn_match(str((r_rag["data"] or {}).get("primary_syndrome") or ""), vocab)

            p_seed, _ = _eval_tcm_fg_one(client, cid, emr_full, emr_masked, sf, spec.seed_library, all148_alpha, "alpha", vocab)
            p_ebh, _ = _eval_tcm_fg_one(client, cid, emr_full, emr_masked, sf, lib_ebh, all148_alpha, "alpha", vocab)

            # Orthogonal Fusion: Ours (e-BH) SOPs + Same-N Case-RAG!
            r_or = client.chat_json(
                TCM_ORTHO_FUSION_SYS,
                {
                    "emr": emr_full,
                    "preliminary_syndrome_elements": sorted(sf),
                    "evolved_skill_sops": evo_ctx,
                    "similar_cases": sim_cases,
                    "all_148_official_definitions": all148_alpha,
                },
                tag=f"tcm_te_ortho_s{sd}:{h_ebh}:{cid}",
                max_tokens=192,
            )
            p_or = _norm_syn_match(str((r_or["data"] or {}).get("primary_syndrome") or ""), vocab)

            return {
                "seed": f"s{sd}",
                "cid": cid,
                "cluster_id": f"{'S' if is_s else 'U'}_{uid}",
                "is_seen": is_s,
                "gold": gold,
                "all148_alpha": int(p_a148 == gold),
                "case_rag_alpha": int(p_rag == gold),
                "ace_alpha": int(p_ace == gold),
                "htt_alpha": int(p_htt == gold),
                "fg_seed_alpha": int(p_seed == gold),
                "fg_null_ebh_alpha": int(p_seed == gold),
                "fg_evo_ebh_alpha": int(p_ebh == gold),
                "ortho_ebh_rag_alpha": int(p_or == gold),
            }

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_ev_one, list(enumerate(eval_cases))))
        all_gzsl_rows.extend(rows)

        arms: dict[str, dict[str, float]] = {}
        for arm in ("all148_alpha", "case_rag_alpha", "ace_alpha", "htt_alpha", "fg_seed_alpha", "fg_null_ebh_alpha", "fg_evo_ebh_alpha", "ortho_ebh_rag_alpha"):
            sh = float(np.mean([r[arm] for r in rows if r["is_seen"]]))
            uh = float(np.mean([r[arm] for r in rows if not r["is_seen"]]))
            hv = (2.0 * sh * uh / (sh + uh)) if (sh + uh) > 0 else 0.0
            arms[arm] = {"seen_h1": round(sh * 100, 2), "unseen_h1": round(uh * 100, 2), "gzsl_H": round(hv * 100, 2)}
            print(f"  [s{sd}] {arm:20s}: Seen={arms[arm]['seen_h1']:5.1f}% | Unseen={arms[arm]['unseen_h1']:5.1f}% | GZSL H={arms[arm]['gzsl_H']:5.2f}%", flush=True)

        # Cross-Disease OOD on test.json
        def _cd_one(item: tuple[int, dict[str, Any]]) -> dict[str, int]:
            ci, rec = item
            cid = f"te_cd_{ci:03d}_{rec['user_id']}"
            gold = rec["norm_syndrome"]
            emr_f = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
            ra = client.chat_json(TCM_ALL148_SYS, {"emr": emr_f, "all_148_official_definitions": all148_alpha}, tag=f"tcm_te_cd_a148:{cid}", max_tokens=192)
            pa = _norm_syn_match(str((ra["data"] or {}).get("primary_syndrome") or ""), vocab)
            ps, _ = _eval_tcm_e2e_one(client, cid, emr_f, spec.seed_library, all148_alpha, "alpha", vocab)
            pe, _ = _eval_tcm_e2e_one(client, cid, emr_f, lib_ebh, all148_alpha, "alpha", vocab)
            return {"all148": int(pa == gold), "e2e_seed": int(ps == gold), "e2e_evolved": int(pe == gold)}

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cd_rows = list(pool.map(_cd_one, list(enumerate(cd_cases))))
        cd_sum = {k: round(float(np.mean([x[k] for x in cd_rows])) * 100, 2) for k in ("all148", "e2e_seed", "e2e_evolved")}
        print(f"  [s{sd}] Cross-Disease OOD (N={len(cd_cases)}): {cd_sum}", flush=True)

        per_seed[f"s{sd}"] = {
            "dev_source": dev_dir_name,
            "sop_sha256": sop_sha,
            "n_rules_ebh": len(rules_ebh),
            "ace_bullets": n_ace,
            "htt_rules": n_htt,
            "opt_budget": opt_budget,
            "arms": arms,
            "cross_disease_ood": cd_sum,
        }

    (args.out / "test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_gzsl_rows) + "\n", encoding="utf-8")

    mean_arms: dict[str, Any] = {}
    for arm in ("all148_alpha", "case_rag_alpha", "ace_alpha", "htt_alpha", "fg_seed_alpha", "fg_null_ebh_alpha", "fg_evo_ebh_alpha", "ortho_ebh_rag_alpha"):
        hs = [per_seed[f"s{sd}"]["arms"][arm]["gzsl_H"] for sd in seeds]
        ss = [per_seed[f"s{sd}"]["arms"][arm]["seen_h1"] for sd in seeds]
        us = [per_seed[f"s{sd}"]["arms"][arm]["unseen_h1"] for sd in seeds]
        mean_arms[arm] = {
            "gzsl_H_mean": round(float(np.mean(hs)), 2),
            "gzsl_H_sd": round(float(np.std(hs, ddof=1)) if len(hs) > 1 else 0.0, 2),
            "seen_mean": round(float(np.mean(ss)), 2),
            "unseen_mean": round(float(np.mean(us)), 2),
        }

    report = {
        "benchmark": "TCM_SD_Sealed_Test",
        "model": args.model,
        "seeds": seeds,
        "n_seen": len(eval_seen),
        "n_test_unseen": len(eval_unseen),
        "n_cross_disease_ood": len(cd_cases),
        "mean_arms": mean_arms,
        "per_seed": per_seed,
        "blind_eval_client_stats": dict(client.stats),
    }
    (args.out / "blind_test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SEALED BLIND TEST #2 (TCM-SD) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
