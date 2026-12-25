"""v4.9 P2 Post-Hoc Verbosity-Tax Diagnostic on Locked Gancao-EMR 1,000-Case Canonical Test.

Evaluates the ALREADY-FROZEN `build_concise_rule_card_prompt` template (discovered strictly on
Tier-1 val in Q5, ZERO test-set tuning!) on the exact locked 1,000-case Gancao-EMR canonical blind
test split (`llm_test_ids`, exact same 2 routed RSME cards + NNLS weights/mode as `archskill_v4`
and `S_stats_only_cards`), pre-reveal `seal()`-ed, PLUS independent cross-family `kimi-k3.2-flash`
Rationale Judge + doctor-FE/char-length/item-count OLS control!

PROTOCOL INTEGRITY NOTE:
  `archskill_v4` (42.90 / 46.26 / 61.48) remains the primary pre-registered locked blind-test
  headline result. This arm (`archskill_v4_concise_posthoc`) is explicitly reported as a post-hoc
  verbosity-tax diagnostic alongside `S_stats_only_cards` and `A1_direct_ridge_llm`.

Outputs saved to `runs/scaling_v4/v4_9_polish/p2_concise_1k.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_s2_final as s2
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import ArchSkillV4Stream, V4Config, compile_v4_router
from rskill.data import HerbNormalizer, apply_saved_splits, assert_split_isolation, load_gancao_emr
from rskill.metrics import LLMRationaleJudge
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, clean, digest, messages, normalize_reader, read, score, seal
from run_v4_final_blind_test import OUT as BLIND_DIR, S3_CARDS_DIR, V4_CARDS_DIR, _PoolJudgeAdapter, _doctor_sign_flip_p, _paired_vs
from run_v4_tier2_q5_zerorouter_ablation import build_concise_rule_card_prompt

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_9_polish" / "p2_concise_1k"
BLIND_REB_DIR = ROOT / "runs" / "scaling_v4" / "v4_7_rebuttal" / "blind_test_1k"
KEYS = ("nc_f1@15", "f1@15", "p@5")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--judge_model", default="workbuddy-ai/kimi-k3.2-flash")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # 1. Load exact canonical Gancao-EMR train (18K) & locked stratified test (1,000)
    cases, golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    assert_split_isolation(splits)

    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    iso_tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    tr_rows = [
        {"case_id": r["case_id"], "text_key": r["text_key"], "doctor_id": r["doctor_id"], "split": "train", "text": r["text"], "herbs": tuple(norm.normalize_list(r["herbs"]))}
        for r in iso_tr_ord
    ]
    test_cases = sorted(splits["test"], key=lambda c: (c.doctor_id, c.case_id))
    test_blind = [{"case_id": c.case_id, "text_key": c.text_key, "doctor_id": c.doctor_id, "split": "test", "text": c.text} for c in test_cases]
    by_doc: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(test_blind):
        by_doc[r["doctor_id"]].append(idx)
    rng = random.Random(42)
    llm_test_indices: list[int] = []
    for doc in sorted(by_doc):
        idxs = list(by_doc[doc])
        rng.shuffle(idxs)
        llm_test_indices.extend(sorted(idxs[:100]))
    llm_test_indices.sort()
    llm_test_blind = [test_blind[i] for i in llm_test_indices]
    llm_test_ids = [r["case_id"] for r in llm_test_blind]

    v4_sealed_rows = engine.read_jsonl(BLIND_DIR / "archskill_v4_predictions.jsonl")
    assert [r["case_id"] for r in v4_sealed_rows] == llm_test_ids
    print("[P2] Verified exact alignment with locked 1,000 Gancao canonical blind test cases.", flush=True)

    # 2. Rebuild exact 451 PolicyV2 cards & RSME router
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for s_idx, tgt in enumerate((500, 2000, 6000, 18000)):
        if s_idx == 3:
            stream.advance_to(tr_rows, tgt - 512, replay_counterfactual=False, flush=False)
            stream.advance_to(tr_rows, tgt, replay_counterfactual=True, flush=True)
        else:
            stream.advance_to(tr_rows, tgt, replay_counterfactual=False, flush=True)

    cards_map: dict[tuple[int, int], dict] = {}
    for cdir in (S3_CARDS_DIR, V4_CARDS_DIR):
        if cdir.is_dir():
            for p in sorted(cdir.glob("*.json")):
                parts = p.stem.split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    obj = read(p).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        cards_map[(int(parts[0]), int(parts[1]))] = obj
    active_cards = []
    for idx, c in enumerate(stream.state.cards):
        card = dict(cards_map[(int(c.uid), int(c.refreshed))])
        card["card_id"] = f"U{int(c.uid):04d}"
        card["cluster"] = idx
        active_cards.append(card)

    node_1k = stream.node_cache.build([r["text"] for r in llm_test_blind])
    router_v4 = compile_v4_router(node_1k, stream.state.cards, v4_cfg)
    out_v4_1k = router_v4.route(node_1k.q)

    prompts_concise: list[str] = []
    for i, r in enumerate(llm_test_blind):
        c1, c2 = int(out_v4_1k["indices"][i, 0]), int(out_v4_1k["indices"][i, 1])
        sel = [active_cards[c1], active_cards[c2]]
        wts = [float(out_v4_1k["norm_weights"][i, 0]), float(out_v4_1k["norm_weights"][i, 1])]
        mode = str(out_v4_1k["modes"][i])
        prompts_concise.append(build_concise_rule_card_prompt(clean(r["text"]), sel, wts, mode))

    mean_chars = round(float(np.mean([len(p) for p in prompts_concise])), 1)
    print(f"[P2] Concise-Rule 1K mean prompt chars: {mean_chars}", flush=True)

    # 3. Execute frozen `archskill_v4_concise_posthoc` with pre-reveal atomic seal()
    arm_name = "archskill_v4_concise_posthoc"
    pred_p = OUT_DIR / f"{arm_name}_predictions.jsonl"
    seal_p = OUT_DIR / f"{arm_name}_sealed.json"
    ds_usage = {}
    if pred_p.exists() and seal_p.exists() and read(seal_p)["sha256"] == engine.sha256_file(pred_p):
        print(f"[P2] Reusing sealed {arm_name}", flush=True)
        concise_map = {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
    else:
        ds_client, ds_traffic = engine.make_workbuddy_client(OUT_DIR / "p2_concise_ds.sqlite", workers=args.workers, max_tokens=2048)
        ds_pool = RequestPool(ds_client, ds_traffic, args.workers, {"task": "v4_9_p2_concise_1k_posthoc"}, OUT_DIR / "p2_ds_req.jsonl")
        try:
            jobs = [
                (r, ds_pool.submit(f"p2_{arm_name}", [arm_name, r["case_id"], digest(p)], messages(_READER_SYSTEM_PROMPT, p), lambda d: normalize_reader(d, norm), (1024, 2048)))
                for r, p in zip(llm_test_blind, prompts_concise)
            ]
            rows = [{"case_id": r["case_id"], "doctor_id": r["doctor_id"], "method": arm_name, **fut.result()} for r, fut in jobs]
            rec = seal(pred_p, rows, llm_test_ids)
            rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
            engine.atomic_write_json(seal_p, rec)
            print(f"[SEALED] {arm_name}: {len(rows)} cases (sha={rec['sha256'][:12]})", flush=True)
            concise_map = {r["case_id"]: r for r in rows}
        finally:
            ds_usage = ds_pool.snapshot()
            ds_pool.close()

    # Load all 6 existing arms + new concise arm
    all_pred_maps = {
        "zero_shot_llm": {r["case_id"]: r for r in engine.read_jsonl(BLIND_DIR / "zero_shot_llm_predictions.jsonl")},
        "case_rag_5": {r["case_id"]: r for r in engine.read_jsonl(BLIND_DIR / "case_rag_5_predictions.jsonl")},
        "archskill_v2": {r["case_id"]: r for r in engine.read_jsonl(BLIND_DIR / "archskill_v2_predictions.jsonl")},
        "archskill_v4": {r["case_id"]: r for r in v4_sealed_rows},
        "S_stats_only_cards": {r["case_id"]: r for r in engine.read_jsonl(BLIND_REB_DIR / "S_stats_only_cards_predictions.jsonl")},
        "A1_direct_ridge_llm": {r["case_id"]: r for r in engine.read_jsonl(BLIND_REB_DIR / "A1_direct_ridge_llm_predictions.jsonl")},
        arm_name: concise_map,
    }
    all_arm_names = ("zero_shot_llm", "case_rag_5", "archskill_v2", "archskill_v4", "A1_direct_ridge_llm", "S_stats_only_cards", arm_name)

    core40 = s2.core_herbs(tr_rows, threshold=0.40)
    llm_rows = []
    for r in llm_test_blind:
        cid = r["case_id"]
        g_herbs = golds[cid].herbs
        item = {"case_id": cid, "doc": r["doctor_id"]}
        for a in all_arm_names:
            item[a] = score(all_pred_maps[a][cid]["herbs"], g_herbs, core40)
        llm_rows.append(item)

    rx_means = {a: {m: round(float(np.mean([r[a][i] for r in llm_rows]) * 100.0), 4) for i, m in enumerate(KEYS)} for a in all_arm_names}
    rx_paired = {
        "concise_vs_full_v4": _paired_vs(llm_rows, arm_name, "archskill_v4"),
        "concise_vs_stats_only": _paired_vs(llm_rows, arm_name, "S_stats_only_cards"),
        "concise_vs_a1_ridge": _paired_vs(llm_rows, arm_name, "A1_direct_ridge_llm"),
        "concise_vs_case_rag_5": _paired_vs(llm_rows, arm_name, "case_rag_5"),
        "concise_vs_v2": _paired_vs(llm_rows, arm_name, "archskill_v2"),
    }
    docs_sorted = sorted({r["doc"] for r in llm_rows})
    doc_sf = {}
    for ref_arm, tag in (("archskill_v4", "concise_vs_full_v4"), ("S_stats_only_cards", "concise_vs_stats_only"), ("A1_direct_ridge_llm", "concise_vs_a1_ridge")):
        by_d = {d: _paired_vs([r for r in llm_rows if r["doc"] == d], arm_name, ref_arm) for d in docs_sorted}
        doc_sf[tag] = {
            k: {"wins": sum(1 for d in docs_sorted if by_d[d][k]["delta"] > 0), "p_exact": _doctor_sign_flip_p([by_d[d][k]["delta"] for d in docs_sorted])}
            for k in KEYS
        }
    print("[P2 RX 1K MEANS]", json.dumps(rx_means, ensure_ascii=False), flush=True)

    # 4. Independent Cross-Family Rationale Judge (`kimi-k3.2-flash`) on `archskill_v4_concise_posthoc`
    judge_out_p = OUT_DIR / "judge_concise_1k.json"
    j_usage = {}
    if judge_out_p.exists():
        scored_c = read(judge_out_p)
        print("[P2] Reusing cached Kimi judge for concise_1k", flush=True)
    else:
        j_client, j_traffic = engine.make_workbuddy_client(OUT_DIR / "judge_concise_kimi.sqlite", workers=args.workers, max_tokens=384)
        j_client.model = args.judge_model
        j_pool = RequestPool(j_client, j_traffic, args.workers, {"task": "v4_9_p2_concise_1k_judge", "judge_model": args.judge_model}, OUT_DIR / "judge_kimi_req.jsonl")
        try:
            jm = LLMRationaleJudge(_PoolJudgeAdapter(j_pool, args.judge_model), task_prefix=f"bt1k_{arm_name}")
            jobs = [(cid, fld) for cid in llm_test_ids for fld in ("syndrome", "treatment")]

            def _one(job):
                cid, fld = job
                p_list = [clean(t) for t in concise_map[cid][fld]]
                g_raw = golds[cid].syndrome if fld == "syndrome" else golds[cid].treatment
                g_list = [clean(t) for t in g_raw]
                return cid, fld, jm.judge(cid, fld, p_list, g_list)

            scored_c = {arm_name: {cid: {} for cid in llm_test_ids}}
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for cid, fld, r_j in ex.map(_one, jobs):
                    if not r_j["ok"]:
                        raise ValueError(f"Judge failed: {cid}/{fld}")
                    scored_c[arm_name][cid][fld] = r_j
            engine.atomic_write_json(judge_out_p, scored_c)
        finally:
            j_usage = j_pool.snapshot()
            j_pool.close()

    all_judge = {**read(BLIND_DIR / "judge_blind_1k.json"), **read(BLIND_REB_DIR / "judge_blind_1k_new_arms.json"), **scored_c}
    doctors_map = {r["case_id"]: r["doctor_id"] for r in llm_test_blind}
    j_means = {}
    for a in all_arm_names:
        j_means[a] = {}
        for fld in ("syndrome", "treatment"):
            j_means[a][fld] = {
                "score": round(float(np.mean([all_judge[a][cid][fld]["score"] * 100.0 for cid in llm_test_ids])), 2),
                "equiv": round(float(np.mean([all_judge[a][cid][fld]["equivalent"] * 100.0 for cid in llm_test_ids])), 2),
            }

    j_paired = {}
    for ctrl in ("archskill_v4", "S_stats_only_cards", "A1_direct_ridge_llm", "case_rag_5"):
        cmp = {}
        for fld in ("syndrome", "treatment"):
            def _recs(ak: str):
                return [
                    {
                        "cid": cid,
                        "doc": doctors_map[cid],
                        "chars": sum(len(str(x)) for x in all_pred_maps[ak][cid][fld]),
                        "items": len(all_pred_maps[ak][cid][fld]),
                        "score": float(all_judge[ak][cid][fld]["score"]) * 100.0,
                        "equiv": float(all_judge[ak][cid][fld]["equivalent"]) * 100.0,
                    }
                    for cid in llm_test_ids
                ]
            ra, rb = _recs(arm_name), _recs(ctrl)
            cmp[fld] = {}
            for m in ("score", "equiv"):
                xa = np.array([r[m] for r in ra], dtype=float)
                xb = np.array([r[m] for r in rb], dtype=float)
                cmp[fld][m] = {
                    "raw": s2.paired_bootstrap(xa, xb, 5000, 42),
                    "ols": s2.ols_length_controlled(ra, rb, m, 3000, 42),
                }
        for kind in ("raw", "ols"):
            rps = [cmp[f][m][kind] for f in ("syndrome", "treatment") for m in ("score", "equiv")]
            for rp, ph in zip(rps, s2.holm_adjust([v["p"] for v in rps])):
                rp["p_holm"] = ph
        j_paired[f"concise_vs_{ctrl}"] = cmp

    # Count schema retries for concise arm
    req_p = OUT_DIR / "p2_ds_req.jsonl"
    retries_concise = sum(1 for line in req_p.read_text(encoding="utf-8").splitlines() if line.strip() and not json.loads(line).get("ok", True)) if req_p.exists() else 0

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n": len(llm_test_ids),
        "protocol_note": "Post-hoc verbosity-tax diagnostic arm using frozen Concise-Rule template from Tier-1 val (Q5); primary pre-registered headline remains archskill_v4.",
        "concise_prompt_chars_mean": mean_chars,
        "concise_schema_retries": retries_concise,
        "rx_means": rx_means,
        "rx_paired": rx_paired,
        "doctor_sign_flip": doc_sf,
        "judge_means": j_means,
        "judge_paired": j_paired,
        "usage": {"deepseek": ds_usage, "kimi_judge": j_usage},
    }
    engine.atomic_write_json(OUT_DIR.parent / "p2_concise_1k.json", summary)

    lines = [
        "# v4.9 P2 Post-Hoc Verbosity-Tax Diagnostic: `Concise-Rule` on Locked Gancao-EMR 1,000-Case Canonical Test",
        "",
        f"> Frozen `Concise-Rule` template (from Tier-1 `val` Q5, zero test tuning), exact same 2 RSME cards & NNLS weights/mode, mean prompt `{mean_chars}` chars, schema retries `{retries_concise}/1000` (`{retries_concise/10:.1f}%`). Primary pre-registered headline remains `archskill_v4`. Elapsed: {summary['elapsed_sec']}s.",
        "",
        "| Arm (Locked Test `n=1,000`) | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) | Unseen Syndrome Score (Equiv%) | Unseen Treatment Score (Equiv%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in all_arm_names:
        rm, jm = rx_means[a], j_means[a]
        b = "**" if a in ("archskill_v4", arm_name) else ""
        lines.append(
            f"| {b}`{a}`{b} | {b}{rm['nc_f1@15']:.2f}{b} | {b}{rm['f1@15']:.2f}{b} | {b}{rm['p@5']:.2f}{b} | "
            f"{jm['syndrome']['score']:.2f} ({jm['syndrome']['equiv']:.1f}%) | {jm['treatment']['score']:.2f} ({jm['treatment']['equiv']:.1f}%) |"
        )
    lines.append("")
    for tag, label in (
        ("concise_vs_full_v4", "`Concise-Rule (post-hoc)` − `ArchSkill v4 (Full Prose)` (Verbosity-Tax Recovery)"),
        ("concise_vs_stats_only", "`Concise-Rule (post-hoc)` − `S_stats_only_cards` (Concise Prose Effect)"),
        ("concise_vs_a1_ridge", "`Concise-Rule (post-hoc)` − `A1_direct_ridge_llm`"),
    ):
        p = rx_paired[tag]
        lines.append(
            f"- **{label}**: "
            f"`NC {p['nc_f1@15']['delta']:+.2f}pp (p_holm={p['nc_f1@15']['bootstrap']['p_holm']:.4f})` | "
            f"`F1 {p['f1@15']['delta']:+.2f}pp (p_holm={p['f1@15']['bootstrap']['p_holm']:.4f})` | "
            f"`P@5 {p['p@5']['delta']:+.2f}pp (p_holm={p['p@5']['bootstrap']['p_holm']:.4f})`"
        )
    for ctrl in ("archskill_v4", "S_stats_only_cards", "A1_direct_ridge_llm", "case_rag_5"):
        jp = j_paired[f"concise_vs_{ctrl}"]
        lines.append(
            f"- **Kimi Judge (`Concise − {ctrl}`)**: "
            f"Syn Raw `{jp['syndrome']['score']['raw']['mean']:+.2f}pp (p_holm={jp['syndrome']['score']['raw']['p_holm']:.4f})` / OLS `{jp['syndrome']['score']['ols']['mean']:+.2f}pp (p_holm={jp['syndrome']['score']['ols']['p_holm']:.4f})` | "
            f"Trt Raw `{jp['treatment']['score']['raw']['mean']:+.2f}pp (p_holm={jp['treatment']['score']['raw']['p_holm']:.4f})` / OLS `{jp['treatment']['score']['ols']['mean']:+.2f}pp (p_holm={jp['treatment']['score']['ols']['p_holm']:.4f})`"
        )
    md = "\n".join(lines) + "\n"
    (OUT_DIR.parent / "p2_concise_1k.md").write_text(md, encoding="utf-8")
    print(f"\n[P2 DONE] Report -> {OUT_DIR.parent / 'p2_concise_1k.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
