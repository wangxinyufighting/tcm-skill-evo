"""Batch 2b Targeted LLM Rebuttal Experiment III.1: Locked Gancao-EMR Canonical Test (n=1,000)
Post-Hoc Case-Free Baselines (`A1: Direct Ridge -> LLM` & `Stats-Only Card Prompt`) + Cross-Family Judge.

Evaluates on the EXACT locked stratified 1,000-case canonical blind test split (`llm_test_ids` from
`runs/scaling_v4/v4_3_canonical_blind_test/`, zero hyperparameter tuning, strictly pre-reveal `seal()`
+ SHA-256 verification before reading test gold labels):
  1. `A1_direct_ridge_llm` : Full-vocab Direct Supervised TF-IDF Ridge (X->Y_c+y_bar & X->dZ)
                             top-30 herb stats + active lexical feature weights -> DeepSeek-V4.1-Flash
                             (ZERO Markdown card prose).
  2. `S_stats_only_cards`  : EXACT SAME 2 cards (c1, c2), NNLS weights (p1, p2) & mode routed by
                             ArchSkill v4 (CDM-SP+OSP), stripped of ALL Markdown clinical prose
                             (title, routing summary, indications, differential boundaries, abduced
                             syndrome/treatment, rationale, conditional modifications, traps & growth
                             ledger ALL REMOVED — ONLY herb empirical frequencies!).
                             Cleanly isolates the independent contribution of Markdown prose rules
                             (`archskill_v4 - S_stats_only_cards`) on all 1,000 canonical test cases!
  3. Independent Cross-Family Rationale Judge (`workbuddy-ai/kimi-k3.2-flash`) on all 1,000 cases
     for BOTH new arms against unseen physician Syndrome & Treatment ground truths, plus doctor-FE
     + char-length + item-count OLS length-controlled audit (`s2.ols_length_controlled`), reusing
     the already-sealed `archskill_v4`, `archskill_v2`, `case_rag_5`, `zero_shot_llm` predictions
     and `judge_blind_1k.json`!

Outputs saved to `runs/scaling_v4/v4_7_rebuttal/blind_test_1k_rebuttal.{json,md}`.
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
from typing import Any, Mapping, Sequence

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
from run_v4_factorial_ablation import OUTPUT_SCHEMA
from run_v4_final_blind_test import OUT as BLIND_DIR, S3_CARDS_DIR, V4_CARDS_DIR, _PoolJudgeAdapter, _doctor_sign_flip_p, _paired_vs
from run_v4_ood_shift import _fit_gancao_ridge_bundle, _make_a1_prompt_for_query

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_7_rebuttal" / "blind_test_1k"
KEYS = ("nc_f1@15", "f1@15", "p@5")


def build_stats_only_card_prompt(
    patient_text: str,
    selected_cards: Sequence[Mapping[str, Any]],
    norm_weights: Sequence[float],
    mode: str,
) -> str:
    """Stats-Only Card Prompt: EXACT same 2 cards' herb frequencies & weights, ZERO Markdown prose!"""
    w0 = float(norm_weights[0]) if len(norm_weights) >= 1 else 1.0
    w1 = float(norm_weights[1]) if len(norm_weights) >= 2 else 0.0
    card_stats_blocks = []
    for idx, c in enumerate(selected_cards):
        stats: dict[str, float] = {}
        for key in ("core_backbone_stats", "frequent_adjuncts_stats"):
            for item in c.get(key, []):
                if isinstance(item, Mapping) and item.get("herb"):
                    h = str(item["herb"])
                    stats[h] = max(stats.get(h, 0.0), float(item.get("p", 0.0)))
        ordered = sorted(stats.items(), key=lambda kv: (-kv[1], kv[0]))
        card_stats_blocks.append({
            "card_id": str(c.get("card_id", f"C{idx+1}")),
            "role": "primary" if idx == 0 else "secondary",
            "weight": round(w0 if idx == 0 else w1, 4),
            "herb_empirical_frequencies": [{"herb": h, "p": round(p, 4)} for h, p in ordered],
        })
    material = {
        "patient_text": str(patient_text),
        "composition_mode": str(mode),
        "retrieved_card_herb_statistics_only": card_stats_blocks,
    }
    return (
        "请结合患者完整四诊病历与检索到的两张技能卡的纯药味经验频率统计（不含证候/治法/鉴别规则散文），独立进行辨证论治并开具处方：\n"
        "1. 辨证定方：仅依据患者四诊表现与两张卡的药味频率及主副权重，独立概括证候（syndrome）、治法（treatment）和方名/方义（formula）。\n"
        "2. 排序锚定：herbs 输出按临床主次与确信度由高到低严格排序的 15 味规范中药（纯字符串数组，无重复）；"
        "将主卡及高权重双卡共有的高频核心药（p≥0.70）优先排入前 5 位，再结合主副权重与患者兼证补齐其余药位。\n"
        "只输出一个严格合法 JSON 对象，不要输出 Markdown 代码块或任何额外解释。\n"
        f"输出字段：{json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, separators=(',', ':'))}\n"
        f"材料：{json.dumps(material, ensure_ascii=False, separators=(',', ':'))}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--judge_model", default="workbuddy-ai/kimi-k3.2-flash")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # 1. Load EXACT canonical Gancao-EMR train (18K) & locked stratified test (1,000)
    cases, golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    assert_split_isolation(splits)

    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    iso_tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    tr_rows = [
        {
            "case_id": r["case_id"],
            "text_key": r["text_key"],
            "doctor_id": r["doctor_id"],
            "split": "train",
            "text": r["text"],
            "herbs": tuple(norm.normalize_list(r["herbs"])),
        }
        for r in iso_tr_ord
    ]
    test_cases = sorted(splits["test"], key=lambda c: (c.doctor_id, c.case_id))
    test_blind = [
        {"case_id": c.case_id, "text_key": c.text_key, "doctor_id": c.doctor_id, "split": "test", "text": c.text}
        for c in test_cases
    ]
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

    # Verify exact alignment with sealed v4 blind test on disk!
    v4_sealed_rows = engine.read_jsonl(BLIND_DIR / "archskill_v4_predictions.jsonl")
    assert [r["case_id"] for r in v4_sealed_rows] == llm_test_ids, "Locked 1,000 blind test ID mismatch!"
    print(f"[III.1] Verified exact alignment with locked 1,000 Gancao canonical blind test cases.", flush=True)

    # 2. Rebuild exact 451 PolicyV2 cards & RSME router + Direct Ridge on the 1,000 blind test queries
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

    print("[III.1] Fitting exact full-vocab Direct Supervised TF-IDF Ridge (18K -> 1,000 blind test)...", flush=True)
    ridge_1k = _fit_gancao_ridge_bundle(node_1k.train, node_1k.y, node_1k.z, {"test1k": node_1k.q}, lam=1.0)["test1k"]

    # Build prompts strictly blind to gold labels
    prompts_a1: list[str] = []
    prompts_stats: list[str] = []
    for i, r in enumerate(llm_test_blind):
        txt = clean(r["text"])
        prompts_a1.append(
            _make_a1_prompt_for_query(
                txt, node_1k.q[i], ridge_1k["sc_y"][i], ridge_1k["sc_dz"][i],
                ridge_1k["y_mean"], ridge_1k["p_yc_act"], ridge_1k["f_to_loc"], node_1k.vocab, node_1k.words,
            )
        )
        c1, c2 = int(out_v4_1k["indices"][i, 0]), int(out_v4_1k["indices"][i, 1])
        sel = [active_cards[c1], active_cards[c2]]
        wts = [float(out_v4_1k["norm_weights"][i, 0]), float(out_v4_1k["norm_weights"][i, 1])]
        mode = str(out_v4_1k["modes"][i])
        prompts_stats.append(build_stats_only_card_prompt(txt, sel, wts, mode))

    # 3. Execute BOTH post-hoc baselines with strict pre-reveal atomic seal()
    new_arms = ("A1_direct_ridge_llm", "S_stats_only_cards")
    prompt_map = {"A1_direct_ridge_llm": prompts_a1, "S_stats_only_cards": prompts_stats}
    ds_client, ds_traffic = engine.make_workbuddy_client(OUT_DIR / "blind1k_rebuttal_ds.sqlite", workers=args.workers, max_tokens=2048)
    ds_pool = RequestPool(ds_client, ds_traffic, args.workers, {"task": "v4_7_blind1k_rebuttal"}, OUT_DIR / "blind1k_ds_req.jsonl")
    new_pred_maps: dict[str, dict[str, dict]] = {}
    prompt_chars: dict[str, float] = {}
    try:
        for arm in new_arms:
            prompt_chars[arm] = round(float(np.mean([len(p) for p in prompt_map[arm]])), 1)
            pred_p = OUT_DIR / f"{arm}_predictions.jsonl"
            seal_p = OUT_DIR / f"{arm}_sealed.json"
            if pred_p.exists() and seal_p.exists() and read(seal_p)["sha256"] == engine.sha256_file(pred_p):
                print(f"[III.1] Reusing sealed {arm}", flush=True)
                new_pred_maps[arm] = {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
                continue
            jobs = [
                (r, ds_pool.submit(f"bt1k_{arm}", [arm, r["case_id"], digest(p)], messages(_READER_SYSTEM_PROMPT, p), lambda d: normalize_reader(d, norm), (1024, 2048)))
                for r, p in zip(llm_test_blind, prompt_map[arm])
            ]
            rows = [{"case_id": r["case_id"], "doctor_id": r["doctor_id"], "method": arm, **fut.result()} for r, fut in jobs]
            rec = seal(pred_p, rows, llm_test_ids)
            rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
            engine.atomic_write_json(seal_p, rec)
            print(f"[SEALED] {arm}: {len(rows)} cases (sha={rec['sha256'][:12]})", flush=True)
            new_pred_maps[arm] = {r["case_id"]: r for r in rows}
    finally:
        ds_usage = ds_pool.snapshot()
        ds_pool.close()

    # Load existing locked blind-test arms for direct head-to-head comparison
    all_pred_maps: dict[str, dict[str, dict]] = {
        arm: {r["case_id"]: r for r in engine.read_jsonl(BLIND_DIR / f"{arm}_predictions.jsonl")}
        for arm in ("zero_shot_llm", "case_rag_5", "archskill_v2", "archskill_v4")
    }
    all_pred_maps.update(new_pred_maps)

    # 4. POST-SEAL Prescription Scoring (all 6 arms on identical 1,000 canonical blind test cases)
    core40 = s2.core_herbs(tr_rows, threshold=0.40)
    all_arm_names = ("zero_shot_llm", "case_rag_5", "archskill_v2", "S_stats_only_cards", "A1_direct_ridge_llm", "archskill_v4")
    llm_rows = []
    for r in llm_test_blind:
        cid = r["case_id"]
        g_herbs = golds[cid].herbs
        item = {"case_id": cid, "doc": r["doctor_id"]}
        for arm in all_arm_names:
            item[arm] = score(all_pred_maps[arm][cid]["herbs"], g_herbs, core40)
        llm_rows.append(item)

    rx_means = {
        arm: {m: round(float(np.mean([r[arm][i] for r in llm_rows]) * 100.0), 4) for i, m in enumerate(KEYS)}
        for arm in all_arm_names
    }
    rx_paired = {
        "v4_vs_stats_only": _paired_vs(llm_rows, "archskill_v4", "S_stats_only_cards"),
        "v4_vs_a1_ridge": _paired_vs(llm_rows, "archskill_v4", "A1_direct_ridge_llm"),
        "stats_only_vs_v2": _paired_vs(llm_rows, "S_stats_only_cards", "archskill_v2"),
    }
    # Per-doctor sign-flip test for v4 vs stats_only & v4 vs A1
    docs_sorted = sorted({r["doc"] for r in llm_rows})
    doc_sign_flip = {}
    for ref_arm, tag in (("S_stats_only_cards", "v4_vs_stats_only"), ("A1_direct_ridge_llm", "v4_vs_a1_ridge")):
        by_d = {d: _paired_vs([r for r in llm_rows if r["doc"] == d], "archskill_v4", ref_arm) for d in docs_sorted}
        doc_sign_flip[tag] = {
            k: {"wins": sum(1 for d in docs_sorted if by_d[d][k]["delta"] > 0), "p_exact": _doctor_sign_flip_p([by_d[d][k]["delta"] for d in docs_sorted])}
            for k in KEYS
        }
    print("[III.1 RX 1K MEANS]", json.dumps(rx_means, ensure_ascii=False), flush=True)

    # 5. Independent Cross-Family Rationale Judge (`kimi-k3.2-flash`) on BOTH new arms (reusing existing judge_blind_1k.json!)
    existing_judge = read(BLIND_DIR / "judge_blind_1k.json")
    judge_out_p = OUT_DIR / "judge_blind_1k_new_arms.json"
    if judge_out_p.exists():
        scored_new = read(judge_out_p)
        print("[III.1] Reusing cached Kimi judge for A1 & S_stats_only_cards", flush=True)
        j_usage = {}
    else:
        j_client, j_traffic = engine.make_workbuddy_client(OUT_DIR / "judge_rebuttal_kimi.sqlite", workers=args.workers, max_tokens=384)
        j_client.model = args.judge_model
        j_pool = RequestPool(j_client, j_traffic, args.workers, {"task": "v4_7_blind1k_judge_new", "judge_model": args.judge_model}, OUT_DIR / "judge_kimi_req.jsonl")
        try:
            j_map = {arm: LLMRationaleJudge(_PoolJudgeAdapter(j_pool, args.judge_model), task_prefix=f"bt1k_{arm}") for arm in new_arms}
            jobs = [(arm, cid, fld) for arm in new_arms for cid in llm_test_ids for fld in ("syndrome", "treatment")]

            def _one(job):
                arm, cid, fld = job
                p_list = [clean(t) for t in all_pred_maps[arm][cid][fld]]
                g_raw = golds[cid].syndrome if fld == "syndrome" else golds[cid].treatment
                g_list = [clean(t) for t in g_raw]
                return arm, cid, fld, j_map[arm].judge(cid, fld, p_list, g_list)

            scored_new = {arm: {cid: {} for cid in llm_test_ids} for arm in new_arms}
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for arm, cid, fld, r_j in ex.map(_one, jobs):
                    if not r_j["ok"]:
                        raise ValueError(f"Judge failed: {arm}/{cid}/{fld}")
                    scored_new[arm][cid][fld] = r_j
            engine.atomic_write_json(judge_out_p, scored_new)
        finally:
            j_usage = j_pool.snapshot()
            j_pool.close()

    all_judge = {**existing_judge, **scored_new}
    doctors_map = {r["case_id"]: r["doctor_id"] for r in llm_test_blind}
    j_means = {}
    for arm in all_arm_names:
        j_means[arm] = {}
        for fld in ("syndrome", "treatment"):
            j_means[arm][fld] = {
                "score": round(float(np.mean([all_judge[arm][cid][fld]["score"] * 100.0 for cid in llm_test_ids])), 2),
                "equiv": round(float(np.mean([all_judge[arm][cid][fld]["equivalent"] * 100.0 for cid in llm_test_ids])), 2),
            }

    j_paired = {}
    for ctrl in ("S_stats_only_cards", "A1_direct_ridge_llm", "case_rag_5", "archskill_v2"):
        cmp = {}
        for fld in ("syndrome", "treatment"):
            def _recs(ak):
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
            ra, rb = _recs("archskill_v4"), _recs(ctrl)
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
        j_paired[f"v4_vs_{ctrl}"] = cmp

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n": len(llm_test_ids),
        "note": "Post-hoc frozen zero-tuning baseline additions on the locked 1,000-case Gancao-EMR canonical test split.",
        "prompt_chars_new_arms": prompt_chars,
        "rx_means": rx_means,
        "rx_paired": rx_paired,
        "doctor_sign_flip": doc_sign_flip,
        "judge_means": j_means,
        "judge_paired": j_paired,
        "usage": {"deepseek": ds_usage, "kimi_judge": j_usage},
    }
    engine.atomic_write_json(OUT_DIR.parent / "blind_test_1k_rebuttal.json", summary)

    lines = [
        "# Batch 2b Rebuttal Experiment III.1: Locked Gancao-EMR Canonical Test (n=1,000) — Post-Hoc Case-Free Baselines",
        "",
        f"> Identical locked 1,000-case canonical blind test split (100/doc × 10 docs, seed=42), zero hyperparameter tuning, pre-reveal `seal()`, independent cross-family `kimi-k3.2-flash` Rationale Judge + doctor-FE/length/item-count OLS control. Elapsed: {summary['elapsed_sec']}s.",
        "",
        "| Arm | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) | Unseen Syndrome Score (Equiv%) | Unseen Treatment Score (Equiv%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in all_arm_names:
        rm = rx_means[arm]
        jm = j_means[arm]
        bold = "**" if arm == "archskill_v4" else ""
        lines.append(
            f"| {bold}`{arm}`{bold} | {bold}{rm['nc_f1@15']:.2f}{bold} | {bold}{rm['f1@15']:.2f}{bold} | {bold}{rm['p@5']:.2f}{bold} | "
            f"{jm['syndrome']['score']:.2f} ({jm['syndrome']['equiv']:.1f}%) | {jm['treatment']['score']:.2f} ({jm['treatment']['equiv']:.1f}%) |"
        )
    p_st = rx_paired["v4_vs_stats_only"]
    p_a1 = rx_paired["v4_vs_a1_ridge"]
    j_st = j_paired["v4_vs_S_stats_only_cards"]
    j_a1 = j_paired["v4_vs_A1_direct_ridge_llm"]
    lines += [
        "",
        "## Independent Markdown Clinical Prose Contribution (`ArchSkill v4 − S_stats_only_cards`, Identical Cards & Weights!)",
        f"- **Prescription**: `NC-F1 {p_st['nc_f1@15']['delta']:+.2f}pp (p_holm={p_st['nc_f1@15']['bootstrap']['p_holm']})` | "
        f"`F1@15 {p_st['f1@15']['delta']:+.2f}pp (p_holm={p_st['f1@15']['bootstrap']['p_holm']})` | "
        f"`P@5 {p_st['p@5']['delta']:+.2f}pp (p_holm={p_st['p@5']['bootstrap']['p_holm']})` "
        f"(10-doc wins: NC {doc_sign_flip['v4_vs_stats_only']['nc_f1@15']['wins']}/10, F1 {doc_sign_flip['v4_vs_stats_only']['f1@15']['wins']}/10, P@5 {doc_sign_flip['v4_vs_stats_only']['p@5']['wins']}/10)",
        f"- **Unseen Syndrome Judge**: Raw `{j_st['syndrome']['score']['raw']['mean']:+.2f}pp (p_holm={j_st['syndrome']['score']['raw']['p_holm']})` | "
        f"Length-Controlled OLS `{j_st['syndrome']['score']['ols']['mean']:+.2f}pp (p_holm={j_st['syndrome']['score']['ols']['p_holm']})`",
        f"- **Unseen Treatment Judge**: Raw `{j_st['treatment']['score']['raw']['mean']:+.2f}pp (p_holm={j_st['treatment']['score']['raw']['p_holm']})` | "
        f"Length-Controlled OLS `{j_st['treatment']['score']['ols']['mean']:+.2f}pp (p_holm={j_st['treatment']['score']['ols']['p_holm']})`",
        "",
        "## Locked Test 1K Head-to-Head (`ArchSkill v4 − A1_direct_ridge_llm`)",
        f"- **Prescription**: `NC-F1 {p_a1['nc_f1@15']['delta']:+.2f}pp (p_holm={p_a1['nc_f1@15']['bootstrap']['p_holm']})` | "
        f"`F1@15 {p_a1['f1@15']['delta']:+.2f}pp (p_holm={p_a1['f1@15']['bootstrap']['p_holm']})` | "
        f"`P@5 {p_a1['p@5']['delta']:+.2f}pp (p_holm={p_a1['p@5']['bootstrap']['p_holm']})`",
        f"- **Unseen Syndrome Judge**: Raw `{j_a1['syndrome']['score']['raw']['mean']:+.2f}pp (p_holm={j_a1['syndrome']['score']['raw']['p_holm']})` | "
        f"Length-Controlled OLS `{j_a1['syndrome']['score']['ols']['mean']:+.2f}pp (p_holm={j_a1['syndrome']['score']['ols']['p_holm']})`",
        f"- **Unseen Treatment Judge**: Raw `{j_a1['treatment']['score']['raw']['mean']:+.2f}pp (p_holm={j_a1['treatment']['score']['raw']['p_holm']})` | "
        f"Length-Controlled OLS `{j_a1['treatment']['score']['ols']['mean']:+.2f}pp (p_holm={j_a1['treatment']['score']['ols']['p_holm']})`",
    ]
    md = "\n".join(lines) + "\n"
    (OUT_DIR.parent / "blind_test_1k_rebuttal.md").write_text(md, encoding="utf-8")
    print(f"\n[BATCH 2b DONE] Report -> {OUT_DIR.parent / 'blind_test_1k_rebuttal.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
