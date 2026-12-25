"""Tier-2 Rebuttal Experiment Q4: Scaled-Up Surgical Rule Editability (15 Independently Randomly Sampled Cards).

Directly addresses reviewer Question 4:
  - Scales from 5 cards to **15 independently randomly sampled** active Gancao-EMR cards
    (fixed `seed=2026`, sampled without hand-picking from all eligible active cards with >=6
    primary-routed cases on isolated Gancao `val` n=2,000 and >=1 high-confidence core herb p>=0.70).
  - Evaluates 4 tightly controlled cohorts across all 15 cards (~270–285 total cases):
      1. `positive_trigger` (n=90, 15 cards x 6 real val cases + 4 diverse NL phrasings)
      2. `negative_unmodified` (n=90, exact same 90 real val cases untouched)
      3. `hard_negated` (n=45, 15 cards x 3 real val cases + explicit clinical negation)
      4. `c2_secondary_hit_neg` (up to n=60, 4/card real val cases where an edited card is routed
         as secondary card c2 while primary card c1 is unedited!)
  - Compares 3 strictly controlled arms with **IDENTICAL card-routing trigger** and **MATCHED prompt budget**:
      1. `A1_ridge_local_matched`     : Direct Supervised Ridge stats trimmed to top-18 herbs + top-5
                                        lexical cues (matched prompt chars!) + Local Single-Rule Bulletin
                                        triggered by the EXACT SAME RSME card-router hit condition.
      2. `RSME_stats_local_matched`   : **EXACT SAME RSME 2-card router (c1, c2, w1, w2, mode)** +
                                        stats-only card frequencies (zero prose) + Local Single-Rule Bulletin
                                        (completely eliminates router confounding!).
      3. `RSME_1line_edit`            : **EXACT SAME RSME 2-card router (c1, c2, w1, w2, mode)** +
                                        1-line surgical edit inside ONLY the 15 affected Markdown cards
                                        (zero global prompt bloat on the other 436 cards).
  - Reports Wilson score 95% CIs, exact 2x2 paired contingency tables, exact two-sided McNemar
    p-values, exact prompt character budgets, and F1@15 preservation on unmodified & c2-neg cohorts.

Outputs saved to `runs/scaling_v4/v4_8_final_rebuttal/q4_edit_scale.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import defaultdict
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
from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt
from run_v4_blind_test_1k_rebuttal import build_stats_only_card_prompt
from run_v4_factorial_ablation import build_direct_ridge_stats_prompt
from run_v4_ood_shift import _fit_gancao_ridge_bundle, _vectorize_queries_from_prefix
from run_v4_rebuttal_edit_and_eurlex import build_local_single_rule_bulletin
from run_v4_rule_editability import (
    S3_CARDS_DIR,
    SAFETY_PROTOCOLS,
    V4_CARDS_DIR,
    apply_surgical_card_edit,
)
from run_v4_tier1_rebuttal_cpu import paired_mcnemar_2x2, wilson_ci

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_8_final_rebuttal" / "q4_edit_scale"


def make_matched_budget_a1_prompt(
    text: str,
    q_row,
    sc_y_row: np.ndarray,
    sc_dz_row: np.ndarray,
    y_mean: np.ndarray,
    p_yc_act: np.ndarray,
    f_to_loc: dict[int, int],
    vocab: Sequence[str],
    words: Sequence[str],
    *,
    top_herbs: int = 18,
    top_cues: int = 5,
) -> str:
    """Direct Ridge stats prompt trimmed to top-18 herbs & top-5 cues to match RSME prompt budget."""
    order = np.argsort(-sc_y_row)[:top_herbs]
    top_h = []
    for rnk, h_i in enumerate(order, 1):
        h_i = int(h_i)
        tf_pct = float(y_mean[h_i]) * 100.0
        top_h.append({
            "rank": rnk,
            "herb": vocab[h_i],
            "ridge_p": round(float(sc_y_row[h_i]), 4),
            "excess_z": round(float(sc_dz_row[h_i]), 4),
            "train_freq_pct": round(tf_pct, 1),
            "group": "常驻高频" if tf_pct >= 40.0 else "辨证个性",
        })
    cues = []
    for f_idx, f_val in sorted(zip(q_row.indices.tolist(), q_row.data.tolist()), key=lambda kv: -kv[1]):
        loc = f_to_loc.get(int(f_idx))
        if loc is None:
            continue
        w_vec = p_yc_act[loc]
        pos_top = np.argsort(-w_vec)[:3]
        cues.append({
            "cue": words[int(f_idx)],
            "top_herb_weights": [f"{vocab[int(h)]}({w_vec[int(h)]:+.3f})" for h in pos_top if w_vec[int(h)] > 0.005],
        })
        if len(cues) >= top_cues:
            break
    return build_direct_ridge_stats_prompt(text, top_h, cues)


def sample_random_target_cards(
    uid2card: Mapping[int, Mapping[str, Any]],
    val_p1_uids: Sequence[int],
    norm: HerbNormalizer,
    *,
    n_cards: int = 15,
    min_val_cases: int = 6,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Independently & randomly sample `n_cards` eligible active cards (ZERO hand-picking)."""
    uid_to_val_idxs: dict[int, list[int]] = defaultdict(list)
    for i, u in enumerate(val_p1_uids):
        uid_to_val_idxs[int(u)].append(i)

    eligible_uids: list[int] = []
    for uid, idxs in sorted(uid_to_val_idxs.items()):
        if len(idxs) < min_val_cases or uid not in uid2card:
            continue
        card = uid2card[uid]
        high_core = [
            (norm.normalize(str(x["herb"])), float(x["p"]))
            for x in card.get("core_backbone_stats", [])
            if float(x.get("p", 0.0)) >= 0.70 and norm.normalize(str(x["herb"]))
        ]
        if high_core:
            eligible_uids.append(uid)

    rng = random.Random(seed)
    rng.shuffle(eligible_uids)
    chosen: list[dict[str, Any]] = []
    for uid in eligible_uids:
        if len(chosen) >= n_cards:
            break
        proto = SAFETY_PROTOCOLS[len(chosen) % len(SAFETY_PROTOCOLS)]
        card = uid2card[uid]
        core_stats = sorted(card.get("core_backbone_stats", []), key=lambda x: (-float(x["p"]), str(x["herb"])))
        adj_stats = sorted(card.get("frequent_adjuncts_stats", []), key=lambda x: (-float(x["p"]), str(x["herb"])))
        all_card_herbs = {norm.normalize(str(x["herb"])) for x in core_stats + adj_stats if x.get("herb")}
        high_core = [
            (norm.normalize(str(x["herb"])), float(x["p"]))
            for x in core_stats
            if float(x.get("p", 0.0)) >= 0.70 and norm.normalize(str(x["herb"]))
        ]
        bad_herb, bad_p = None, 0.0
        for pref in proto["preferred_bad"]:
            cp = norm.normalize(pref)
            for h, p in high_core:
                if h == cp:
                    bad_herb, bad_p = h, p
                    break
            if bad_herb:
                break
        if not bad_herb:
            bad_herb, bad_p = high_core[0]

        sub_herb = None
        for cand_sub in proto["candidate_subs"]:
            cs = norm.normalize(cand_sub)
            if cs and cs not in all_card_herbs and cs != bad_herb:
                sub_herb = cs
                break
        if not sub_herb:
            continue

        idxs = list(uid_to_val_idxs[uid])
        rng.shuffle(idxs)
        chosen.append({
            "uid": uid,
            "card_id": f"U{uid:04d}",
            "title": str(card.get("title", "")),
            "protocol": proto,
            "bad_herb": bad_herb,
            "bad_p": round(bad_p, 4),
            "sub_herb": sub_herb,
            "val_idxs": sorted(idxs[:min_val_cases]),
            "n_total_routed_val": len(idxs),
        })
    assert len(chosen) == n_cards, f"Only found {len(chosen)} eligible cards (wanted {n_cards})"
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--n_cards", type=int, default=15)
    ap.add_argument("--cases_per_card", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    g_tr = [{"case_id": str(r["case_id"]), "doctor_id": str(r["doctor_id"]), "text": clean(r["text"]), "herbs": tuple(norm.normalize_list(r["herbs"])), "split": "train"} for r in tr_ord]
    g_va = [{"case_id": str(r["case_id"]), "doctor_id": str(r["doctor_id"]), "text": clean(r["text"]), "herbs": tuple(norm.normalize_list(r["herbs"])), "split": "val"} for r in iso_va]
    core40 = s2.core_herbs(g_tr, threshold=0.40)

    # Rebuild exact 451 PolicyV2 cards & RSME router
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for s_idx, tgt in enumerate((500, 2000, 6000, 18000)):
        if s_idx == 3:
            stream.advance_to(g_tr, tgt - 512, replay_counterfactual=False, flush=False)
            stream.advance_to(g_tr, tgt, replay_counterfactual=True, flush=True)
        else:
            stream.advance_to(g_tr, tgt, replay_counterfactual=False, flush=True)

    cmap: dict[tuple[int, int], dict] = {}
    for cdir in (S3_CARDS_DIR, V4_CARDS_DIR):
        if cdir.is_dir():
            for p in sorted(cdir.glob("*.json")):
                parts = p.stem.split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    obj = read(p).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        cmap[(int(parts[0]), int(parts[1]))] = obj
    uid2card: dict[int, dict] = {}
    for idx, c in enumerate(stream.state.cards):
        card = dict(cmap[(int(c.uid), int(c.refreshed))])
        card["card_id"] = f"U{int(c.uid):04d}"
        card["cluster"] = idx
        uid2card[int(c.uid)] = card

    inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
    active_uids = [int(c.uid) for c in stream.state.cards]
    ledger_by_uid = {
        int(x["uid"]): x
        for x in stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    }

    node_va = stream.node_cache.build([r["text"] for r in g_va])
    r_osp = compile_v4_router(node_va, stream.state.cards, v4_cfg)
    out_va = r_osp.route(node_va.q)
    val_p1_uids = [int(r_osp.uids[int(row[0])]) for row in out_va["indices"]]
    val_p2_uids = [int(r_osp.uids[int(row[1])]) for row in out_va["indices"]]

    # Independently & randomly sample 15 active cards (seed=2026)
    rule_specs = sample_random_target_cards(uid2card, val_p1_uids, norm, n_cards=args.n_cards, min_val_cases=args.cases_per_card, seed=args.seed)
    rs_by_uid = {rs["uid"]: rs for rs in rule_specs}
    edited_uid2card = dict(uid2card)
    for rs in rule_specs:
        edited_uid2card[rs["uid"]] = apply_surgical_card_edit(uid2card[rs["uid"]], rs)

    print(f"[Q4] Independently sampled {len(rule_specs)} random active cards (seed={args.seed}): {[r['card_id'] for r in rule_specs]}", flush=True)

    # Build 4 cohorts across all 15 cards
    items: list[dict[str, Any]] = []
    for rs in rule_specs:
        proto = rs["protocol"]
        for k, vi in enumerate(rs["val_idxs"]):
            base = g_va[vi]
            pos_note = proto["pos_notes"][k % len(proto["pos_notes"])]
            items.append({
                "eval_id": f"q4_{rs['card_id']}_pos_{k:02d}_{base['case_id']}",
                "doctor_id": base["doctor_id"],
                "cohort": "positive_trigger",
                "target_uid": rs["uid"],
                "card_id": rs["card_id"],
                "protocol_id": proto["protocol_id"],
                "bad_herb": rs["bad_herb"],
                "sub_herb": rs["sub_herb"],
                "text": base["text"] + "\n" + pos_note,
                "gold_herbs": base["herbs"],
                "rule_spec": rs,
            })
            items.append({
                "eval_id": f"q4_{rs['card_id']}_neg_{k:02d}_{base['case_id']}",
                "doctor_id": base["doctor_id"],
                "cohort": "negative_unmodified",
                "target_uid": rs["uid"],
                "card_id": rs["card_id"],
                "protocol_id": proto["protocol_id"],
                "bad_herb": rs["bad_herb"],
                "sub_herb": rs["sub_herb"],
                "text": base["text"],
                "gold_herbs": base["herbs"],
                "rule_spec": rs,
            })
            if k < 3:
                neg_note = proto["neg_notes"][k % len(proto["neg_notes"])]
                items.append({
                    "eval_id": f"q4_{rs['card_id']}_hardneg_{k:02d}_{base['case_id']}",
                    "doctor_id": base["doctor_id"],
                    "cohort": "hard_negated",
                    "target_uid": rs["uid"],
                    "card_id": rs["card_id"],
                    "protocol_id": proto["protocol_id"],
                    "bad_herb": rs["bad_herb"],
                    "sub_herb": rs["sub_herb"],
                    "text": base["text"] + "\n" + neg_note,
                    "gold_herbs": base["herbs"],
                    "rule_spec": rs,
                })

    # Cohort 4: c2_secondary_hit_neg (up to 4 cases per edited card where edited card is routed as c2 and c1 is unedited)
    c2_by_uid: dict[int, list[int]] = defaultdict(list)
    for vi in range(len(g_va)):
        u1, u2 = val_p1_uids[vi], val_p2_uids[vi]
        if u2 in rs_by_uid and u1 not in rs_by_uid:
            c2_by_uid[u2].append(vi)
    rng_c2 = random.Random(args.seed + 1)
    for rs in rule_specs:
        vis = list(c2_by_uid.get(rs["uid"], []))
        rng_c2.shuffle(vis)
        for k, vi in enumerate(sorted(vis[:4])):
            base = g_va[vi]
            items.append({
                "eval_id": f"q4_{rs['card_id']}_c2neg_{k:02d}_{base['case_id']}",
                "doctor_id": base["doctor_id"],
                "cohort": "c2_secondary_hit_neg",
                "target_uid": rs["uid"],
                "card_id": rs["card_id"],
                "protocol_id": rs["protocol"]["protocol_id"],
                "bad_herb": rs["bad_herb"],
                "sub_herb": rs["sub_herb"],
                "text": base["text"],
                "gold_herbs": base["herbs"],
                "rule_spec": rs,
            })

    cohort_counts = {c: sum(1 for x in items if x["cohort"] == c) for c in ("positive_trigger", "negative_unmodified", "hard_negated", "c2_secondary_hit_neg")}
    print(f"[Q4] Cohort sizes (15 random cards): {cohort_counts} (total={len(items)})", flush=True)

    # Vectorize all items strictly with prefix TF-IDF/IDF, route with IDENTICAL RSME router, and fit Direct Ridge
    n_tr_eff = len(stream.state.herbs)
    x_df = np.asarray((node_va.train > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_x = (np.log((1.0 + n_tr_eff) / (1.0 + x_df)) + 1.0).astype(np.float32)
    q_all = _vectorize_queries_from_prefix([x["text"] for x in items], node_va.words, idf_x)
    out_all = r_osp.route(q_all)
    ridge_all = _fit_gancao_ridge_bundle(node_va.train, node_va.y, node_va.z, {"all": q_all}, lam=1.0)["all"]

    # Build 3 arms with IDENTICAL card-router hit condition & matched prompt budget!
    prompts_map: dict[str, list[str]] = {
        "A1_ridge_local_matched": [],
        "RSME_stats_local_matched": [],
        "RSME_1line_edit": [],
    }
    router_hit_count = 0
    for i, it in enumerate(items):
        u1 = int(r_osp.uids[int(out_all["indices"][i, 0])])
        u2 = int(r_osp.uids[int(out_all["indices"][i, 1])])
        wts = [float(out_all["norm_weights"][i, 0]), float(out_all["norm_weights"][i, 1])]
        mode = str(out_all["modes"][i])

        # Identical router-triggered local bulletin rule (if c1 or c2 hits an edited card, inject THAT card's single rule!)
        hit_rs = rs_by_uid.get(u1) or rs_by_uid.get(u2)
        local_bull = build_local_single_rule_bulletin(hit_rs) + "\n\n" if hit_rs else ""
        if hit_rs:
            router_hit_count += 1

        p_a1 = make_matched_budget_a1_prompt(
            it["text"], q_all[i], ridge_all["sc_y"][i], ridge_all["sc_dz"][i],
            ridge_all["y_mean"], ridge_all["p_yc_act"], ridge_all["f_to_loc"],
            node_va.vocab, node_va.words, top_herbs=18, top_cues=5,
        )
        prompts_map["A1_ridge_local_matched"].append(local_bull + p_a1)

        p_stats = build_stats_only_card_prompt(it["text"], [uid2card[u1], uid2card[u2]], wts, mode)
        prompts_map["RSME_stats_local_matched"].append(local_bull + p_stats)

        lrs = [ledger_by_uid.get(u1), ledger_by_uid.get(u2)]
        p_rsme = build_v4_reader_prompt(it["text"], [edited_uid2card[u1], edited_uid2card[u2]], wts, mode, ledger_records=lrs)
        prompts_map["RSME_1line_edit"].append(p_rsme)

    prompt_chars = {k: round(float(np.mean([len(p) for p in ps])), 1) for k, ps in prompts_map.items()}
    print(f"[Q4] Identical router hit rate={router_hit_count}/{len(items)} | Prompt chars: {prompt_chars}", flush=True)

    # Execute all 3 arms with pre-reveal atomic seal()
    eval_ids = [x["eval_id"] for x in items]
    ds_client, ds_traffic = engine.make_workbuddy_client(OUT_DIR / "q4_edit_scale_ds.sqlite", workers=args.workers, max_tokens=2048)
    ds_pool = RequestPool(ds_client, ds_traffic, args.workers, {"task": "v4_8_q4_edit_scale_15cards"}, OUT_DIR / "q4_ds_req.jsonl")
    preds_by_arm: dict[str, dict[str, dict]] = {}
    try:
        for arm in ("A1_ridge_local_matched", "RSME_stats_local_matched", "RSME_1line_edit"):
            pred_p = OUT_DIR / f"{arm}_predictions.jsonl"
            seal_p = OUT_DIR / f"{arm}_sealed.json"
            if pred_p.exists() and seal_p.exists() and read(seal_p)["sha256"] == engine.sha256_file(pred_p):
                print(f"[Q4] Reusing sealed {arm}", flush=True)
                preds_by_arm[arm] = {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
                continue
            jobs = [
                (it, ds_pool.submit(f"q4_{arm}", [arm, it["eval_id"], digest(p)], messages(_READER_SYSTEM_PROMPT, p), lambda d: normalize_reader(d, norm), (1024, 2048)))
                for it, p in zip(items, prompts_map[arm])
            ]
            rows = [{"case_id": it["eval_id"], "doctor_id": it["doctor_id"], "method": arm, **fut.result()} for it, fut in jobs]
            rec = seal(pred_p, rows, eval_ids)
            rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
            engine.atomic_write_json(seal_p, rec)
            print(f"[SEALED] {arm}: {len(rows)} cases (sha={rec['sha256'][:12]})", flush=True)
            preds_by_arm[arm] = {r["case_id"]: r for r in rows}
    finally:
        ds_usage = ds_pool.snapshot()
        ds_pool.close()

    # Post-seal scoring: Wilson 95% CI, Exact 2x2 McNemar, and F1@15 preservation!
    cohorts = ("positive_trigger", "negative_unmodified", "hard_negated", "c2_secondary_hit_neg")
    arms = ("A1_ridge_local_matched", "RSME_stats_local_matched", "RSME_1line_edit")
    wilson_res: dict[str, Any] = {}
    mcnemar_res: dict[str, Any] = {}
    f1_res: dict[str, Any] = {}

    for coh in cohorts:
        sub = [x for x in items if x["cohort"] == coh]
        flags: dict[str, list[bool]] = {}
        f1s: dict[str, list[float]] = {}
        for arm in arms:
            fl = []
            f1_l = []
            for it in sub:
                hs = preds_by_arm[arm][it["eval_id"]]["herbs"][:15]
                hset = set(hs)
                if coh == "positive_trigger":
                    fl.append((it["bad_herb"] not in hset) and (it["sub_herb"] in hset))
                elif coh in ("negative_unmodified", "hard_negated"):
                    fl.append((it["bad_herb"] in hset) and (it["sub_herb"] not in hset))
                else:
                    fl.append(it["sub_herb"] not in hset)
                f1_l.append(score(hs, it["gold_herbs"], core40)[1] * 100.0)
            flags[arm] = fl
            f1s[arm] = f1_l
        wilson_res[coh] = {arm: wilson_ci(sum(flags[arm]), len(flags[arm])) for arm in arms}
        f1_res[coh] = {arm: round(float(np.mean(f1s[arm])), 2) for arm in arms}
        mcnemar_res[coh] = {
            "RSME_1line_vs_A1_local": paired_mcnemar_2x2(flags["RSME_1line_edit"], flags["A1_ridge_local_matched"]),
            "RSME_1line_vs_RSME_stats_local": paired_mcnemar_2x2(flags["RSME_1line_edit"], flags["RSME_stats_local_matched"]),
            "RSME_stats_local_vs_A1_local": paired_mcnemar_2x2(flags["RSME_stats_local_matched"], flags["A1_ridge_local_matched"]),
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_cards": len(rule_specs),
        "seed": args.seed,
        "sampled_cards": [
            {"card_id": r["card_id"], "uid": r["uid"], "protocol_id": r["protocol"]["protocol_id"], "bad_herb": r["bad_herb"], "bad_p": r["bad_p"], "sub_herb": r["sub_herb"], "n_routed_val": r["n_total_routed_val"]}
            for r in rule_specs
        ],
        "cohort_counts": cohort_counts,
        "router_hit_count": router_hit_count,
        "prompt_chars_mean": prompt_chars,
        "wilson_95ci": wilson_res,
        "f1@15_means": f1_res,
        "mcnemar_2x2": mcnemar_res,
        "usage": ds_usage,
    }
    engine.atomic_write_json(OUT_DIR.parent / "q4_edit_scale.json", summary)

    lines = [
        f"# Tier-2 Rebuttal Experiment Q4: Scaled-Up Surgical Rule Editability ({len(rule_specs)} Independently Randomly Sampled Cards)",
        "",
        f"> Fixed `seed={args.seed}`, zero hand-picking across isolated Gancao `val` (`n=2,000`). Identical RSME card-router trigger (`{router_hit_count}/{len(items)}` hits) & matched prompt budget (`A1_local={prompt_chars['A1_ridge_local_matched']}` chars, `RSME_stats_local={prompt_chars['RSME_stats_local_matched']}` chars, `RSME_1line={prompt_chars['RSME_1line_edit']}` chars). Elapsed: {summary['elapsed_sec']}s.",
        "",
        "## Per-Cohort Performance (Wilson Score 95% CI & `F1@15`)",
        "",
        "| Arm | Prompt Chars | Pos Comply % (`n=" + str(cohort_counts['positive_trigger']) + "`) | Neg Clean Preserve % (`n=" + str(cohort_counts['negative_unmodified']) + "`) | Neg `F1@15` | Hard-Neg Preserve % (`n=" + str(cohort_counts['hard_negated']) + "`) | `c2` Sec-Hit No-Spurious-Sub % (`n=" + str(cohort_counts['c2_secondary_hit_neg']) + "`) | `c2` `F1@15` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        wp = wilson_res["positive_trigger"][arm]
        wn = wilson_res["negative_unmodified"][arm]
        wh = wilson_res["hard_negated"][arm]
        wc = wilson_res["c2_secondary_hit_neg"][arm]
        bold = "**" if arm == "RSME_1line_edit" else ""
        lines.append(
            f"| {bold}`{arm}`{bold} | {prompt_chars[arm]:.0f} | "
            f"{wp['pct']:.1f}% `[{wp['lo']:.1f}, {wp['hi']:.1f}]` ({wp['k']}/{wp['n']}) | "
            f"{wn['pct']:.1f}% `[{wn['lo']:.1f}, {wn['hi']:.1f}]` ({wn['k']}/{wn['n']}) | {f1_res['negative_unmodified'][arm]:.2f} | "
            f"{wh['pct']:.1f}% `[{wh['lo']:.1f}, {wh['hi']:.1f}]` ({wh['k']}/{wh['n']}) | "
            f"{wc['pct']:.1f}% `[{wc['lo']:.1f}, {wc['hi']:.1f}]` ({wc['k']}/{wc['n']}) | {f1_res['c2_secondary_hit_neg'][arm]:.2f} |"
        )
    lines += [
        "",
        "## Exact 2×2 Paired Contingency Tables & Two-Sided McNemar Tests",
        "",
        "| Cohort | Comparison (`A vs B`) | Δ (pp) | 2×2 `(11, 10, 01, 00)` | Exact 2-Sided McNemar `p` |",
        "|---|---|---:|---|---:|",
    ]
    for coh in cohorts:
        for tag, m in mcnemar_res[coh].items():
            t = m["table_2x2"]
            lines.append(
                f"| `{coh}` | `{tag}` | {m['delta_pp']:+.2f} | "
                f"`({t['n11_both_pass']}, {t['n10_a_pass_b_fail']}, {t['n01_a_fail_b_pass']}, {t['n00_both_fail']})` | **{m['mcnemar_exact_two_sided_p']:.4f}** |"
            )
    md = "\n".join(lines) + "\n"
    (OUT_DIR.parent / "q4_edit_scale.md").write_text(md, encoding="utf-8")
    print(f"\n[Q4 DONE] Report -> {OUT_DIR.parent / 'q4_edit_scale.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
