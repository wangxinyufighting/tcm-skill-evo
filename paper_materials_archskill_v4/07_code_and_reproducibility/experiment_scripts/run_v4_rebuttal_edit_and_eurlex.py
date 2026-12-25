"""Batch 2a Targeted LLM Rebuttal Experiments: III.2 (Rule Editability Add-Ons) & III.3 (EUR-LEX Label-Desc).

III.2 Surgical Rule Editability Strengthening (reusing all sealed 2-i arms, zero redundant calls):
  - Adds `A1_ridge_locally_routed_bulletin`: Direct Ridge stats + ONLY the single matched rule
    (0 chars bloat on other 446 cards), cleanly decoupling localized routing vs Markdown card
    representation / numeric-prior conflict on all 121 paired cases (48 pos, 48 neg, 25 hard-neg).
  - Adds NEW negative cohort `c2_secondary_hit_neg`: real Gancao val cases where one of the 5
    edited cards is retrieved as the SECONDARY card (`c2`) WITHOUT the clinical trigger condition,
    testing whether editing a card causes collateral damage when triggered as a secondary card!
  - Reports 5,000-resample Bootstrap 95% CIs on EVERY metric and paired delta.

III.3 EUR-LEX Strong Case-Free Zero-Train Label-Description Retriever -> Frozen LLM (n=300):
  - Step 1 (ZERO training samples): Frozen DeepSeek-V4.1-Flash generates a concise 2-3 sentence
    authoritative EU legal definition + typical statutory keywords for each of the 100 official
    EuroVoc concepts (cached to `eurlex_100_label_defs.json`).
  - Step 2: TF-IDF cosine + BM25 hybrid retrieval matches each test EU statute (exact same 300
    official test CIDs as `eurlex/archskill_v4_sealed.json`) against the 100 label definitions,
    retrieves Top-12 candidate EuroVoc concepts + definitions, and feeds them to frozen
    DeepSeek-V4.1-Flash (`zero_train_label_desc_llm`, atomically `seal()`-ed before scoring).

Outputs saved to `runs/scaling_v4/v4_7_rebuttal/edit_and_eurlex_rebuttal.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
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
from archskill_scaling import SEED, csr, unit
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import ArchSkillV4Stream, V4Config, compile_v4_router
from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt
from rskill.s4.general_rsme import canonicalize_predicted_labels, paired_bootstrap_ci, score_multilabel, tokenize_english
from run_v4_generalization import _atomic_write_json, _holm_bonferroni, load_benchmark, run_parallel_llm
from run_v4_ood_shift import _fit_gancao_ridge_bundle, _make_a1_prompt_for_query, _vectorize_queries_from_prefix
from run_v4_rule_editability import (
    OUT_DIR as EDIT_ORIG_DIR,
    S3_CARDS_DIR,
    V4_CARDS_DIR,
    _eval_cohort,
    _pick_5_target_cards_and_rules,
    apply_surgical_card_edit,
    build_global_safety_bulletin,
)

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_7_rebuttal" / "edit_and_eurlex"
GEN_DIR = ROOT / "runs" / "scaling_v4" / "v4_4_generalization"
RIDGE_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress"


def _boot_ci_mean(vals: Sequence[float], n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": round(float(arr.mean()), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}


def build_local_single_rule_bulletin(rule_spec: Mapping[str, Any]) -> str:
    """Single-rule locally routed bulletin for A1 (matches RSME's O(1) localized injection)."""
    p = rule_spec["protocol"]
    return (
        f"【本诊室安全替代规则（仅1条，局部路由命中；仅当患者明确符合对应条件时执行，未提及或明确否定则严禁触发）】\n"
        f"- [{p['name']}] 仅当患者明确符合「{p['trigger_rule']}」时："
        f"若处方拟用「{rule_spec['bad_herb']}」，必须严格剔除「{rule_spec['bad_herb']}」并替换为「{rule_spec['sub_herb']}」；"
        f"若患者未提及或明确否定该情况，则保持常规开方，不得误删「{rule_spec['bad_herb']}」或误加「{rule_spec['sub_herb']}」。"
    )


def run_part_iii2_rule_editability_strengthening(workers: int) -> dict[str, Any]:
    print("\n================ [III.2: RULE EDITABILITY STRENGTHENING (LOCAL A1 + C2 SECONDARY NEG)] ================", flush=True)
    norm = HerbNormalizer()
    g_tr_raw, g_va_raw, _ = engine.load_isolated_gancao(norm)
    tr_ord, va500_ord = engine.get_tier2_gancao_split(g_tr_raw, g_va_raw, val_per_doc=50, seed=42)

    def _fmt(rows, split_name):
        return [
            {
                "case_id": str(r["case_id"]),
                "doctor_id": str(r["doctor_id"]),
                "text": clean(r["text"]),
                "herbs": tuple(r["herbs"]),
                "split": split_name,
            }
            for r in rows
        ]

    g_tr = _fmt(tr_ord, "train")
    g_va = _fmt(va500_ord, "val")
    cores = s2.core_herbs(g_tr, threshold=0.40)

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
    ledger_list = stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    ledger_by_uid = {int(x["uid"]): x for x in ledger_list}

    node = stream.node_cache.build([r["text"] for r in g_va])
    r_osp = compile_v4_router(node, stream.state.cards, v4_cfg)
    out_va = r_osp.route(node.q)
    val_p1_uids = [int(r_osp.uids[int(row[0])]) for row in out_va["indices"]]
    val_p2_uids = [int(r_osp.uids[int(row[1])]) for row in out_va["indices"]]

    rule_specs = _pick_5_target_cards_and_rules(stream, uid2card, g_va, val_p1_uids, val_p2_uids, norm)
    rs_by_uid = {rs["uid"]: rs for rs in rule_specs}
    edited_uid2card = dict(uid2card)
    for rs in rule_specs:
        edited_uid2card[rs["uid"]] = apply_surgical_card_edit(uid2card[rs["uid"]], rs)
    global_bulletin = build_global_safety_bulletin(rule_specs)

    # Reconstruct exact 121 original eval items (same IDs as 2-i so we reuse ALL 2-i sealed arms!)
    orig_items: list[dict[str, Any]] = []
    for rs in rule_specs:
        proto = rs["protocol"]
        for k, vi in enumerate(rs["val_idxs"]):
            base = g_va[vi]
            pos_note = proto["pos_notes"][k % len(proto["pos_notes"])]
            orig_items.append({
                "eval_id": f"{proto['protocol_id']}_pos_{k:02d}_{base['case_id']}",
                "doctor_id": base["doctor_id"],
                "cohort": "positive_trigger",
                "protocol_id": proto["protocol_id"],
                "target_uid": rs["uid"],
                "bad_herb": rs["bad_herb"],
                "sub_herb": rs["sub_herb"],
                "text": base["text"] + "\n" + pos_note,
                "gold_herbs": base["herbs"],
                "rule_spec": rs,
            })
            orig_items.append({
                "eval_id": f"{proto['protocol_id']}_neg_{k:02d}_{base['case_id']}",
                "doctor_id": base["doctor_id"],
                "cohort": "negative_unmodified",
                "protocol_id": proto["protocol_id"],
                "target_uid": rs["uid"],
                "bad_herb": rs["bad_herb"],
                "sub_herb": rs["sub_herb"],
                "text": base["text"],
                "gold_herbs": base["herbs"],
                "rule_spec": rs,
            })
            if k < 5:
                neg_note = proto["neg_notes"][k % len(proto["neg_notes"])]
                orig_items.append({
                    "eval_id": f"{proto['protocol_id']}_hardneg_{k:02d}_{base['case_id']}",
                    "doctor_id": base["doctor_id"],
                    "cohort": "hard_negated",
                    "protocol_id": proto["protocol_id"],
                    "target_uid": rs["uid"],
                    "bad_herb": rs["bad_herb"],
                    "sub_herb": rs["sub_herb"],
                    "text": base["text"] + "\n" + neg_note,
                    "gold_herbs": base["herbs"],
                    "rule_spec": rs,
                })

    # Construct NEW Cohort 4: c2_secondary_hit_neg (ALL val cases where an edited card is routed as SECONDARY c2!)
    c2_items: list[dict[str, Any]] = []
    for vi, base in enumerate(g_va):
        u1, u2 = val_p1_uids[vi], val_p2_uids[vi]
        if u2 in rs_by_uid and u1 not in rs_by_uid:
            rs = rs_by_uid[u2]
            c2_items.append({
                "eval_id": f"{rs['protocol']['protocol_id']}_c2neg_{vi:03d}_{base['case_id']}",
                "doctor_id": base["doctor_id"],
                "cohort": "c2_secondary_hit_neg",
                "protocol_id": rs["protocol"]["protocol_id"],
                "target_uid": rs["uid"],
                "p1_uid": u1,
                "p2_uid": u2,
                "weights": [float(out_va["norm_weights"][vi, 0]), float(out_va["norm_weights"][vi, 1])],
                "mode": str(out_va["modes"][vi]),
                "bad_herb": rs["bad_herb"],
                "sub_herb": rs["sub_herb"],
                "text": base["text"],
                "gold_herbs": base["herbs"],
                "rule_spec": rs,
            })
    print(f"[III.2] Found {len(c2_items)} real Gancao val cases where an edited card is hit as SECONDARY card c2 (non-triggered)!", flush=True)

    # Fit frozen Direct Ridge ONCE for all (orig_items + c2_items)
    all_items = orig_items + c2_items
    n_tr_eff = len(stream.state.herbs)
    x_df = np.asarray((node.train > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_x = (np.log((1.0 + n_tr_eff) / (1.0 + x_df)) + 1.0).astype(np.float32)
    q_all = _vectorize_queries_from_prefix([x["text"] for x in all_items], node.words, idf_x)
    out_all_rsme = r_osp.route(q_all)
    ridge_res = _fit_gancao_ridge_bundle(node.train, node.y, node.z, {"all": q_all}, lam=1.0)["all"]

    # Build prompts for:
    #   (a) A1_locally_routed_bulletin on ALL (121 orig + c2_items)
    #   (b) A1_global_bulletin, RSME_unedited, RSME_edited_DS, RSME_edited_Kimi on c2_items ONLY (orig 121 reused!)
    prompts_a1_local_all: list[str] = []
    prompts_a1_global_c2: list[str] = []
    prompts_rsme_uned_c2: list[str] = []
    prompts_rsme_edit_c2: list[str] = []

    for i, item in enumerate(all_items):
        p_a1 = _make_a1_prompt_for_query(
            item["text"], q_all[i], ridge_res["sc_y"][i], ridge_res["sc_dz"][i],
            ridge_res["y_mean"], ridge_res["p_yc_act"], ridge_res["f_to_loc"], node.vocab, node.words,
        )
        local_bull = build_local_single_rule_bulletin(item["rule_spec"])
        prompts_a1_local_all.append(local_bull + "\n\n" + p_a1)
        if i >= len(orig_items):
            prompts_a1_global_c2.append(global_bulletin + "\n\n" + p_a1)
            u1 = int(r_osp.uids[int(out_all_rsme["indices"][i, 0])])
            u2 = int(r_osp.uids[int(out_all_rsme["indices"][i, 1])])
            wts = [float(out_all_rsme["norm_weights"][i, 0]), float(out_all_rsme["norm_weights"][i, 1])]
            mode = str(out_all_rsme["modes"][i])
            lrs = [ledger_by_uid.get(u1), ledger_by_uid.get(u2)]
            prompts_rsme_uned_c2.append(build_v4_reader_prompt(item["text"], [uid2card[u1], uid2card[u2]], wts, mode, ledger_records=lrs))
            prompts_rsme_edit_c2.append(build_v4_reader_prompt(item["text"], [edited_uid2card[u1], edited_uid2card[u2]], wts, mode, ledger_records=lrs))

    def _run_pool_arm(pool: RequestPool, tag: str, items_sub: Sequence[dict], prompts_sub: Sequence[str]) -> dict[str, dict]:
        pred_p = OUT_DIR / f"{tag}_predictions.jsonl"
        seal_p = OUT_DIR / f"{tag}_sealed.json"
        ids = [x["eval_id"] for x in items_sub]
        if pred_p.exists() and seal_p.exists():
            rec = read(seal_p)
            if rec["sha256"] == engine.sha256_file(pred_p) and rec["ids_sha256"] == digest(ids):
                return {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
        jobs = [
            (item, pool.submit(f"reb_{tag}", [tag, item["eval_id"], digest(p)], messages(_READER_SYSTEM_PROMPT, p), lambda d: normalize_reader(d, norm), (1024, 2048)))
            for item, p in zip(items_sub, prompts_sub)
        ]
        rows = [{"case_id": item["eval_id"], "doctor_id": item["doctor_id"], "method": tag, **fut.result()} for item, fut in jobs]
        rec = seal(pred_p, rows, ids)
        rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        engine.atomic_write_json(seal_p, rec)
        print(f"  [SEALED] {tag}: {len(rows)} cases (sha={rec['sha256'][:12]})", flush=True)
        return {r["case_id"]: r for r in rows}

    ds_client, ds_traffic = engine.make_workbuddy_client(OUT_DIR / "edit_add_ds.sqlite", workers=workers, max_tokens=1024)
    ds_pool = RequestPool(ds_client, ds_traffic, workers, {"task": "v4_7_edit_add_ds"}, OUT_DIR / "edit_add_ds_req.jsonl")
    try:
        preds_a1_local = _run_pool_arm(ds_pool, "A1_ridge_locally_routed_bulletin", all_items, prompts_a1_local_all)
        preds_a1_glob_c2 = _run_pool_arm(ds_pool, "A1_ridge_global_bulletin_c2", c2_items, prompts_a1_global_c2)
        preds_rsme_uned_c2 = _run_pool_arm(ds_pool, "RSME_unedited_ds_c2", c2_items, prompts_rsme_uned_c2)
        preds_rsme_edit_c2 = _run_pool_arm(ds_pool, "RSME_edited_ds_c2", c2_items, prompts_rsme_edit_c2)
    finally:
        ds_pool.close()

    km_client, km_traffic = engine.make_workbuddy_client(OUT_DIR / "edit_add_km.sqlite", workers=min(16, workers), max_tokens=1024)
    km_client.model = "workbuddy-ai/kimi-k3.2-flash"
    km_pool = RequestPool(km_client, km_traffic, min(16, workers), {"task": "v4_7_edit_add_km"}, OUT_DIR / "edit_add_km_req.jsonl")
    try:
        preds_rsme_edit_km_c2 = _run_pool_arm(km_pool, "RSME_edited_kimi_c2", c2_items, prompts_rsme_edit_c2)
    finally:
        km_pool.close()

    # Load exact sealed original 121 predictions from 2-i and merge with c2_items!
    def _load_2i(name: str) -> dict[str, dict]:
        return {r["case_id"]: r for r in engine.read_jsonl(EDIT_ORIG_DIR / f"{name}_predictions.jsonl")}

    merged_arms = {
        "A1_ridge_global_bulletin": {**_load_2i("A1_ridge_global_bulletin"), **preds_a1_glob_c2},
        "A1_ridge_locally_routed_bulletin": preds_a1_local,
        "RSME_unedited_deepseek": {**_load_2i("RSME_unedited_deepseek"), **preds_rsme_uned_c2},
        "RSME_edited_deepseek": {**_load_2i("RSME_edited_deepseek"), **preds_rsme_edit_c2},
        "RSME_edited_kimi": {**_load_2i("RSME_edited_kimi"), **preds_rsme_edit_km_c2},
    }
    cohorts = {
        "positive_trigger": [x for x in orig_items if x["cohort"] == "positive_trigger"],
        "negative_unmodified": [x for x in orig_items if x["cohort"] == "negative_unmodified"],
        "hard_negated": [x for x in orig_items if x["cohort"] == "hard_negated"],
        "c2_secondary_hit_neg": c2_items,
    }

    arm_stats: dict[str, Any] = {}
    per_case_store: dict[str, dict[str, list[dict]]] = {}
    for arm_name, pmap in merged_arms.items():
        arm_stats[arm_name] = {}
        per_case_store[arm_name] = {}
        for cname, citems in cohorts.items():
            res = _eval_cohort(pmap, citems, cores, cname)
            pc = res.pop("per_case")
            per_case_store[arm_name][cname] = pc
            # Attach 95% CIs on core binary & F1 metrics!
            res["ci95"] = {
                "full_compliance_pct": _boot_ci_mean([r["full_comply"] * 100.0 for r in pc]),
                "clean_neg_specificity_pct": _boot_ci_mean([r["clean_neg"] * 100.0 for r in pc]),
                "no_spurious_sub_pct": _boot_ci_mean([r["no_spurious_sub"] * 100.0 for r in pc]),
                "f1@15": _boot_ci_mean([r["f1@15"] for r in pc]),
            }
            arm_stats[arm_name][cname] = res

    def _pair(a: str, b: str, cname: str, field: str) -> dict[str, Any]:
        scale = 100.0 if field in ("full_comply", "clean_neg", "no_spurious_sub") else 1.0
        va = np.array([r[field] * scale for r in per_case_store[a][cname]], dtype=float)
        vb = np.array([r[field] * scale for r in per_case_store[b][cname]], dtype=float)
        return {
            a: round(float(va.mean()), 2),
            b: round(float(vb.mean()), 2),
            "delta": round(float((va - vb).mean()), 2),
            "bootstrap": s2.paired_bootstrap(va, vb, n_boot=5000, seed=42),
        }

    paired = {
        "RSME_DS_vs_A1_local_pos_comply": _pair("RSME_edited_deepseek", "A1_ridge_locally_routed_bulletin", "positive_trigger", "full_comply"),
        "RSME_DS_vs_A1_local_neg_clean": _pair("RSME_edited_deepseek", "A1_ridge_locally_routed_bulletin", "negative_unmodified", "clean_neg"),
        "RSME_DS_vs_A1_local_hardneg_clean": _pair("RSME_edited_deepseek", "A1_ridge_locally_routed_bulletin", "hard_negated", "clean_neg"),
        "RSME_DS_vs_A1_local_c2neg_nosub": _pair("RSME_edited_deepseek", "A1_ridge_locally_routed_bulletin", "c2_secondary_hit_neg", "no_spurious_sub"),
        "RSME_DS_vs_unedited_c2neg_f1": _pair("RSME_edited_deepseek", "RSME_unedited_deepseek", "c2_secondary_hit_neg", "f1@15"),
        "RSME_Kimi_vs_A1_local_pos_comply": _pair("RSME_edited_kimi", "A1_ridge_locally_routed_bulletin", "positive_trigger", "full_comply"),
    }
    return {
        "n_c2_secondary_hit_neg": len(c2_items),
        "arms": arm_stats,
        "paired": paired,
    }


def run_part_iii3_eurlex_label_desc(workers: int) -> dict[str, Any]:
    print("\n================ [III.3: EUR-LEX CASE-FREE ZERO-TRAIN LABEL-DESCRIPTION RETRIEVER (n=300)] ================", flush=True)
    spec = load_benchmark("eurlex", max_train=12000, n_zero_eval=1000, seed=SEED)
    eval_cases = spec["test"][:300]
    eval_cids = [c.cid for c in eval_cases]
    valid_vocab = spec["valid_vocab"]

    v4_sealed = json.loads((GEN_DIR / "eurlex" / "archskill_v4_sealed.json").read_text(encoding="utf-8"))
    assert [r["cid"] for r in v4_sealed["records"]] == eval_cids

    # Step 1: Zero-train-data EuroVoc concept legal definitions (100 concepts, cached!)
    defs_path = OUT_DIR / "eurlex_100_label_defs.json"
    ds_client, _ = engine.make_workbuddy_client(OUT_DIR / "eurlex_labeldesc_ds.sqlite", workers=workers, max_tokens=420)
    if defs_path.exists():
        label_defs = read(defs_path)
        print(f"  [III.3] Loaded cached 100 zero-train EuroVoc legal definitions", flush=True)
    else:
        print(f"  [III.3] Generating 100 zero-train EuroVoc legal definitions via frozen DeepSeek-V4.1-Flash...", flush=True)
        def_items = [
            (
                lab,
                f"You are an EU legal taxonomy expert. Write a concise, authoritative 2-3 sentence legal scope definition "
                f"and 8-12 characteristic EU statutory keywords for the EuroVoc legal concept: `{lab}`.\n"
                'Return ONLY a strict JSON object: {"definition": "...", "keywords": ["kw1", "kw2", ...]}.',
            )
            for lab in valid_vocab
        ]
        raw_defs = run_parallel_llm(ds_client, def_items, tag="eurlex_gen_defs", workers=workers, max_tokens=260)
        label_defs = {}
        for lab in valid_vocab:
            p = raw_defs[lab].get("parsed", {})
            d_txt = str(p.get("definition", "")).strip() or f"European Union legislation concerning {lab}."
            kws = [str(x).strip() for x in (p.get("keywords", []) if isinstance(p.get("keywords"), list) else []) if str(x).strip()]
            label_defs[lab] = {"label": lab, "definition": d_txt, "keywords": kws}
        _atomic_write_json(defs_path, label_defs)

    # Step 2: Case-free TF-IDF + BM25 retrieval over the 100 EuroVoc legal definitions (ZERO training cases!)
    from rank_bm25 import BM25Okapi

    def_texts = [
        f"{lab}. {label_defs[lab]['definition']} Keywords: {', '.join(label_defs[lab]['keywords'])}"
        for lab in valid_vocab
    ]
    def_toks = [list(tokenize_english(t, max_tokens=160)) for t in def_texts]
    bm25 = BM25Okapi(def_toks)

    # Also compute TF-IDF cosine over the 100 definitions
    vocab_w: dict[str, int] = {}
    for ts in def_toks:
        for w in ts:
            if w not in vocab_w:
                vocab_w[w] = len(vocab_w)
    d_raw = csr([[vocab_w[w] for w in ts] for ts in def_toks], len(vocab_w))
    df_d = np.asarray((d_raw > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_d = (np.log((1.0 + len(valid_vocab)) / (1.0 + df_d)) + 1.0).astype(np.float32)
    d_unit = unit(d_raw.multiply(idf_d))

    prompts_ld: list[tuple[str, str]] = []
    for c in eval_cases:
        q_toks = list(tokenize_english(c.text, max_tokens=400))
        bm_sc = np.asarray(bm25.get_scores(q_toks), dtype=np.float64)
        if bm_sc.max() > 0:
            bm_sc = bm_sc / bm_sc.max()
        q_vec = unit(csr([[vocab_w[w] for w in q_toks if w in vocab_w]], len(vocab_w)).multiply(idf_d))
        cos_sc = np.asarray((q_vec @ d_unit.T).toarray(), dtype=np.float64).ravel()
        if cos_sc.max() > 0:
            cos_sc = cos_sc / cos_sc.max()
        comb = 0.5 * bm_sc + 0.5 * cos_sc
        top12 = np.argsort(-comb, kind="stable")[:12]
        cand_blocks = [
            f"- `{valid_vocab[int(j)]}` (match={comb[int(j)]:.2f}): {label_defs[valid_vocab[int(j)]]['definition']}"
            for j in top12
        ]
        prompt = (
            "You are an expert EU Legal Legislation (EuroVoc Taxonomy) analyst. Assign the exact set of applicable "
            "canonical labels (ranked from highest to lowest confidence, typically 3 to 7 labels) from the Valid Label Catalog.\n"
            "You are given the Top-12 candidate EuroVoc legal concepts retrieved by case-free BM25+TF-IDF matching against "
            "authoritative EuroVoc concept definitions (zero training examples used). You may also select any other exact "
            "canonical label from the Valid Label Catalog if supported by the legal text.\n"
            'Output ONLY a single valid JSON object: {"labels": ["label_1", "label_2", ...], "reasoning": "1-sentence justification"}.\n\n'
            f"=== Valid Label Catalog ({len(valid_vocab)} labels) ===\n" + ", ".join(valid_vocab) + "\n\n"
            "=== Retrieved Top-12 EuroVoc Legal Definitions (Case-Free) ===\n" + "\n".join(cand_blocks) + "\n\n"
            f"=== Input Legal Document ===\n{c.text[:2800]}"
        )
        prompts_ld.append((c.cid, prompt))

    seal_p = OUT_DIR / "eurlex_zero_train_label_desc_sealed.json"
    if seal_p.exists():
        sealed = read(seal_p)
        print(f"  [III.3] Reusing sealed eurlex_zero_train_label_desc ({sealed['n']} cases)", flush=True)
    else:
        raw_ld = run_parallel_llm(ds_client, prompts_ld, tag="eurlex_label_desc_llm", workers=workers, max_tokens=420)
        recs = []
        for cid, _ in prompts_ld:
            r = raw_ld[cid]
            labs = canonicalize_predicted_labels(r.get("parsed", {}).get("labels", []), valid_vocab, max_labels=14)
            recs.append({"cid": cid, "ok": bool(r.get("ok")) and bool(labs), "labels": labs, "reasoning": str(r.get("parsed", {}).get("reasoning", ""))[:200]})
        sha = _atomic_write_json(seal_p, {"arm": "zero_train_label_desc_llm", "n": len(recs), "mean_prompt_chars": round(float(np.mean([len(p) for _, p in prompts_ld])), 1), "records": recs})
        sealed = read(seal_p)
        print(f"  [SEALED] eurlex_zero_train_label_desc: {len(recs)} cases (sha={sha[:12]})", flush=True)

    # Post-seal scoring against ALL existing sealed EUR-LEX arms
    tr_freq = Counter(lab for c in spec["train"] for lab in c.labels)
    core_labels = frozenset(k for k, v in tr_freq.items() if v / max(1, len(spec["train"])) >= 0.20)
    golds = [c.labels for c in eval_cases]

    arm_preds = {
        "zero_shot": [list(r["labels"]) for r in read(GEN_DIR / "eurlex" / "zero_shot_sealed.json")["records"]],
        "zero_train_label_desc_llm": [list(r["labels"]) for r in sealed["records"]],
        "reasoning_bank": [list(r["labels"]) for r in read(GEN_DIR / "eurlex" / "reasoning_bank_sealed.json")["records"]],
        "faithful_ace": [list(r["labels"]) for r in read(GEN_DIR / "eurlex" / "faithful_ace_sealed.json")["records"]],
        "archskill_v2": [list(r["labels"]) for r in read(GEN_DIR / "eurlex" / "archskill_v2_sealed.json")["records"]],
        "case_rag_5": [list(r["labels"]) for r in read(GEN_DIR / "eurlex" / "case_rag_5_sealed.json")["records"]],
        "direct_ridge_llm": [list(r["labels"]) for r in read(RIDGE_DIR / "eurlex" / "direct_ridge_llm_sealed.json")["records"]],
        "archskill_v4": [list(r["labels"]) for r in v4_sealed["records"]],
    }
    scored = {k: score_multilabel(p, golds, core_labels=core_labels, eval_k=5) for k, p in arm_preds.items()}

    pv = {}
    for m in ("sample_f1", "tail_f1", "p@k"):
        pv[m] = paired_bootstrap_ci([r[m] for r in scored["archskill_v4"]["per_case"]], [r[m] for r in scored["zero_train_label_desc_llm"]["per_case"]])
    ph = _holm_bonferroni([pv[m]["p_value"] for m in ("sample_f1", "tail_f1", "p@k")])
    for m, pval in zip(("sample_f1", "tail_f1", "p@k"), ph):
        pv[m]["p_holm"] = pval

    return {
        "n_eval": len(eval_cases),
        "mean_prompt_chars_label_desc": sealed.get("mean_prompt_chars", 0),
        "arms": {k: {m: scored[k][m] for m in ("micro_f1", "sample_f1", "tail_f1", "p@k")} for k in arm_preds},
        "paired_v4_vs_label_desc": pv,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part_iii2 = run_part_iii2_rule_editability_strengthening(args.workers)
    part_iii3 = run_part_iii3_eurlex_label_desc(args.workers)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "part_iii2_rule_editability": part_iii2,
        "part_iii3_eurlex_label_desc": part_iii3,
    }
    _atomic_write_json(OUT_DIR.parent / "edit_and_eurlex_rebuttal.json", summary)

    lines = [
        "# Batch 2a Targeted LLM Rebuttal Experiments: III.2 (Rule Editability Strengthening) & III.3 (EUR-LEX Label-Desc)",
        "",
        f"> Elapsed: {summary['elapsed_sec']}s. All predictions atomically `seal()`-ed before evaluation.",
        "",
        f"## III.2 Surgical Rule Editability: `A1 + Locally Routed Bulletin` & Secondary-Card (`c2`) Negative Cohort (`n={part_iii2['n_c2_secondary_hit_neg']}`)",
        "",
        "| Arm | Pos: Full Comply % `[95% CI]` | Neg: Clean Preserve % `[95% CI]` | Hard-Neg: Clean Preserve % `[95% CI]` | **`c2` Secondary-Hit Neg: No Spurious Sub % `[95% CI]`** | **`c2` Neg `F1@15` %** |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm_k, lbl in [
        ("A1_ridge_global_bulletin", "`A1` + Global 5-Rule Bulletin"),
        ("A1_ridge_locally_routed_bulletin", "**`A1` + Locally Routed Single-Rule Bulletin**"),
        ("RSME_unedited_deepseek", "`RSME` (Unedited Cards, DeepSeek)"),
        ("RSME_edited_deepseek", "**`RSME` (1-Line Card Edit, DeepSeek)**"),
        ("RSME_edited_kimi", "**`RSME` (Same 1-Line Card Edit → Unseen Kimi)**"),
    ]:
        a = part_iii2["arms"][arm_k]
        def _f(coh, met):
            c = a[coh]["ci95"][met]
            return f"{c['mean']:.1f} `[{c['lo']:.1f}, {c['hi']:.1f}]`"
        lines.append(
            f"| {lbl} | {_f('positive_trigger', 'full_compliance_pct')} | {_f('negative_unmodified', 'clean_neg_specificity_pct')} | "
            f"{_f('hard_negated', 'clean_neg_specificity_pct')} | {_f('c2_secondary_hit_neg', 'no_spurious_sub_pct')} | "
            f"{a['c2_secondary_hit_neg']['f1@15']:.2f} |"
        )
    p2 = part_iii2["paired"]
    lines += [
        "",
        f"- **Pos Full Compliance (`RSME_DS − A1_local`)**: `{p2['RSME_DS_vs_A1_local_pos_comply']['delta']:+.2f}pp` (p={p2['RSME_DS_vs_A1_local_pos_comply']['bootstrap']['p']})",
        f"- **Pos Full Compliance (`RSME_Kimi − A1_local`)**: `{p2['RSME_Kimi_vs_A1_local_pos_comply']['delta']:+.2f}pp` (p={p2['RSME_Kimi_vs_A1_local_pos_comply']['bootstrap']['p']})",
        f"- **Neg Clean Preservation (`RSME_DS − A1_local`)**: `{p2['RSME_DS_vs_A1_local_neg_clean']['delta']:+.2f}pp` (p={p2['RSME_DS_vs_A1_local_neg_clean']['bootstrap']['p']})",
        f"- **`c2` Secondary-Hit Neg `F1@15` Drift (`RSME_edit_DS − RSME_unedited_DS`)**: `{p2['RSME_DS_vs_unedited_c2neg_f1']['delta']:+.2f}pp` (p={p2['RSME_DS_vs_unedited_c2neg_f1']['bootstrap']['p']})",
        "",
        "## III.3 EUR-LEX Case-Free Zero-Train Label-Description Retriever (`n=300` Official Test)",
        "",
        "| Arm | Case-Free? | Micro-F1 (%) | Sample-F1 (%) | Tail-F1 (%) | P@5 (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ak, cf in [
        ("zero_shot", "Yes (0 train)"),
        ("zero_train_label_desc_llm", "**Yes (0 train, 100 EuroVoc defs)**"),
        ("reasoning_bank", "Yes (160 items)"),
        ("faithful_ace", "Yes (50 bullets)"),
        ("archskill_v2", "Yes (355 cards)"),
        ("case_rag_5", "No (12K raw)"),
        ("direct_ridge_llm", "Yes (78 MB matrix)"),
        ("archskill_v4", "**Yes (355 cards, RSME)**"),
    ]:
        m = part_iii3["arms"][ak]
        lines.append(f"| `{ak}` | {cf} | {m['micro_f1']:.2f} | {m['sample_f1']:.2f} | {m['tail_f1']:.2f} | {m['p@k']:.2f} |")
    pv3 = part_iii3["paired_v4_vs_label_desc"]
    lines += [
        "",
        f"- **`ArchSkill v4 (RSME) − Zero-Train Label-Desc Retriever`**: "
        f"`Sample-F1 {pv3['sample_f1']['delta']:+.2f}pp [{pv3['sample_f1']['ci_lo']:+.2f}, {pv3['sample_f1']['ci_hi']:+.2f}] (p_holm={pv3['sample_f1']['p_holm']})` | "
        f"`Tail-F1 {pv3['tail_f1']['delta']:+.2f}pp (p_holm={pv3['tail_f1']['p_holm']})` | "
        f"`P@5 {pv3['p@k']['delta']:+.2f}pp (p_holm={pv3['p@k']['p_holm']})`.",
    ]
    md = "\n".join(lines) + "\n"
    (OUT_DIR.parent / "edit_and_eurlex_rebuttal.md").write_text(md, encoding="utf-8")
    print(f"\n[BATCH 2a DONE] Report -> {OUT_DIR.parent / 'edit_and_eurlex_rebuttal.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
