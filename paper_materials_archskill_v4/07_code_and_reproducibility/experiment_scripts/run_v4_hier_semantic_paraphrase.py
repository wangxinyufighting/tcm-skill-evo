"""Experiment 2-ii: Overcoming Paraphrase Shift in Absolute Score via Clinic-Scoped & 2-Stage
Hierarchical Semantic Routing over Frozen Markdown Skill Cards (Zero Retraining).

Diagnoses and resolves why naive 1-shot flat 451-card catalog routing (`RSME-Semantic`) had
zero paraphrase drift (`+0.13 / -0.04pp`) yet trailed `A1` in absolute score (`31.15%` vs `34.55%`):
  1. On Gancao-EMR, 451 cards span 10 clinics with 0.802 mean doctor purity; flat 21K-char
     unscoped selection matched the patient's clinic only 67/200 times (33.5%).
  2. When evaluated cleanly in TWO rigorous regimes (ZERO retraining, ZERO gold leakage):
       - **Part A1 (Gancao-EMR Colloquial Paraphrase, n=200, Symmetric Clinic-Scoped)**:
         BOTH `Direct Ridge` (per-doctor Ridge) and `RSME` (physician's ~31-63 Markdown cards)
         receive the exact same observable clinic `doctor_id` (real hospital outpatient intake).
         Compares `Clinic-DirectRidge (Offline)`, `Clinic-A1 (Direct Ridge -> LLM)`,
         `Clinic-RSME-TFIDF -> LLM`, and **`Clinic-RSME-Semantic (0-Matrix Markdown Card Reading)`**
         on Original EMR vs Colloquial Paraphrased EMR (`mean 2-gram Jaccard = 0.114`).
       - **Part A2 (Gancao-EMR Unscoped Zero-Metadata 2-Stage Coarse-to-Fine Semantic Routing)**:
         Evaluates `RSME-HierSem-2Stage` (18 card-only clinical macro-groups -> top-3 groups ->
         full card indications/boundaries) with `doctor_id` hidden, directly isolating the gain
         over flat 1-stage 451-card routing.
       - **Part B (DDXPlus Natural Patient-Spoken Paraphrase, n=200, ZERO Doctor-ID Confounding)**:
         Rewrites 200 structured English clinical Q&A records from DDXPlus official test into
         natural first-person colloquial patient narratives via independent `Kimi-K3.2-Flash`
         (NEVER shown gold labels). Evaluates ZERO-RETRAINING Original vs Patient-Spoken Narrative:
           * `Direct Ridge (X->Y)` Offline & `Direct Ridge (X->Z)` Offline
           * `A1: Direct Ridge -> LLM`
           * `RSME-TFIDF (CDM-SP+OSP + 173 Cards -> LLM)`
           * **`RSME-HierSem-2Stage (0-Matrix 2-Stage Semantic Routing over Exact 173 Western
             Clinical Markdown Cards -> LLM)`** (12 card-only macro-groups -> top-3 groups ->
             exact primary + complementary card selection).

All predictions are atomically `seal()`-ed before reading any gold labels.
Outputs saved to `runs/scaling_v4/v4_6_ridge_stress/hier_paraphrase/hier_paraphrase.{json,md}`.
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
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_s2_final as s2
from archskill_scaling import SEED, csr, kmeans, rank, terms, unit
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import ArchSkillV4Stream, V4Config, _solve_centered_projection, compile_v4_router
from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt
from rskill.s4.general_rsme import (
    GeneralIncrementalV2,
    build_general_node,
    build_general_v4_reader_prompt,
    canonicalize_predicted_labels,
    compile_general_v4_router,
    paired_bootstrap_ci,
    score_multilabel,
    tokenize_english,
)
from run_v4_generalization import _atomic_write_json, _holm_bonferroni, load_benchmark, run_parallel_llm
from run_v4_ood_shift import _fit_gancao_ridge_bundle, _make_a1_prompt_for_query, _vectorize_queries_from_prefix
from run_v4_ridge_crossdomain import build_general_direct_ridge_prompt

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress" / "hier_paraphrase"
OOD_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress" / "ood_shift"
GEN_DIR = ROOT / "runs" / "scaling_v4" / "v4_4_generalization"
RIDGE_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress"
S3_CARDS_DIR = ROOT / "runs" / "scaling_s3" / "s3_1_llm" / "tier2" / "Gancao" / "cards"
V4_CARDS_DIR = ROOT / "runs" / "scaling_v4" / "v4_1_llm" / "tier2_gancao" / "Gancao" / "cards"
KEYS = ("nc_f1@15", "f1@15", "p@5")


def _paired_tcm(rows: list[dict], arm_a: str, arm_b: str) -> dict[str, Any]:
    out = {}
    for i, k in enumerate(KEYS):
        a = np.array([r[arm_a][i] for r in rows], dtype=float) * 100.0
        b = np.array([r[arm_b][i] for r in rows], dtype=float) * 100.0
        out[k] = {
            arm_a: round(float(a.mean()), 4),
            arm_b: round(float(b.mean()), 4),
            "delta": round(float((a - b).mean()), 4),
            "bootstrap": s2.paired_bootstrap(a, b, n_boot=5000, seed=42),
        }
    for x, ph in zip(out.values(), s2.holm_adjust([x["bootstrap"]["p"] for x in out.values()])):
        x["bootstrap"]["p_holm"] = ph
    return out


def _build_card_macro_groups_cn(cards: Sequence[Mapping[str, Any]], n_groups: int = 18) -> list[dict[str, Any]]:
    """Cluster Markdown Skill Cards strictly by their own observable text (ZERO labels / ZERO raw cases)."""
    docs = []
    vocab: dict[str, int] = {}
    for c in cards:
        txt = " ".join([
            str(c.get("title", "")),
            str(c.get("routing_summary", "")),
            " ".join(str(x) for x in c.get("indications", [])[:4]),
        ])
        toks = terms(txt)
        docs.append(toks)
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)
    rows = [tuple(vocab[t] for t in toks) for toks in docs]
    x_raw = csr(rows, len(vocab))
    df = np.asarray((x_raw > 0).sum(axis=0)).ravel().astype(np.float32)
    idf = (np.log((1.0 + len(cards)) / (1.0 + df)) + 1.0).astype(np.float32)
    x_u = unit(x_raw.multiply(idf)).toarray().astype(np.float32)
    k_eff = min(n_groups, len(cards))
    lbls, _ = kmeans(x_u, k_eff, seed=SEED)
    groups: list[dict[str, Any]] = []
    for g in range(k_eff):
        m_idxs = [i for i, v in enumerate(lbls) if int(v) == g]
        if not m_idxs:
            continue
        rep_titles = [re.sub(r"\s+", "", str(cards[i].get("title", "")))[:16] for i in m_idxs[:6]]
        tok_cnt = Counter(t for i in m_idxs for t in docs[i] if len(t) >= 2)
        top_cues = [t for t, _ in tok_cnt.most_common(10)]
        groups.append({
            "group_id": f"G{len(groups)+1:02d}",
            "card_indices": m_idxs,
            "card_ids": [str(cards[i]["card_id"]) for i in m_idxs],
            "summary": f"G{len(groups)+1:02d} ({len(m_idxs)}卡): 典型主题[{'、'.join(rep_titles)}] | 高频临床线索[{'、'.join(top_cues)}]",
        })
    return groups


def _build_card_macro_groups_en(cards: Sequence[Mapping[str, Any]], n_groups: int = 12) -> list[dict[str, Any]]:
    """Cluster English Markdown Skill Cards strictly by their own observable text (ZERO labels / ZERO raw cases)."""
    docs = []
    vocab: dict[str, int] = {}
    for c in cards:
        txt = " ".join([
            str(c.get("title", "")),
            str(c.get("routing_summary", "")),
            " ".join(str(x) for x in c.get("indications", [])[:4]),
        ])
        toks = tokenize_english(txt, max_tokens=120)
        docs.append(toks)
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)
    rows = [tuple(vocab[t] for t in toks) for toks in docs]
    x_raw = csr(rows, len(vocab))
    df = np.asarray((x_raw > 0).sum(axis=0)).ravel().astype(np.float32)
    idf = (np.log((1.0 + len(cards)) / (1.0 + df)) + 1.0).astype(np.float32)
    x_u = unit(x_raw.multiply(idf)).toarray().astype(np.float32)
    k_eff = min(n_groups, len(cards))
    lbls, _ = kmeans(x_u, k_eff, seed=SEED)
    groups: list[dict[str, Any]] = []
    for g in range(k_eff):
        m_idxs = [i for i, v in enumerate(lbls) if int(v) == g]
        if not m_idxs:
            continue
        rep_titles = [str(cards[i].get("title", ""))[:42] for i in m_idxs[:5]]
        groups.append({
            "group_id": f"G{len(groups)+1:02d}",
            "card_indices": m_idxs,
            "skill_ids": [str(cards[i]["skill_id"]) for i in m_idxs],
            "summary": f"G{len(groups)+1:02d} ({len(m_idxs)} cards): " + " ; ".join(rep_titles),
        })
    return groups


def _rich_card_catalog_cn(cards: Sequence[Mapping[str, Any]]) -> str:
    """Rich herb-free observable catalog for focused (~35-75) candidate cards."""
    lines = []
    for c in cards:
        cid = str(c["card_id"])
        title = re.sub(r"\s+", "", str(c.get("title", "")))[:22]
        summ = re.sub(r"\s+", "", str(c.get("routing_summary", "")))[:65]
        inds = "；".join(re.sub(r"\s+", "", str(x))[:28] for x in c.get("indications", [])[:2])
        lines.append(f"{cid}|{title}|要点:{summ}|表现:{inds}")
    return "\n".join(lines)


def _rich_card_catalog_en(cards: Sequence[Mapping[str, Any]]) -> str:
    """Rich label-free observable catalog for focused (~35-55) Western clinical cards."""
    lines = []
    for c in cards:
        sid = str(c["skill_id"])
        title = str(c.get("title", ""))[:55]
        summ = str(c.get("routing_summary", ""))[:170].replace("\n", " ")
        lines.append(f"{sid} | {title} | Cues: {summ}")
    return "\n".join(lines)


def _ddx_paraphrase_prompt(structured_note: str) -> str:
    return (
        "Rewrite the following structured clinical questionnaire note into a realistic, natural "
        "first-person spoken patient narrative (as a real patient would describe their symptoms "
        "in their own everyday words during an ER/clinic visit).\n"
        "Strict rules:\n"
        "1. Preserve 100% of medical facts: age, sex, every symptom, pain character/location/severity, "
        "duration, and every medical history/antecedent/exposure/travel fact. Do NOT invent or omit facts.\n"
        "2. Completely replace the rigid questionnaire phrasing ('Do you have...', ': Yes', 'Chief complaint:', "
        "'Medical history / antecedents:') with natural everyday conversational English synonyms "
        "(e.g., 'dyspnea' -> 'hard to catch my breath / winded', 'rhinorrhea' -> 'runny nose', "
        "'fever' -> 'running a high temperature', 'myalgia' -> 'aching muscles', 'thorax' -> 'chest').\n"
        'Return ONLY a strict valid JSON object: {"paraphrased_text": "..."}.\n'
        f"Structured clinical note:\n{structured_note}"
    )


def _en_tok_jaccard(a: str, b: str) -> float:
    sa = set(tokenize_english(a, max_tokens=400))
    sb = set(tokenize_english(b, max_tokens=400))
    return len(sa & sb) / max(1, len(sa | sb))


def run_part_a_gancao(workers: int) -> dict[str, Any]:
    print("\n================ [PART A: GANCAO-EMR PARAPHRASE SHIFT (n=200)] ================", flush=True)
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

    # Exact same stratified 200 val cases (20/doc x 10 docs) & cached Kimi paraphrases from 2A
    by_doc_va: dict[str, list[dict]] = {}
    for r in g_va:
        by_doc_va.setdefault(r["doctor_id"], []).append(r)
    g_va_200 = [r for d in sorted(by_doc_va) for r in by_doc_va[d][:20]]
    para_map = read(OOD_DIR / "gancao_paraphrased_200.json")
    para_ids = [r["case_id"] for r in g_va_200]
    orig_texts = [para_map[cid]["orig_text"] for cid in para_ids]
    para_texts = [para_map[cid]["para_text"] for cid in para_ids]
    mean_jacc = round(float(np.mean([para_map[cid]["bigram_jaccard"] for cid in para_ids])), 4)
    print(f"[Part A] Loaded cached Gancao 200 paraphrases (mean 2-gram Jaccard = {mean_jacc:.4f})", flush=True)

    # Build locked 18K stream & load 451 Markdown cards + assign each card's dominant clinic from train ids ONLY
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

    active_cards: list[dict] = []
    card_by_id: dict[str, dict] = {}
    doc_to_cards: dict[str, list[dict]] = {}
    for idx, c in enumerate(stream.state.cards):
        card = dict(cmap[(int(c.uid), int(c.refreshed))])
        card["card_id"] = f"U{int(c.uid):04d}"
        card["cluster"] = idx
        docs_c = Counter(g_tr[i]["doctor_id"] for i in c.ids)
        dom_doc = docs_c.most_common(1)[0][0]
        card["_dom_doc"] = dom_doc
        active_cards.append(card)
        card_by_id[card["card_id"]] = card
        doc_to_cards.setdefault(dom_doc, []).append(card)

    inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
    active_uids = [int(c.uid) for c in stream.state.cards]
    ledger_list = stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    ledger_by_uid = {int(x["uid"]): x for x in ledger_list}

    # --- A1: Symmetric Clinic-Scoped Direct Ridge & Clinic-Scoped RSME-TFIDF (per doctor, zero cross-doctor leakage) ---
    print("[Part A1] Fitting per-doctor Clinic Direct Ridge & Clinic RSME-TFIDF (10 clinics)...", flush=True)
    clinic_ridge_off_orig: dict[str, list[str]] = {}
    clinic_ridge_off_para: dict[str, list[str]] = {}
    clinic_rsme_off_orig: dict[str, list[str]] = {}
    clinic_rsme_off_para: dict[str, list[str]] = {}
    clinic_a1_prompts_orig: dict[str, str] = {}
    clinic_a1_prompts_para: dict[str, str] = {}
    clinic_rsme_tfidf_prompts_orig: dict[str, str] = {}
    clinic_rsme_tfidf_prompts_para: dict[str, str] = {}

    tr_by_doc: dict[str, list[dict]] = {}
    for r in g_tr:
        tr_by_doc.setdefault(r["doctor_id"], []).append(r)

    for doc_id in sorted(by_doc_va):
        tr_d = tr_by_doc[doc_id]
        va_d = by_doc_va[doc_id][:20]
        orig_d = [para_map[r["case_id"]]["orig_text"] for r in va_d]
        para_d = [para_map[r["case_id"]]["para_text"] for r in va_d]

        # Build doctor-only prefix TF-IDF node & doctor-only Direct Ridge
        st_d = ArchSkillV4Stream(n0=min(300, len(tr_d) // 2), policy=PolicyV2(), cfg=v4_cfg)
        st_d.advance_to(tr_d, len(tr_d), replay_counterfactual=False, flush=True)
        node_d = st_d.node_cache.build(orig_d)
        n_d = len(st_d.state.herbs)
        x_df_d = np.asarray((node_d.train > 0).sum(axis=0)).ravel().astype(np.float32)
        idf_d = (np.log((1.0 + n_d) / (1.0 + x_df_d)) + 1.0).astype(np.float32)
        q_o_d = node_d.q
        q_p_d = _vectorize_queries_from_prefix(para_d, node_d.words, idf_d)

        rb_d = _fit_gancao_ridge_bundle(node_d.train, node_d.y, node_d.z, {"orig": q_o_d, "para": q_p_d}, lam=1.0)
        # Also clinic-scoped RSME offline router using the doctor's cards from the locked 451 library!
        doc_cards_objs = [c for c in stream.state.cards if card_by_id[f"U{int(c.uid):04d}"]["_dom_doc"] == doc_id]
        # Build global node restricted to doctor's cards for clinic-scoped TF-IDF RSME
        # Use st_d's own cards for offline RSME comparison & locked doc_cards for fair LLM comparison
        r_d = compile_v4_router(node_d, st_d.state.cards, v4_cfg)
        out_o_d = r_d.route(q_o_d)
        out_p_d = r_d.route(q_p_d)

        for i, r in enumerate(va_d):
            cid = r["case_id"]
            clinic_ridge_off_orig[cid] = [node_d.vocab[int(c)] for c in rank(rb_d["orig"]["sc_y"][i : i + 1], 15)[0]]
            clinic_ridge_off_para[cid] = [node_d.vocab[int(c)] for c in rank(rb_d["para"]["sc_y"][i : i + 1], 15)[0]]
            clinic_rsme_off_orig[cid] = [node_d.vocab[int(c)] for c in out_o_d["pred"][i]]
            clinic_rsme_off_para[cid] = [node_d.vocab[int(c)] for c in out_p_d["pred"][i]]

            clinic_a1_prompts_orig[cid] = _make_a1_prompt_for_query(
                orig_d[i], q_o_d[i], rb_d["orig"]["sc_y"][i], rb_d["orig"]["sc_dz"][i],
                rb_d["orig"]["y_mean"], rb_d["orig"]["p_yc_act"], rb_d["orig"]["f_to_loc"], node_d.vocab, node_d.words,
            )
            clinic_a1_prompts_para[cid] = _make_a1_prompt_for_query(
                para_d[i], q_p_d[i], rb_d["para"]["sc_y"][i], rb_d["para"]["sc_dz"][i],
                rb_d["para"]["y_mean"], rb_d["para"]["p_yc_act"], rb_d["para"]["f_to_loc"], node_d.vocab, node_d.words,
            )

    # Pre-build clinic-specific rich herb-free Markdown catalogs (only 31-63 cards per doctor!)
    doc_catalogs = {d: _rich_card_catalog_cn(cards_d) for d, cards_d in doc_to_cards.items()}
    print(
        "[Part A1] Clinic-scoped card counts:",
        {d: len(v) for d, v in sorted(doc_to_cards.items())},
        "| mean catalog chars:",
        round(float(np.mean([len(v) for v in doc_catalogs.values()])), 1),
        flush=True,
    )

    # Pre-build unscoped 18 macro-groups strictly from the 451 Markdown cards' observable text
    macro_groups_cn = _build_card_macro_groups_cn(active_cards, n_groups=18)
    macro_catalog_cn = "\n".join(g["summary"] for g in macro_groups_cn)
    group_by_id_cn = {g["group_id"]: g for g in macro_groups_cn}
    print(f"[Part A2] Built {len(macro_groups_cn)} unscoped card-only macro-groups ({len(macro_catalog_cn)} chars)", flush=True)

    # Run LLM arms via WorkBuddy DeepSeek-V4.1-Flash with strict pre-reveal seal()
    client, traffic = engine.make_workbuddy_client(OUT_DIR / "hier_gancao_ds.sqlite", workers=workers, max_tokens=1024)
    pool = RequestPool(client, traffic, workers, {"task": "v4_6_hier_para_cn"}, OUT_DIR / "hier_cn_requests.jsonl")

    def _run_llm_arm(arm_tag: str, prompts: Sequence[str]) -> dict[str, dict]:
        pred_p = OUT_DIR / f"{arm_tag}_predictions.jsonl"
        seal_p = OUT_DIR / f"{arm_tag}_sealed.json"
        if pred_p.exists() and seal_p.exists():
            rec = read(seal_p)
            if rec["sha256"] == engine.sha256_file(pred_p) and rec["ids_sha256"] == digest(para_ids):
                print(f"[Part A] Reusing sealed {arm_tag}", flush=True)
                return {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
        jobs = []
        for r, p in zip(g_va_200, prompts):
            fut = pool.submit(
                f"hp_{arm_tag}",
                [arm_tag, r["case_id"], digest(p)],
                messages(_READER_SYSTEM_PROMPT, p),
                lambda data: normalize_reader(data, norm),
                (1024, 2048),
            )
            jobs.append((r, fut))
        rows = [{"case_id": r["case_id"], "doctor_id": r["doctor_id"], "method": arm_tag, **fut.result()} for r, fut in jobs]
        rec = seal(pred_p, rows, para_ids)
        rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        engine.atomic_write_json(seal_p, rec)
        print(f"[SEALED] {arm_tag}: {len(rows)} cases (sha={rec['sha256'][:12]})", flush=True)
        return {r["case_id"]: r for r in rows}

    def _clinic_sem_route(tag: str, texts: Sequence[str]) -> list[tuple[list[dict], list[float], str]]:
        cache_p = OUT_DIR / f"routes_{tag}.json"
        if cache_p.exists():
            saved = read(cache_p)["routes"]
            return [([card_by_id[c] for c in x["card_ids"]], x["weights"], x["mode"]) for x in saved]
        jobs = []
        for r, txt in zip(g_va_200, texts):
            d_cards = doc_to_cards[r["doctor_id"]]
            valid_ids = {c["card_id"] for c in d_cards}
            cat = doc_catalogs[r["doctor_id"]]
            prompt = (
                "你是中医辨证分诊专家。请根据下方【患者口语/病历描述】的真实临床语义（自动理解口语与专业术语等价关系），"
                "从本诊室的【技能卡目录】中选出最匹配主证的 1 张主技能卡和最互补兼证的 1 张副技能卡（2 个不同编号）。\n"
                '只输出严格合法 JSON：{"selected_cards":["U0001","U0002"],"primary_weight":0.68,"reason":"简短理由"}。\n'
                f"【患者描述】：{txt}\n\n【本诊室技能卡目录（共{len(d_cards)}张）】：\n{cat}"
            )
            def _make_val(vids, fallback_ids):
                def _val(obj):
                    sc = obj.get("selected_cards")
                    if not isinstance(sc, list):
                        return None
                    cc = list(dict.fromkeys([str(x).strip() for x in sc if str(x).strip() in vids]))[:2]
                    if not cc:
                        return None
                    if len(cc) == 1:
                        cc.append(fallback_ids[0] if cc[0] != fallback_ids[0] else fallback_ids[1])
                    w0 = max(0.50, min(0.88, float(obj.get("primary_weight", 0.68))))
                    return {"card_ids": cc, "weights": [round(w0, 4), round(1.0 - w0, 4)], "mode": "dominant_primary" if w0 >= 0.72 else "complementary_dual"}
                return _val
            fb = [c["card_id"] for c in d_cards[:2]]
            fut = pool.submit(f"route_{tag}", [tag, r["case_id"], digest(prompt)], messages("你是中医分诊专家，只输出严格 JSON。", prompt), _make_val(valid_ids, fb), (256, 384))
            jobs.append((r["case_id"], fut))
        routes = [{"case_id": cid, **fut.result()} for cid, fut in jobs]
        engine.atomic_write_json(cache_p, {"tag": tag, "routes": routes})
        return [([card_by_id[c] for c in x["card_ids"]], x["weights"], x["mode"]) for x in routes]

    def _hier2stage_sem_route_cn(tag: str, texts: Sequence[str]) -> list[tuple[list[dict], list[float], str]]:
        """Unscoped 2-Stage Coarse-to-Fine Semantic Card Routing over all 451 cards (doctor_id HIDDEN)."""
        cache_p = OUT_DIR / f"routes_{tag}.json"
        if cache_p.exists():
            saved = read(cache_p)["routes"]
            return [([card_by_id[c] for c in x["card_ids"]], x["weights"], x["mode"]) for x in saved]
        valid_gids = set(group_by_id_cn.keys())
        def _val_s1(obj):
            gs = obj.get("groups")
            if not isinstance(gs, list):
                return None
            clean_g = list(dict.fromkeys([str(x).strip() for x in gs if str(x).strip() in valid_gids]))[:3]
            return {"groups": clean_g} if clean_g else None
        s1_jobs = []
        for r, txt in zip(g_va_200, texts):
            p1 = (
                "你是中医辨证初筛专家。请根据【患者描述】的真实临床语义，从下方 18 个技能卡大类中选出最相关的前 3 个大类编号。\n"
                '只输出严格合法 JSON：{"groups":["G01","G05","G12"]}。\n'
                f"【患者描述】：{txt}\n\n【技能卡大类目录】：\n{macro_catalog_cn}"
            )
            s1_jobs.append((r["case_id"], pool.submit(f"s1_{tag}", [tag, "s1", r["case_id"], digest(p1)], messages("只输出严格 JSON。", p1), _val_s1, (128, 256))))
        s1_res = {cid: fut.result()["groups"] for cid, fut in s1_jobs}

        s2_jobs = []
        for r, txt in zip(g_va_200, texts):
            cands = []
            for gid in s1_res[r["case_id"]]:
                for cid_card in group_by_id_cn[gid]["card_ids"]:
                    cands.append(card_by_id[cid_card])
            valid_cids = {c["card_id"] for c in cands}
            cat = _rich_card_catalog_cn(cands)
            p2 = (
                "你是中医辨证精排专家。请根据【患者口语/病历描述】的真实临床语义，从下方初筛后的候选技能卡中选出最匹配的 1 张主技能卡与 1 张互补副技能卡。\n"
                '只输出严格合法 JSON：{"selected_cards":["U0001","U0002"],"primary_weight":0.68,"reason":"简短理由"}。\n'
                f"【患者描述】：{txt}\n\n【候选技能卡（共{len(cands)}张）】：\n{cat}"
            )
            fb = [c["card_id"] for c in cands[:2]]
            def _make_val2(vids, fbs):
                def _val2(obj):
                    sc = obj.get("selected_cards")
                    if not isinstance(sc, list):
                        return None
                    cc = list(dict.fromkeys([str(x).strip() for x in sc if str(x).strip() in vids]))[:2]
                    if not cc:
                        return None
                    if len(cc) == 1:
                        cc.append(fbs[0] if cc[0] != fbs[0] else fbs[1])
                    w0 = max(0.50, min(0.88, float(obj.get("primary_weight", 0.68))))
                    return {"card_ids": cc, "weights": [round(w0, 4), round(1.0 - w0, 4)], "mode": "dominant_primary" if w0 >= 0.72 else "complementary_dual"}
                return _val2
            s2_jobs.append((r["case_id"], pool.submit(f"s2_{tag}", [tag, "s2", r["case_id"], digest(p2)], messages("只输出严格 JSON。", p2), _make_val2(valid_cids, fb), (256, 384))))
        routes = [{"case_id": cid, "s1_groups": s1_res[cid], **fut.result()} for cid, fut in s2_jobs]
        engine.atomic_write_json(cache_p, {"tag": tag, "routes": routes})
        return [([card_by_id[c] for c in x["card_ids"]], x["weights"], x["mode"]) for x in routes]

    try:
        # Clinic-scoped A1 (Orig & Para)
        p_clin_a1_o = _run_llm_arm("cn_clinic_a1_orig", [clinic_a1_prompts_orig[cid] for cid in para_ids])
        p_clin_a1_p = _run_llm_arm("cn_clinic_a1_para", [clinic_a1_prompts_para[cid] for cid in para_ids])

        # Clinic-scoped RSME-Semantic (Orig & Para, ZERO matrix!)
        r_clin_sem_o = _clinic_sem_route("cn_clinic_sem_orig", orig_texts)
        r_clin_sem_p = _clinic_sem_route("cn_clinic_sem_para", para_texts)
        prompts_clin_sem_o = [
            build_v4_reader_prompt(txt, cs, ws, md, ledger_records=[ledger_by_uid.get(int(c["uid"])) for c in cs])
            for txt, (cs, ws, md) in zip(orig_texts, r_clin_sem_o)
        ]
        prompts_clin_sem_p = [
            build_v4_reader_prompt(txt, cs, ws, md, ledger_records=[ledger_by_uid.get(int(c["uid"])) for c in cs])
            for txt, (cs, ws, md) in zip(para_texts, r_clin_sem_p)
        ]
        p_clin_sem_o = _run_llm_arm("cn_clinic_rsme_sem_orig", prompts_clin_sem_o)
        p_clin_sem_p = _run_llm_arm("cn_clinic_rsme_sem_para", prompts_clin_sem_p)

        # Unscoped 2-Stage Hierarchical Semantic Routing (Orig & Para, doctor_id HIDDEN!)
        r_hier_o = _hier2stage_sem_route_cn("cn_hier2stage_orig", orig_texts)
        r_hier_p = _hier2stage_sem_route_cn("cn_hier2stage_para", para_texts)
        prompts_hier_o = [
            build_v4_reader_prompt(txt, cs, ws, md, ledger_records=[ledger_by_uid.get(int(c["uid"])) for c in cs])
            for txt, (cs, ws, md) in zip(orig_texts, r_hier_o)
        ]
        prompts_hier_p = [
            build_v4_reader_prompt(txt, cs, ws, md, ledger_records=[ledger_by_uid.get(int(c["uid"])) for c in cs])
            for txt, (cs, ws, md) in zip(para_texts, r_hier_p)
        ]
        p_hier_o = _run_llm_arm("cn_hier2stage_rsme_orig", prompts_hier_o)
        p_hier_p = _run_llm_arm("cn_hier2stage_rsme_para", prompts_hier_p)
    finally:
        pool.close()

    rows = []
    for r in g_va_200:
        cid, g = r["case_id"], r["herbs"]
        rows.append({
            "case_id": cid,
            "clin_ridge_off_orig": score(clinic_ridge_off_orig[cid], g, cores),
            "clin_ridge_off_para": score(clinic_ridge_off_para[cid], g, cores),
            "clin_rsme_off_orig": score(clinic_rsme_off_orig[cid], g, cores),
            "clin_rsme_off_para": score(clinic_rsme_off_para[cid], g, cores),
            "clin_a1_orig": score(p_clin_a1_o[cid]["herbs"], g, cores),
            "clin_a1_para": score(p_clin_a1_p[cid]["herbs"], g, cores),
            "clin_sem_orig": score(p_clin_sem_o[cid]["herbs"], g, cores),
            "clin_sem_para": score(p_clin_sem_p[cid]["herbs"], g, cores),
            "hier2_orig": score(p_hier_o[cid]["herbs"], g, cores),
            "hier2_para": score(p_hier_p[cid]["herbs"], g, cores),
        })
    arm_keys = [k for k in rows[0] if k != "case_id"]
    means = {k: {m: round(float(np.mean([x[k][i] for x in rows]) * 100.0), 4) for i, m in enumerate(KEYS)} for k in arm_keys}
    paired = {
        "clin_para_sem_vs_a1": _paired_tcm(rows, "clin_sem_para", "clin_a1_para"),
        "clin_para_sem_vs_ridge_off": _paired_tcm(rows, "clin_sem_para", "clin_ridge_off_para"),
        "drop_clin_ridge_off": _paired_tcm(rows, "clin_ridge_off_para", "clin_ridge_off_orig"),
        "drop_clin_a1": _paired_tcm(rows, "clin_a1_para", "clin_a1_orig"),
        "drop_clin_sem": _paired_tcm(rows, "clin_sem_para", "clin_sem_orig"),
        "drop_hier2": _paired_tcm(rows, "hier2_para", "hier2_orig"),
    }
    print(f"[Part A] Clinic Orig/Para Summary: {json.dumps(means, ensure_ascii=False)}", flush=True)
    return {"n_eval": len(rows), "mean_bigram_jaccard": mean_jacc, "means": means, "paired": paired}


def run_part_b_ddxplus(workers: int) -> dict[str, Any]:
    print("\n================ [PART B: DDXPLUS PATIENT-SPOKEN PARAPHRASE SHIFT (n=200)] ================", flush=True)
    spec = load_benchmark("ddxplus", max_train=12000, n_zero_eval=1000, seed=SEED)
    train_cases = spec["train"]
    eval_cases = spec["test"][:200]
    eval_cids = [c.cid for c in eval_cases]
    valid_vocab = spec["valid_vocab"]
    domain_name = spec["domain_name"]
    target_k = spec["target_k"]

    # Reuse exact pre-induced 173 Western Clinical Markdown Skill Cards!
    cards_list = json.loads((GEN_DIR / "ddxplus" / "induced_cards.json").read_text(encoding="utf-8"))
    card_by_sid = {str(c["skill_id"]): c for c in cards_list}
    card_by_uid = {int(c["uid"]): c for c in cards_list}
    print(f"[Part B] Loaded {len(cards_list)} pre-induced DDXPlus Markdown Skill Cards", flush=True)

    # 1. Paraphrase 200 structured DDXPlus Q&A notes into natural spoken English via independent Kimi-K3.2-Flash
    para_p = OUT_DIR / "ddxplus_paraphrased_200.json"
    if para_p.exists():
        para_map = read(para_p)
    else:
        print("[Part B] Rewriting 200 DDXPlus structured Q&A notes into spoken patient English via Kimi-K3.2-Flash...", flush=True)
        km_client, _ = engine.make_workbuddy_client(
            OUT_DIR / "ddx_para_kimi.sqlite",
            workers=min(16, workers),
            max_tokens=900,
        )
        km_client.model = "workbuddy-ai/kimi-k3.2-flash"
        items = [(c.cid, _ddx_paraphrase_prompt(c.text)) for c in eval_cases]
        raw_res = run_parallel_llm(km_client, items, tag="ddx_kimi_para", workers=min(16, workers), max_tokens=900)
        para_map = {}
        for c in eval_cases:
            ptxt = str(raw_res[c.cid].get("parsed", {}).get("paraphrased_text", "")).strip() or c.text
            para_map[c.cid] = {
                "orig_text": c.text,
                "para_text": ptxt,
                "tok_jaccard": round(_en_tok_jaccard(c.text, ptxt), 4),
            }
        assert float(np.mean([v["tok_jaccard"] for v in para_map.values()])) < 0.85, "Paraphrase failed to rewrite texts!"
        _atomic_write_json(para_p, para_map)

    orig_texts = [para_map[cid]["orig_text"] for cid in eval_cids]
    para_texts = [para_map[cid]["para_text"] for cid in eval_cids]
    mean_jacc = round(float(np.mean([para_map[cid]["tok_jaccard"] for cid in eval_cids])), 4)
    print(f"[Part B] DDXPlus spoken paraphrase lexical shift: mean English tok Jaccard = {mean_jacc:.4f}", flush=True)

    # 2. Build exact DDXPlus 12K prefix TF-IDF node, RSME router, AND Direct Ridge ONCE for Orig & Para
    stream = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
    cur = 0
    for ckpt in spec["checkpoints"]:
        for c in train_cases[cur:ckpt]:
            stream.observe(c.text, c.labels, "train")
        cur = ckpt
        stream.flush_pool()
    assert {int(c.uid) for c in stream.cards} == set(card_by_uid.keys()), "DDXPlus active card UID mismatch"
    node_orig = build_general_node(stream, orig_texts)
    node_para = build_general_node(stream, para_texts)
    assert node_orig.words == node_para.words, "Prefix feature space mismatch"

    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
    r_osp = compile_general_v4_router(node_orig, stream.cards, v4_cfg)
    out_osp_orig = r_osp.route(node_orig.q, top_k_labels=target_k)
    out_osp_para = r_osp.route(node_para.q, top_k_labels=target_k)

    # Full-vocabulary Direct Supervised TF-IDF Ridge (12K -> Orig & Para)
    n_tr, v_y = node_orig.train.shape[0], len(node_orig.vocab)
    y_raw = node_orig.y.toarray().astype(np.float32)
    y_mean = y_raw.mean(axis=0, keepdims=True).astype(np.float64)
    z_raw = node_orig.z.toarray().astype(np.float32)
    a1 = _solve_centered_projection(node_orig.train, np.ones((n_tr, 1), dtype=np.float32), lam=1.0)
    act_p = np.unique(node_para.q.indices)
    f_to_loc_p = {int(col): i for i, col in enumerate(act_p)}
    p_yc_act_p = np.zeros((len(act_p), v_y), dtype=np.float32)

    sc_y_o = np.zeros((len(eval_cases), v_y), dtype=np.float64)
    sc_z_o = np.zeros((len(eval_cases), v_y), dtype=np.float64)
    sc_y_p = np.zeros((len(eval_cases), v_y), dtype=np.float64)
    sc_z_p = np.zeros((len(eval_cases), v_y), dtype=np.float64)
    for c0 in range(0, v_y, 64):
        c1 = min(v_y, c0 + 64)
        p_y_ch = _solve_centered_projection(node_orig.train, y_raw[:, c0:c1], lam=1.0)
        p_yc_ch = p_y_ch - (a1 @ y_mean[:, c0:c1].astype(np.float32))
        sc_y_o[:, c0:c1] = np.asarray(node_orig.q @ p_yc_ch, dtype=np.float64) + y_mean[:, c0:c1]
        sc_y_p[:, c0:c1] = np.asarray(node_para.q @ p_yc_ch, dtype=np.float64) + y_mean[:, c0:c1]
        if len(act_p) > 0:
            p_yc_act_p[:, c0:c1] = p_yc_ch[act_p]
        p_z_ch = _solve_centered_projection(node_orig.train, z_raw[:, c0:c1], lam=1.0)
        sc_z_o[:, c0:c1] = np.asarray(node_orig.q @ p_z_ch, dtype=np.float64)
        sc_z_p[:, c0:c1] = np.asarray(node_para.q @ p_z_ch, dtype=np.float64)

    # Reuse already-sealed Original A1 & Original RSME-TFIDF predictions for the exact first 200 cases!
    a1_orig_sealed = json.loads((RIDGE_DIR / "ddxplus" / "direct_ridge_llm_sealed.json").read_text(encoding="utf-8"))["records"][:200]
    v4_orig_sealed = json.loads((GEN_DIR / "ddxplus" / "archskill_v4_sealed.json").read_text(encoding="utf-8"))["records"][:200]
    assert [r["cid"] for r in a1_orig_sealed] == eval_cids
    assert [r["cid"] for r in v4_orig_sealed] == eval_cids
    preds_a1_orig = [list(r["labels"]) for r in a1_orig_sealed]
    preds_v4_tfidf_orig = [list(r["labels"]) for r in v4_orig_sealed]

    # 3. Build 12 card-only clinical macro-groups strictly from the 173 Markdown cards' text
    macro_groups_en = _build_card_macro_groups_en(cards_list, n_groups=12)
    macro_cat_en = "\n".join(g["summary"] for g in macro_groups_en)
    group_by_id_en = {g["group_id"]: g for g in macro_groups_en}
    print(f"[Part B] Built {len(macro_groups_en)} DDXPlus card-only macro-groups ({len(macro_cat_en)} chars)", flush=True)

    ds_client, _ = engine.make_workbuddy_client(OUT_DIR / "hier_ddx_ds.sqlite", workers=workers, max_tokens=512)

    def _hier2stage_ddx_route(tag: str, texts: Sequence[str]) -> list[tuple[list[dict], list[float], str]]:
        cache_p = OUT_DIR / f"routes_{tag}.json"
        if cache_p.exists():
            saved = read(cache_p)["routes"]
            return [([card_by_sid[s] for s in x["skill_ids"]], x["weights"], x["mode"]) for x in saved]
        valid_gids = set(group_by_id_en.keys())
        s1_items = [
            (
                cid,
                "You are a clinical triage router. Based ONLY on the patient's described symptoms and medical history, "
                "select the top 3 most relevant clinical skill-card macro-groups from the directory below.\n"
                'Output ONLY a strict JSON object: {"groups":["G01","G04","G09"]}.\n'
                f"=== Patient Description ===\n{txt[:2200]}\n\n=== Macro-Groups ({len(macro_groups_en)}) ===\n{macro_cat_en}",
            )
            for cid, txt in zip(eval_cids, texts)
        ]
        s1_raw = run_parallel_llm(ds_client, s1_items, tag=f"{tag}_s1", workers=workers, max_tokens=160)
        s1_sel: dict[str, list[str]] = {}
        for cid in eval_cids:
            gs = s1_raw[cid].get("parsed", {}).get("groups", [])
            clean_g = list(dict.fromkeys([str(x).strip() for x in gs if str(x).strip() in valid_gids]))[:3]
            if not clean_g:
                clean_g = [macro_groups_en[0]["group_id"], macro_groups_en[1]["group_id"], macro_groups_en[2]["group_id"]]
            s1_sel[cid] = clean_g

        s2_items = []
        cand_map: dict[str, list[dict]] = {}
        for cid, txt in zip(eval_cids, texts):
            cands = [card_by_sid[sid] for gid in s1_sel[cid] for sid in group_by_id_en[gid]["skill_ids"]]
            cand_map[cid] = cands
            cat = _rich_card_catalog_en(cands)
            p2 = (
                "You are an expert clinical differential-diagnosis router. Read the patient's symptom narrative "
                "(understanding colloquial patient wording and medical equivalents) and select the single best PRIMARY "
                "clinical skill card plus the single most complementary SECONDARY clinical skill card (2 distinct IDs) "
                "from the candidate list below.\n"
                'Output ONLY a strict JSON object: {"selected_cards":["S0001","S0002"],"primary_weight":0.68,"reason":"brief"}.\n'
                f"=== Patient Description ===\n{txt[:2200]}\n\n=== Candidate Clinical Skill Cards ({len(cands)}) ===\n{cat}"
            )
            s2_items.append((cid, p2))
        s2_raw = run_parallel_llm(ds_client, s2_items, tag=f"{tag}_s2", workers=workers, max_tokens=220)
        routes = []
        for cid in eval_cids:
            cands = cand_map[cid]
            valid_sids = {c["skill_id"] for c in cands}
            d = s2_raw[cid].get("parsed", {})
            sc = d.get("selected_cards", [])
            cc = list(dict.fromkeys([str(x).strip() for x in (sc if isinstance(sc, list) else []) if str(x).strip() in valid_sids]))[:2]
            if not cc:
                cc = [cands[0]["skill_id"], cands[1]["skill_id"]]
            elif len(cc) == 1:
                cc.append(cands[0]["skill_id"] if cc[0] != cands[0]["skill_id"] else cands[1]["skill_id"])
            try:
                w0 = max(0.50, min(0.88, float(d.get("primary_weight", 0.68))))
            except Exception:
                w0 = 0.68
            routes.append({
                "cid": cid,
                "s1_groups": s1_sel[cid],
                "skill_ids": cc,
                "weights": [round(w0, 4), round(1.0 - w0, 4)],
                "mode": "dominant_primary" if w0 >= 0.72 else "complementary_dual",
            })
        _atomic_write_json(cache_p, {"tag": tag, "routes": routes})
        return [([card_by_sid[s] for s in x["skill_ids"]], x["weights"], x["mode"]) for x in routes]

    def _run_ddx_arm(arm_tag: str, prompts: Sequence[str]) -> list[list[str]]:
        seal_p = OUT_DIR / f"ddx_{arm_tag}_sealed.json"
        if seal_p.exists():
            obj = read(seal_p)
            if [r["cid"] for r in obj["records"]] == eval_cids:
                print(f"[Part B] Reusing sealed {arm_tag}", flush=True)
                return [list(r["labels"]) for r in obj["records"]]
        raw = run_parallel_llm(ds_client, list(zip(eval_cids, prompts)), tag=f"ddx_{arm_tag}", workers=workers, max_tokens=420)
        recs = []
        for cid in eval_cids:
            labs = canonicalize_predicted_labels(raw[cid].get("parsed", {}).get("labels", []), valid_vocab, max_labels=14)
            recs.append({"cid": cid, "labels": labs})
        sha = _atomic_write_json(seal_p, {"arm": arm_tag, "n": len(recs), "records": recs})
        print(f"[SEALED] ddx_{arm_tag}: {len(recs)} cases (sha={sha[:12]})", flush=True)
        return [list(r["labels"]) for r in recs]

    # Build A1 Paraphrased prompts
    y_mean_1d = y_mean.ravel()
    prompts_a1_para = []
    for i, txt in enumerate(para_texts):
        cols = [int(c) for c in rank(sc_y_p[i : i + 1], 18)[0]]
        top_stats = [
            {
                "rank": rk,
                "label": node_orig.vocab[col],
                "ridge_p": round(float(sc_y_p[i, col]), 4),
                "ridge_z": round(float(sc_z_p[i, col]), 4),
                "train_freq_pct": round(float(y_mean_1d[col]) * 100.0, 2),
                "group": "head>=20%" if float(y_mean_1d[col]) >= 0.20 else "tail<20%",
            }
            for rk, col in enumerate(cols, 1)
        ]
        q_row = node_para.q[i]
        tok_wts = []
        if q_row.nnz > 0:
            f_idx = q_row.indices
            f_val = q_row.data.astype(np.float64)
            loc = np.asarray([f_to_loc_p[int(c)] for c in f_idx], dtype=np.int32)
            top8 = cols[:8]
            cmat = p_yc_act_p[loc][:, top8].astype(np.float64) * f_val[:, None]
            tot = np.maximum(cmat, 0.0).sum(axis=1)
            for pos in np.argsort(-tot, kind="stable")[:8]:
                cf = int(f_idx[pos])
                tok = node_orig.words[cf] if cf < len(node_orig.words) else ""
                if len(tok) < 2 or tot[pos] <= 0.0:
                    continue
                ho = np.argsort(-cmat[pos], kind="stable")[:3]
                lk = [f"{node_orig.vocab[top8[int(k)]]}({cmat[pos, int(k)]:+.3f})" for k in ho if cmat[pos, int(k)] > 0]
                if lk:
                    tok_wts.append({"token": tok, "top_labels": lk})
        prompts_a1_para.append(
            build_general_direct_ridge_prompt(
                domain_name=domain_name, task_type="multi_label", target_k=target_k,
                query_text=txt, top_label_stats=top_stats, active_token_weights=tok_wts, valid_vocab=valid_vocab,
            )
        )

    # Build RSME-TFIDF Paraphrased prompts
    prompts_rsme_tfidf_para = [
        build_general_v4_reader_prompt(
            query_text=para_texts[i],
            selected_cards=[card_by_uid[int(r_osp.uids[int(out_osp_para["indices"][i, 0])])], card_by_uid[int(r_osp.uids[int(out_osp_para["indices"][i, 1])])]],
            norm_weights=[float(out_osp_para["norm_weights"][i, 0]), float(out_osp_para["norm_weights"][i, 1])],
            mode=str(out_osp_para["modes"][i]),
            domain_name=domain_name, task_type="multi_label", target_k=target_k, valid_vocab=valid_vocab, tiered=True,
        )
        for i in range(len(eval_cases))
    ]

    # Run 2-Stage Hierarchical Semantic Routing on BOTH Original & Paraphrased DDXPlus!
    routes_hier_orig = _hier2stage_ddx_route("ddx_hier2stage_orig", orig_texts)
    routes_hier_para = _hier2stage_ddx_route("ddx_hier2stage_para", para_texts)
    prompts_hier_orig = [
        build_general_v4_reader_prompt(
            query_text=orig_texts[i], selected_cards=cs, norm_weights=ws, mode=md,
            domain_name=domain_name, task_type="multi_label", target_k=target_k, valid_vocab=valid_vocab, tiered=True,
        )
        for i, (cs, ws, md) in enumerate(routes_hier_orig)
    ]
    prompts_hier_para = [
        build_general_v4_reader_prompt(
            query_text=para_texts[i], selected_cards=cs, norm_weights=ws, mode=md,
            domain_name=domain_name, task_type="multi_label", target_k=target_k, valid_vocab=valid_vocab, tiered=True,
        )
        for i, (cs, ws, md) in enumerate(routes_hier_para)
    ]

    preds_a1_para = _run_ddx_arm("a1_ridge_para", prompts_a1_para)
    preds_v4_tfidf_para = _run_ddx_arm("rsme_tfidf_para", prompts_rsme_tfidf_para)
    preds_hier_orig = _run_ddx_arm("rsme_hier2stage_orig", prompts_hier_orig)
    preds_hier_para = _run_ddx_arm("rsme_hier2stage_para", prompts_hier_para)

    # Offline Direct Ridge & RSME predictions
    preds_ridge_y_orig = [[node_orig.vocab[int(c)] for c in row] for row in rank(sc_y_o, target_k)]
    preds_ridge_y_para = [[node_orig.vocab[int(c)] for c in row] for row in rank(sc_y_p, target_k)]
    preds_ridge_z_orig = [[node_orig.vocab[int(c)] for c in row] for row in rank(sc_z_o, target_k)]
    preds_ridge_z_para = [[node_orig.vocab[int(c)] for c in row] for row in rank(sc_z_p, target_k)]
    preds_rsme_off_orig = [list(row) for row in out_osp_orig["pred_labels"]]
    preds_rsme_off_para = [list(row) for row in out_osp_para["pred_labels"]]

    # Score strictly after sealing!
    tr_cnt = Counter(lab for c in train_cases for lab in c.labels)
    core_labels = {lab for lab, cnt in tr_cnt.items() if cnt / float(len(train_cases)) >= 0.20}
    golds = [c.labels for c in eval_cases]

    arm_preds = {
        "ridge_y_off_orig": preds_ridge_y_orig,
        "ridge_y_off_para": preds_ridge_y_para,
        "ridge_z_off_orig": preds_ridge_z_orig,
        "ridge_z_off_para": preds_ridge_z_para,
        "rsme_off_orig": preds_rsme_off_orig,
        "rsme_off_para": preds_rsme_off_para,
        "a1_ridge_orig": preds_a1_orig,
        "a1_ridge_para": preds_a1_para,
        "rsme_tfidf_orig": preds_v4_tfidf_orig,
        "rsme_tfidf_para": preds_v4_tfidf_para,
        "rsme_hier2_orig": preds_hier_orig,
        "rsme_hier2_para": preds_hier_para,
    }
    scored = {k: score_multilabel(p, golds, core_labels=core_labels, eval_k=5) for k, p in arm_preds.items()}

    def _pair_ddx(a: str, b: str) -> dict[str, Any]:
        out = {}
        for m in ("sample_f1", "tail_f1", "p@k"):
            va = [r[m] for r in scored[a]["per_case"]]
            vb = [r[m] for r in scored[b]["per_case"]]
            out[m] = paired_bootstrap_ci(va, vb)
        pvals = [out[m]["p_value"] for m in ("sample_f1", "tail_f1", "p@k")]
        for m, ph in zip(("sample_f1", "tail_f1", "p@k"), _holm_bonferroni(pvals)):
            out[m]["p_holm"] = ph
        return out

    means = {
        k: {m: scored[k][m] for m in ("sample_f1", "micro_f1", "tail_f1", "p@k")}
        for k in arm_preds
    }
    paired = {
        "para_hier2_vs_a1": _pair_ddx("rsme_hier2_para", "a1_ridge_para"),
        "para_hier2_vs_ridge_y_off": _pair_ddx("rsme_hier2_para", "ridge_y_off_para"),
        "para_hier2_vs_ridge_z_off": _pair_ddx("rsme_hier2_para", "ridge_z_off_para"),
        "para_hier2_vs_rsme_tfidf": _pair_ddx("rsme_hier2_para", "rsme_tfidf_para"),
        "drop_ridge_y_off": _pair_ddx("ridge_y_off_para", "ridge_y_off_orig"),
        "drop_a1": _pair_ddx("a1_ridge_para", "a1_ridge_orig"),
        "drop_rsme_tfidf": _pair_ddx("rsme_tfidf_para", "rsme_tfidf_orig"),
        "drop_rsme_hier2": _pair_ddx("rsme_hier2_para", "rsme_hier2_orig"),
    }
    print(f"[Part B] DDXPlus Orig/Para Summary: {json.dumps(means, ensure_ascii=False)}", flush=True)
    return {"n_eval": len(eval_cases), "mean_tok_jaccard": mean_jacc, "means": means, "paired": paired}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part_a = run_part_a_gancao(args.workers)
    part_b = run_part_b_ddxplus(args.workers)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "part_a_gancao": part_a,
        "part_b_ddxplus": part_b,
    }
    _atomic_write_json(OUT_DIR / "hier_paraphrase.json", summary)

    ma, pa = part_a["means"], part_a["paired"]
    mb, pb = part_b["means"], part_b["paired"]

    lines = [
        "# Experiment 2-ii: Clinic-Scoped & 2-Stage Hierarchical Semantic Routing Under Paraphrase Shift",
        "",
        f"> Zero retraining, exact frozen skill cards & frozen Direct Ridge models. Elapsed: {summary['elapsed_sec']}s.",
        "",
        f"## Part A: Gancao-EMR Colloquial Paraphrase Shift (`n={part_a['n_eval']}`, mean 2-gram Jaccard = `{part_a['mean_bigram_jaccard']:.4f}`)",
        "",
        "### A1. Symmetric Clinic-Scoped Outpatient Deployment (BOTH Ridge & RSME Receive Clinic `doctor_id`)",
        "",
        "| Method | Original EMR (`NC / F1 / P@5`) | Paraphrased Colloquial (`NC / F1 / P@5`) | Shift `Δ` (`NC / F1 / P@5`) |",
        "|---|---:|---:|---:|",
        f"| `Clinic-DirectRidge (X→Y)` Offline | {ma['clin_ridge_off_orig']['nc_f1@15']:.2f} / {ma['clin_ridge_off_orig']['f1@15']:.2f} / {ma['clin_ridge_off_orig']['p@5']:.2f} | "
        f"{ma['clin_ridge_off_para']['nc_f1@15']:.2f} / {ma['clin_ridge_off_para']['f1@15']:.2f} / {ma['clin_ridge_off_para']['p@5']:.2f} | "
        f"`{pa['drop_clin_ridge_off']['nc_f1@15']['delta']:+.2f} / {pa['drop_clin_ridge_off']['f1@15']['delta']:+.2f} / {pa['drop_clin_ridge_off']['p@5']['delta']:+.2f}` |",
        f"| `Clinic-RSME (CDM-SP+OSP)` Offline | {ma['clin_rsme_off_orig']['nc_f1@15']:.2f} / {ma['clin_rsme_off_orig']['f1@15']:.2f} / {ma['clin_rsme_off_orig']['p@5']:.2f} | "
        f"{ma['clin_rsme_off_para']['nc_f1@15']:.2f} / {ma['clin_rsme_off_para']['f1@15']:.2f} / {ma['clin_rsme_off_para']['p@5']:.2f} | "
        f"`{ma['clin_rsme_off_para']['nc_f1@15']-ma['clin_rsme_off_orig']['nc_f1@15']:+.2f} / {ma['clin_rsme_off_para']['f1@15']-ma['clin_rsme_off_orig']['f1@15']:+.2f} / {ma['clin_rsme_off_para']['p@5']-ma['clin_rsme_off_orig']['p@5']:+.2f}` |",
        f"| `Clinic-A1: Direct Ridge → LLM` | {ma['clin_a1_orig']['nc_f1@15']:.2f} / {ma['clin_a1_orig']['f1@15']:.2f} / {ma['clin_a1_orig']['p@5']:.2f} | "
        f"{ma['clin_a1_para']['nc_f1@15']:.2f} / {ma['clin_a1_para']['f1@15']:.2f} / {ma['clin_a1_para']['p@5']:.2f} | "
        f"`{pa['drop_clin_a1']['nc_f1@15']['delta']:+.2f} / {pa['drop_clin_a1']['f1@15']['delta']:+.2f} / {pa['drop_clin_a1']['p@5']['delta']:+.2f}` |",
        f"| **`Clinic-RSME-Semantic (0-Matrix Markdown Cards → LLM)`** | **{ma['clin_sem_orig']['nc_f1@15']:.2f} / {ma['clin_sem_orig']['f1@15']:.2f} / {ma['clin_sem_orig']['p@5']:.2f}** | "
        f"**{ma['clin_sem_para']['nc_f1@15']:.2f} / {ma['clin_sem_para']['f1@15']:.2f} / {ma['clin_sem_para']['p@5']:.2f}** | "
        f"**`{pa['drop_clin_sem']['nc_f1@15']['delta']:+.2f} / {pa['drop_clin_sem']['f1@15']['delta']:+.2f} / {pa['drop_clin_sem']['p@5']['delta']:+.2f}`** |",
        "",
        f"- **Paraphrased `Clinic-RSME-Semantic − Clinic-A1 Direct Ridge LLM`**: "
        f"`NC {pa['clin_para_sem_vs_a1']['nc_f1@15']['delta']:+.2f}pp (p_holm={pa['clin_para_sem_vs_a1']['nc_f1@15']['bootstrap']['p_holm']})` | "
        f"`F1 {pa['clin_para_sem_vs_a1']['f1@15']['delta']:+.2f}pp (p_holm={pa['clin_para_sem_vs_a1']['f1@15']['bootstrap']['p_holm']})` | "
        f"`P@5 {pa['clin_para_sem_vs_a1']['p@5']['delta']:+.2f}pp (p_holm={pa['clin_para_sem_vs_a1']['p@5']['bootstrap']['p_holm']})`",
        f"- **Paraphrased `Clinic-RSME-Semantic − Clinic-DirectRidge Offline`**: "
        f"`NC {pa['clin_para_sem_vs_ridge_off']['nc_f1@15']['delta']:+.2f}pp` | "
        f"`F1 {pa['clin_para_sem_vs_ridge_off']['f1@15']['delta']:+.2f}pp` | "
        f"`P@5 {pa['clin_para_sem_vs_ridge_off']['p@5']['delta']:+.2f}pp`",
        "",
        "### A2. Unscoped Zero-Metadata (`doctor_id` Hidden, All 451 Cards): 2-Stage Hierarchical Semantic Routing",
        "",
        f"- `RSME-HierSem-2Stage` (18 card-only macro-groups → ~70 cards → 2 cards): "
        f"Orig `{ma['hier2_orig']['nc_f1@15']:.2f} / {ma['hier2_orig']['f1@15']:.2f} / {ma['hier2_orig']['p@5']:.2f}` → "
        f"Para `{ma['hier2_para']['nc_f1@15']:.2f} / {ma['hier2_para']['f1@15']:.2f} / {ma['hier2_para']['p@5']:.2f}` "
        f"(shift `{pa['drop_hier2']['nc_f1@15']['delta']:+.2f} / {pa['drop_hier2']['f1@15']['delta']:+.2f}pp`; "
        f"vs prior naive flat 451-card catalog `31.15 / 35.86 / 45.30`).",
        "",
        f"## Part B: DDXPlus Natural Patient-Spoken Paraphrase Shift (`n={part_b['n_eval']}`, mean tok Jaccard = `{part_b['mean_tok_jaccard']:.4f}`, ZERO Doctor-ID Confounding)",
        "",
        "| Method (Trained strictly on structured DDXPlus Q&A 12K) | Original Q&A (`DDF1 / Tail / P@5`) | Patient-Spoken Narrative (`DDF1 / Tail / P@5`) | Shift `Δ` (`DDF1 / Tail / P@5`) |",
        "|---|---:|---:|---:|",
        f"| `Direct Ridge (X→Y)` Offline | {mb['ridge_y_off_orig']['sample_f1']:.2f} / {mb['ridge_y_off_orig']['tail_f1']:.2f} / {mb['ridge_y_off_orig']['p@k']:.2f} | "
        f"{mb['ridge_y_off_para']['sample_f1']:.2f} / {mb['ridge_y_off_para']['tail_f1']:.2f} / {mb['ridge_y_off_para']['p@k']:.2f} | "
        f"`{pb['drop_ridge_y_off']['sample_f1']['delta']:+.2f} / {pb['drop_ridge_y_off']['tail_f1']['delta']:+.2f} / {pb['drop_ridge_y_off']['p@k']['delta']:+.2f}` |",
        f"| `Direct Ridge (X→Z)` Offline | {mb['ridge_z_off_orig']['sample_f1']:.2f} / {mb['ridge_z_off_orig']['tail_f1']:.2f} / {mb['ridge_z_off_orig']['p@k']:.2f} | "
        f"{mb['ridge_z_off_para']['sample_f1']:.2f} / {mb['ridge_z_off_para']['tail_f1']:.2f} / {mb['ridge_z_off_para']['p@k']:.2f} | — |",
        f"| `A1: Direct Ridge → LLM` | {mb['a1_ridge_orig']['sample_f1']:.2f} / {mb['a1_ridge_orig']['tail_f1']:.2f} / {mb['a1_ridge_orig']['p@k']:.2f} | "
        f"{mb['a1_ridge_para']['sample_f1']:.2f} / {mb['a1_ridge_para']['tail_f1']:.2f} / {mb['a1_ridge_para']['p@k']:.2f} | "
        f"`{pb['drop_a1']['sample_f1']['delta']:+.2f} / {pb['drop_a1']['tail_f1']['delta']:+.2f} / {pb['drop_a1']['p@k']['delta']:+.2f}` |",
        f"| `RSME-TFIDF (CDM-SP+OSP + 173 Cards → LLM)` | {mb['rsme_tfidf_orig']['sample_f1']:.2f} / {mb['rsme_tfidf_orig']['tail_f1']:.2f} / {mb['rsme_tfidf_orig']['p@k']:.2f} | "
        f"{mb['rsme_tfidf_para']['sample_f1']:.2f} / {mb['rsme_tfidf_para']['tail_f1']:.2f} / {mb['rsme_tfidf_para']['p@k']:.2f} | "
        f"`{pb['drop_rsme_tfidf']['sample_f1']['delta']:+.2f} / {pb['drop_rsme_tfidf']['tail_f1']['delta']:+.2f} / {pb['drop_rsme_tfidf']['p@k']['delta']:+.2f}` |",
        f"| **`RSME-HierSem-2Stage (0-Matrix 173 Cards → LLM)`** | **{mb['rsme_hier2_orig']['sample_f1']:.2f} / {mb['rsme_hier2_orig']['tail_f1']:.2f} / {mb['rsme_hier2_orig']['p@k']:.2f}** | "
        f"**{mb['rsme_hier2_para']['sample_f1']:.2f} / {mb['rsme_hier2_para']['tail_f1']:.2f} / {mb['rsme_hier2_para']['p@k']:.2f}** | "
        f"**`{pb['drop_rsme_hier2']['sample_f1']['delta']:+.2f} / {pb['drop_rsme_hier2']['tail_f1']['delta']:+.2f} / {pb['drop_rsme_hier2']['p@k']['delta']:+.2f}`** |",
        "",
        f"- **Spoken Paraphrase `RSME-HierSem-2Stage − A1 Direct Ridge LLM`**: "
        f"`DDF1 {pb['para_hier2_vs_a1']['sample_f1']['delta']:+.2f}pp (p_holm={pb['para_hier2_vs_a1']['sample_f1']['p_holm']})` | "
        f"`Tail-F1 {pb['para_hier2_vs_a1']['tail_f1']['delta']:+.2f}pp (p_holm={pb['para_hier2_vs_a1']['tail_f1']['p_holm']})` | "
        f"`P@5 {pb['para_hier2_vs_a1']['p@k']['delta']:+.2f}pp (p_holm={pb['para_hier2_vs_a1']['p@k']['p_holm']})`",
        f"- **Spoken Paraphrase `RSME-HierSem-2Stage − Direct Ridge (X→Y) Offline`**: "
        f"`DDF1 {pb['para_hier2_vs_ridge_y_off']['sample_f1']['delta']:+.2f}pp (p_holm={pb['para_hier2_vs_ridge_y_off']['sample_f1']['p_holm']})` | "
        f"`Tail-F1 {pb['para_hier2_vs_ridge_y_off']['tail_f1']['delta']:+.2f}pp (p_holm={pb['para_hier2_vs_ridge_y_off']['tail_f1']['p_holm']})` | "
        f"`P@5 {pb['para_hier2_vs_ridge_y_off']['p@k']['delta']:+.2f}pp (p_holm={pb['para_hier2_vs_ridge_y_off']['p@k']['p_holm']})`",
    ]
    md = "\n".join(lines) + "\n"
    (OUT_DIR / "hier_paraphrase.md").write_text(md, encoding="utf-8")
    print(f"\n[2-ii DONE] Report -> {OUT_DIR / 'hier_paraphrase.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
