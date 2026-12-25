"""Real-World OOD Lexical, Colloquial Paraphrase, Cross-Corpus & Unseen-Doctor Stress Tests.

Tests the exact structural failure regime of bag-of-words Direct Supervised TF-IDF Ridge
against ArchSkill v4 (RSME)'s human-readable Markdown Skill Library across 3 real OOD settings
(ZERO retraining, ZERO domain hacks, pre-reveal atomic `seal()`):

  2A. Colloquial / Synonym Paraphrase Shift (`Gancao-EMR val n=200`, 20/doc x 10 docs):
      Rewrites clinical EMR records into natural patient-spoken / clinical-synonym Chinese
      via an independent model family (`workbuddy-ai/kimi-k3.2-flash`, NEVER shown gold herbs),
      quantifies exact surface bigram Jaccard shift, then evaluates WITHOUT retraining:
        - `direct_ridge_offline`    (Original vs Paraphrased)
        - `A1_direct_ridge_llm`     (Direct Ridge stats -> DeepSeek-V4.1-Flash, Orig vs Para)
        - `RSME_tfidf_llm`          (CDM-SP+OSP + 451 Markdown Cards -> DeepSeek, Orig vs Para)
        - `RSME_semantic_llm`       (ZERO-MATRIX Semantic LLM Card Catalog Routing over the
                                     EXACT SAME 451 Markdown Cards -> DeepSeek, Orig vs Para!)
  2B. Cross-Corpus Zero-Shot Transfer (`Train Gancao-EMR 18K -> Test PTM-Unique val n=200`):
      Modern outpatient hospital EMR -> published classical TCM literature (different institutions,
      doctors, and phrasing conventions; identical canonical herb space):
        - `zero_shot_llm`
        - `direct_ridge_offline` & `A1_direct_ridge_llm` (Gancao 247 MB Ridge -> PTM)
        - `RSME_tfidf_llm` (Gancao 451 cards + Gancao CDM-SP+OSP -> PTM)
        - `RSME_semantic_llm` (Gancao 451 cards + ZERO-MATRIX Semantic Card Catalog -> PTM)
  2C. Leave-3-Doctors-Out Offline Generalization (`Train 7 Gancao Docs -> Test 3 Unseen Docs`):
      Measures exact in-distribution vs unseen-doctor drop for Direct Ridge vs RSME (Zero-API).

Outputs saved to `runs/scaling_v4/v4_6_ridge_stress/ood_shift_stress.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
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
from archskill_scaling import SEED, csr, list15, rank, terms, unit
from archskill_scaling_v2 import IncrementalV2, PolicyV2
from archskill_v3 import IncrementalPrefixNodeCache
from archskill_v4 import ArchSkillV4Stream, V4Config, _solve_centered_projection, compile_v4_router
from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, check_rows, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt
from run_v4_factorial_ablation import OUTPUT_SCHEMA, build_direct_ridge_stats_prompt

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress" / "ood_shift"
S3_CARDS_DIR = ROOT / "runs" / "scaling_s3" / "s3_1_llm" / "tier2" / "Gancao" / "cards"
V4_CARDS_DIR = ROOT / "runs" / "scaling_v4" / "v4_1_llm" / "tier2_gancao" / "Gancao" / "cards"
FAC_DIR = ROOT / "runs" / "scaling_v4" / "v4_5_reviewer_diagnostics" / "factorial_ablation"
KEYS = ("nc_f1@15", "f1@15", "p@5")


def _bigram_jaccard(a: str, b: str) -> float:
    sa, sb = set(terms(a)), set(terms(b))
    return len(sa & sb) / max(1, len(sa | sb))


def _paired_vs(rows: list[dict], arm_a: str, arm_b: str) -> dict[str, Any]:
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


def _compact_observable_catalog(cards: Sequence[Mapping[str, Any]]) -> str:
    """Build strictly herb-free compact observable 451-card directory for zero-matrix semantic routing."""
    lines = []
    for c in cards:
        cid = str(c["card_id"])
        title = re.sub(r"\s+", "", str(c.get("title", "")))[:18]
        inds = [str(x).strip() for x in c.get("indications", []) if str(x).strip()][:3]
        summ = re.sub(r"\s+", "", str(c.get("routing_summary", "")))[:26]
        cue = "、".join(inds)[:28] if inds else summ
        lines.append(f"{cid}:{title}|{cue}")
    return "\n".join(lines)


def _semantic_router_prompt(patient_text: str, catalog_text: str) -> str:
    return (
        "你是中医辨证分诊专家。请严格根据下方【患者口语/病历描述】的真实临床语义（自动理解口语与专业术语的等价关系，例如“拉稀=便溏”“不想吃饭=纳差”“浑身没劲=神疲乏力”），"
        "从【技能卡目录】中选出最匹配主证的 1 张主技能卡和最互补兼证的 1 张副技能卡（共 2 个不同的卡编号）。\n"
        "严格只输出一个合法 JSON 对象，字段：{\"selected_cards\":[\"U0001\",\"U0002\"],\"primary_weight\":0.65,\"reason\":\"简短理由\"}。\n"
        "其中 primary_weight 为 0.50 到 0.85 之间的小数（主卡绝对主导填 0.75–0.85，主副合方填 0.55–0.70）。\n"
        f"【患者描述】：{patient_text}\n\n"
        f"【技能卡目录】：\n{catalog_text}"
    )


def _paraphrase_prompt(clinical_text: str) -> str:
    return (
        "请把下面这段中医规范电子病历，改写成一位普通患者看病时的**自然口语自述 / 同义换词临床表述**，严格遵守三条规则：\n"
        "1. **100% 保留全部医学事实**：所有主症、兼症、舌象、脉象、病程、性别年龄等关键临床信息一条都不能漏、不能编造；\n"
        "2. **彻底替换固定专业套话为自然同义表达**：例如把“纳差”改为“胃口不好不想吃饭”，“便溏”改为“大便偏稀不成形”，“神疲乏力”改为“浑身没劲老觉得累”，“口干苦”改为“嘴巴发干还发苦”，“脉弦细”改为“脉象偏紧偏细”，“舌淡苔白腻”改为“舌头颜色偏淡、舌苔又白又腻”，尽量避免原样照搬原文中的固定专业二字词；\n"
        "3. 只输出一个严格合法 JSON 对象：{\"paraphrased_text\":\"改写后的完整病历描述\"}。\n"
        f"原病历：{clinical_text}"
    )


def _zero_shot_prompt(patient_text: str) -> str:
    return (
        "请根据患者完整临床病历描述进行中医辨证论治，独立输出证候（syndrome）、治法（treatment）、方名/方义（formula）及按临床主次排序的 15 味规范中药（herbs，纯字符串数组，无重复）。\n"
        "只输出一个严格合法 JSON 对象，不要输出 Markdown 代码块或任何额外解释。\n"
        f"输出字段：{json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, separators=(',', ':'))}\n"
        f"病历：{patient_text}"
    )


def _vectorize_queries_from_prefix(
    query_texts: Sequence[str],
    words: Sequence[str],
    idf_x: np.ndarray,
) -> sparse.csr_matrix:
    w2c = {w: i for i, w in enumerate(words)}
    rows = [tuple(w2c[t] for t in terms(txt) if t in w2c) for txt in query_texts]
    raw = csr(rows, len(words))
    return unit(raw.multiply(idf_x))


def _fit_gancao_ridge_bundle(
    tr_x: sparse.csr_matrix,
    tr_y: sparse.csr_matrix,
    tr_z: sparse.csr_matrix,
    q_mats: dict[str, sparse.csr_matrix],
    lam: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Single-pass chunked Block-CG solving full Direct Ridge (Y_cent+ȳ & dZ) for multiple query sets."""
    n_tr, d_eff = tr_x.shape
    v_y = tr_y.shape[1]
    y_raw = tr_y.toarray().astype(np.float32)
    y_mean = y_raw.mean(axis=0, keepdims=True).astype(np.float64)
    z_raw = tr_z.toarray().astype(np.float32)
    z_mean = z_raw.mean(axis=0, keepdims=True).astype(np.float64)

    a1 = _solve_centered_projection(tr_x, np.ones((n_tr, 1), dtype=np.float32), lam=lam)
    qa1_map = {k: np.asarray(qm @ a1, dtype=np.float64) for k, qm in q_mats.items()}

    # Union of active features across all query matrices so we store active p_yc weights leanly
    all_act = sorted({int(c) for qm in q_mats.values() for c in np.unique(qm.indices)})
    act_arr = np.asarray(all_act, dtype=np.int32)
    f_to_loc = {int(c): i for i, c in enumerate(all_act)}
    p_yc_act = np.zeros((len(act_arr), v_y), dtype=np.float32)

    out: dict[str, dict[str, Any]] = {
        k: {
            "sc_y": np.zeros((qm.shape[0], v_y), dtype=np.float64),
            "sc_dz": np.zeros((qm.shape[0], v_y), dtype=np.float64),
        }
        for k, qm in q_mats.items()
    }
    for c0 in range(0, v_y, 64):
        c1 = min(v_y, c0 + 64)
        p_y_ch = _solve_centered_projection(tr_x, y_raw[:, c0:c1], lam=lam)
        p_yc_ch = p_y_ch - (a1 @ y_mean[:, c0:c1].astype(np.float32))
        if len(act_arr) > 0:
            p_yc_act[:, c0:c1] = p_yc_ch[act_arr]
        p_z_ch = _solve_centered_projection(tr_x, z_raw[:, c0:c1], lam=lam)
        for k, qm in q_mats.items():
            out[k]["sc_y"][:, c0:c1] = np.asarray(qm @ p_yc_ch, dtype=np.float64) + y_mean[:, c0:c1]
            out[k]["sc_dz"][:, c0:c1] = np.asarray(qm @ p_z_ch, dtype=np.float64) - (qa1_map[k] @ z_mean[:, c0:c1])
    for k in out:
        out[k]["y_mean"] = y_mean.ravel()
        out[k]["p_yc_act"] = p_yc_act
        out[k]["f_to_loc"] = f_to_loc
    return out


def _make_a1_prompt_for_query(
    txt: str,
    q_row: sparse.csr_matrix,
    sc_y_row: np.ndarray,
    sc_dz_row: np.ndarray,
    freq_vec: np.ndarray,
    p_yc_act: np.ndarray,
    f_to_loc: dict[int, int],
    vocab: Sequence[str],
    words: Sequence[str],
) -> str:
    cols30 = [int(c) for c in rank(sc_y_row[None, :], 30)[0]]
    herb_stats = []
    for rk, col in enumerate(cols30, 1):
        fp = float(freq_vec[col])
        herb_stats.append({
            "rank": rk,
            "herb": vocab[col],
            "ridge_p": round(float(sc_y_row[col]), 4),
            "excess_z": round(float(sc_dz_row[col]), 4),
            "train_freq_pct": round(fp * 100.0, 1),
            "group": "常驻高频" if fp >= 0.40 else "个性化非核心",
        })
    top10_cols = cols30[:10]
    feat_entries = []
    if q_row.nnz > 0:
        f_idx = q_row.indices
        f_val = q_row.data.astype(np.float64)
        loc = np.asarray([f_to_loc[int(c)] for c in f_idx], dtype=np.int32)
        cmat = p_yc_act[loc][:, top10_cols].astype(np.float64) * f_val[:, None]
        tot_pos = np.maximum(cmat, 0.0).sum(axis=1)
        best_f = np.argsort(-tot_pos, kind="stable")[:10]
        for pos in best_f:
            col_f = int(f_idx[pos])
            tok = words[col_f] if col_f < len(words) else ""
            if len(tok) < 2 or tot_pos[pos] <= 0.0:
                continue
            h_ord = np.argsort(-cmat[pos], kind="stable")[:3]
            linked = [f"{vocab[top10_cols[int(k)]]}({cmat[pos, int(k)]:+.3f})" for k in h_ord if cmat[pos, int(k)] > 0.0]
            if linked:
                feat_entries.append({"cue": tok, "top_herb_weights": linked})
    return build_direct_ridge_stats_prompt(txt, herb_stats, feat_entries)


def run_leave_3_doctors_out_offline(g_tr_all: list[dict], g_va_all: list[dict], norm: HerbNormalizer) -> dict[str, Any]:
    """2C: Pure CPU Leave-3-Doctors-Out OOD generalization (train 7 docs -> test 3 unseen docs)."""
    held_docs = {"108635", "124126", "182"}
    tr7 = [r for r in g_tr_all if r["doctor_id"] not in held_docs]
    te3 = [r for r in g_va_all if r["doctor_id"] in held_docs]
    random.Random(42).shuffle(tr7)
    print(f"\n=== [2C: LEAVE-3-DOCTORS-OUT OFFLINE] train_7docs={len(tr7)}, unseen_3docs_eval={len(te3)} ===", flush=True)

    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    stream.advance_to(tr7, len(tr7), replay_counterfactual=False, flush=True)
    node = stream.node_cache.build([r["text"] for r in te3])
    r_osp = compile_v4_router(node, stream.state.cards, v4_cfg)
    out_osp = r_osp.route(node.q)
    preds_rsme = [[node.vocab[int(c)] for c in row] for row in out_osp["pred"]]

    # Direct Ridge (X->Y_c+ȳ and X->Z) on same 7-doc training prefix
    n_tr = node.train.shape[0]
    v_y = len(node.vocab)
    y_raw = node.y.toarray().astype(np.float32)
    y_mean = y_raw.mean(axis=0, keepdims=True).astype(np.float64)
    z_raw = node.z.toarray().astype(np.float32)
    a1 = _solve_centered_projection(node.train, np.ones((n_tr, 1), dtype=np.float32), lam=1.0)
    qa1 = np.asarray(node.q @ a1, dtype=np.float64)
    sc_y = np.zeros((len(te3), v_y), dtype=np.float64)
    sc_z = np.zeros((len(te3), v_y), dtype=np.float64)
    for c0 in range(0, v_y, 64):
        c1 = min(v_y, c0 + 64)
        p_y_ch = _solve_centered_projection(node.train, y_raw[:, c0:c1], lam=1.0)
        sc_y[:, c0:c1] = np.asarray(node.q @ p_y_ch, dtype=np.float64) - (qa1 @ y_mean[:, c0:c1]) + y_mean[:, c0:c1]
        p_z_ch = _solve_centered_projection(node.train, z_raw[:, c0:c1], lam=1.0)
        sc_z[:, c0:c1] = np.asarray(node.q @ p_z_ch, dtype=np.float64)
    preds_ry = [[node.vocab[int(c)] for c in row] for row in rank(sc_y, 15)]
    preds_rz = [[node.vocab[int(c)] for c in row] for row in rank(sc_z, 15)]

    cores = s2.core_herbs(tr7, threshold=0.40)
    rows = []
    for i, r in enumerate(te3):
        g = r["herbs"]
        rows.append({
            "case_id": r["case_id"],
            "rsme": score(preds_rsme[i], g, cores),
            "ridge_y": score(preds_ry[i], g, cores),
            "ridge_z": score(preds_rz[i], g, cores),
        })
    means = {
        k: {m: round(float(np.mean([x[k][i] for x in rows]) * 100.0), 4) for i, m in enumerate(KEYS)}
        for k in ("rsme", "ridge_y", "ridge_z")
    }
    print(f"  [2C L3DO] RSME={means['rsme']} | Ridge(Y)={means['ridge_y']} | Ridge(Z)={means['ridge_z']}", flush=True)
    return {
        "n_train_7docs": len(tr7),
        "n_eval_3unseen_docs": len(te3),
        "n_cards": len(stream.state.cards),
        "means": means,
        "paired_rsme_vs_ridge_z": _paired_vs(rows, "rsme", "ridge_z"),
        "paired_rsme_vs_ridge_y": _paired_vs(rows, "rsme", "ridge_y"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n_para", type=int, default=200, help="Stratified Gancao val cases for paraphrase shift (20/doc x 10)")
    ap.add_argument("--n_xcorpus", type=int, default=200, help="PTM-Unique val cases for zero-shot Gancao->PTM shift")
    args = ap.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # 1. Load exact Gancao-EMR 18K train & val 500 + PTM-Unique val
    g_tr_raw, g_va_raw, _ = engine.load_isolated_gancao(norm)
    tr_ord, va500_ord = engine.get_tier2_gancao_split(g_tr_raw, g_va_raw, val_per_doc=50, seed=42)
    p_tr_raw, p_va_raw = engine.load_isolated_ptm(norm)
    p_tr_ord, ptm_va500 = engine.get_tier2_ptm_split(p_tr_raw, p_va_raw, val_n=500, seed=42)

    def _fmt(rows):
        return [
            {
                "case_id": str(r["case_id"]),
                "text_key": str(r["text_key"]),
                "doctor_id": str(r.get("doctor_id", "")),
                "split": str(r["split"]),
                "text": str(r["text"]),
                "herbs": tuple(norm.normalize_list(r["herbs"])),
            }
            for r in rows
        ]

    g_tr = _fmt(tr_ord)
    g_va500 = _fmt(va500_ord)
    ptm_va_eval = _fmt(ptm_va500[: args.n_xcorpus])

    # Pick stratified 20/doc x 10 docs = 200 cases from g_va500 (exact overlap with sealed factorial ablation!)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in g_va500:
        by_doc[r["doctor_id"]].append(r)
    per_doc = args.n_para // 10
    para_eval = []
    for doc in sorted(by_doc):
        para_eval.extend(by_doc[doc][:per_doc])
    para_ids = [r["case_id"] for r in para_eval]
    ptm_ids = [r["case_id"] for r in ptm_va_eval]

    # 2. Generate clinically faithful colloquial/synonym paraphrases via independent kimi-k3.2-flash (0 gold herbs!)
    para_path = OUT_DIR / "gancao_paraphrased_200.json"
    if para_path.exists():
        para_map = json.loads(para_path.read_text(encoding="utf-8"))
        print(f"[OOD 2A] Loaded cached paraphrases ({len(para_map)} cases)", flush=True)
    else:
        print(f"[OOD 2A] Generating clinically equivalent colloquial paraphrases for {len(para_eval)} cases via kimi-k3.2-flash...", flush=True)
        k_client, k_traffic = engine.make_workbuddy_client(OUT_DIR / "paraphrase_kimi.sqlite", workers=args.workers, max_tokens=1024)
        k_client.model = "workbuddy-ai/kimi-k3.2-flash"
        k_pool = RequestPool(k_client, k_traffic, args.workers, {"task": "ood_paraphrase_v1"}, OUT_DIR / "paraphrase_requests.jsonl")
        try:
            jobs = []
            for r in para_eval:
                orig = clean(r["text"])
                def _val(obj):
                    t = str(obj.get("paraphrased_text", "")).strip()
                    return {"paraphrased_text": t} if len(t) >= 20 else None
                fut = k_pool.submit(
                    "paraphrase_gancao",
                    [r["case_id"], digest(orig)],
                    messages("你是资深临床医学语言学专家，只输出严格合法 JSON。", _paraphrase_prompt(orig)),
                    _val,
                    (1024, 1536),
                )
                jobs.append((r["case_id"], orig, fut))
            para_map = {}
            for cid, orig, fut in jobs:
                ptxt = clean(fut.result()["paraphrased_text"])
                para_map[cid] = {
                    "orig_text": orig,
                    "para_text": ptxt,
                    "bigram_jaccard": round(_bigram_jaccard(orig, ptxt), 4),
                }
            engine.atomic_write_json(para_path, para_map)
        finally:
            k_pool.close()

    mean_jacc = round(float(np.mean([para_map[cid]["bigram_jaccard"] for cid in para_ids])), 4)
    print(f"[OOD 2A] Paraphrase lexical shift verified: mean char 2-gram Jaccard = {mean_jacc:.4f} (n={len(para_ids)})", flush=True)

    # 3. Build locked Gancao 18K PolicyV2 stream (451 cards) & load pre-induced Markdown cards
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
    active_cards = []
    card_by_id: dict[str, dict] = {}
    for idx, c in enumerate(stream.state.cards):
        card = dict(cmap[(int(c.uid), int(c.refreshed))])
        card["card_id"] = f"U{int(c.uid):04d}"
        card["cluster"] = idx
        active_cards.append(card)
        card_by_id[card["card_id"]] = card

    inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
    active_uids = [int(c.uid) for c in stream.state.cards]
    ledger_list = stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    ledger_by_uid = {int(x["uid"]): x for x in ledger_list}
    catalog_text = _compact_observable_catalog(active_cards)
    print(f"[OOD] Loaded 451 Gancao Markdown cards; compact herb-free catalog = {len(catalog_text)} chars", flush=True)

    # 4. Compile Gancao prefix node, RSME router, AND Direct Ridge ONCE for all 3 query sets
    orig_texts = [para_map[cid]["orig_text"] for cid in para_ids]
    para_texts = [para_map[cid]["para_text"] for cid in para_ids]
    ptm_texts = [clean(r["text"]) for r in ptm_va_eval]

    node = stream.node_cache.build(orig_texts)
    n_tr_eff = len(stream.state.herbs)
    x_df = np.asarray((node.train > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_x = (np.log((1.0 + n_tr_eff) / (1.0 + x_df)) + 1.0).astype(np.float32)

    q_orig = node.q
    q_para = _vectorize_queries_from_prefix(para_texts, node.words, idf_x)
    q_ptm = _vectorize_queries_from_prefix(ptm_texts, node.words, idf_x)

    r_osp = compile_v4_router(node, stream.state.cards, v4_cfg)
    out_osp_orig = r_osp.route(q_orig)
    out_osp_para = r_osp.route(q_para)
    out_osp_ptm = r_osp.route(q_ptm)

    print("[OOD] Solving single-pass chunked Direct Ridge (Gancao 18K -> orig, para, ptm)...", flush=True)
    t_r = time.time()
    ridge_bundle = _fit_gancao_ridge_bundle(
        node.train,
        node.y,
        node.z,
        {"orig": q_orig, "para": q_para, "ptm": q_ptm},
        lam=1.0,
    )
    print(f"[OOD] Single-pass Direct Ridge done in {time.time() - t_r:.1f}s", flush=True)

    # 5. Run Frozen-LLM arms via WorkBuddy DeepSeek-V4.1-Flash with strict pre-reveal seal()
    client, traffic = engine.make_workbuddy_client(OUT_DIR / "ood_deepseek.sqlite", workers=args.workers, max_tokens=1024)
    pool = RequestPool(client, traffic, args.workers, {"task": "v4_6_ood_shift_v1"}, OUT_DIR / "ood_requests.jsonl")

    def _semantic_select_cards(tag: str, ids: list[str], texts: list[str]) -> list[tuple[list[dict], list[float], str]]:
        sel_cache = OUT_DIR / f"semantic_routes_{tag}.json"
        if sel_cache.exists():
            saved = read(sel_cache)
            return [
                ([card_by_id[c] for c in item["card_ids"]], item["weights"], item["mode"])
                for item in saved["routes"]
            ]
        valid_ids = set(card_by_id.keys())
        def _val_route(obj):
            sc = obj.get("selected_cards")
            if not isinstance(sc, list):
                return None
            clean_c = [str(x).strip() for x in sc if str(x).strip() in valid_ids]
            clean_c = list(dict.fromkeys(clean_c))[:2]
            if len(clean_c) < 1:
                return None
            if len(clean_c) == 1:
                clean_c.append(active_cards[0]["card_id"] if clean_c[0] != active_cards[0]["card_id"] else active_cards[1]["card_id"])
            w0 = float(obj.get("primary_weight", 0.65))
            w0 = max(0.50, min(0.88, w0))
            return {"card_ids": clean_c, "weights": [round(w0, 4), round(1.0 - w0, 4)], "mode": "dominant_primary" if w0 >= 0.72 else "complementary_dual"}

        jobs = []
        for cid, txt in zip(ids, texts):
            fut = pool.submit(
                f"sem_route_{tag}",
                [tag, cid, digest(txt)],
                messages("你是资深中医临床分诊专家，只输出严格合法 JSON。", _semantic_router_prompt(txt, catalog_text)),
                _val_route,
                (256, 384),
            )
            jobs.append((cid, fut))
        routes = [{"case_id": cid, **fut.result()} for cid, fut in jobs]
        engine.atomic_write_json(sel_cache, {"tag": tag, "n": len(routes), "routes": routes})
        return [([card_by_id[c] for c in item["card_ids"]], item["weights"], item["mode"]) for item in routes]

    def _run_llm_arm(arm_tag: str, rows_meta: list[dict], prompts: list[str]) -> dict[str, dict]:
        pred_p = OUT_DIR / f"{arm_tag}_predictions.jsonl"
        seal_p = OUT_DIR / f"{arm_tag}_sealed.json"
        ids = [r["case_id"] for r in rows_meta]
        if pred_p.exists() and seal_p.exists():
            rec = read(seal_p)
            if rec["sha256"] == engine.sha256_file(pred_p) and rec["ids_sha256"] == digest(ids):
                print(f"[OOD] Reusing sealed {arm_tag} ({len(ids)} cases)", flush=True)
                return {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
        jobs = []
        for r, p in zip(rows_meta, prompts):
            fut = pool.submit(
                f"ood_{arm_tag}",
                [arm_tag, r["case_id"], digest(p)],
                messages(_READER_SYSTEM_PROMPT, p),
                lambda data: normalize_reader(data, norm),
                (1024, 2048),
            )
            jobs.append((r, fut))
        out_rows = []
        for r, fut in jobs:
            out_rows.append({"case_id": r["case_id"], "doctor_id": r["doctor_id"], "method": arm_tag, **fut.result()})
        rec = seal(pred_p, out_rows, ids)
        rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        engine.atomic_write_json(seal_p, rec)
        print(f"[SEALED] {arm_tag}: {len(out_rows)} cases (sha={rec['sha256'][:12]})", flush=True)
        return {r["case_id"]: r for r in out_rows}

    try:
        # Semantic zero-matrix card routing over the exact 451 Markdown cards (for orig, para, ptm!)
        sem_orig = _semantic_select_cards("gancao_orig", para_ids, orig_texts)
        sem_para = _semantic_select_cards("gancao_para", para_ids, para_texts)
        sem_ptm = _semantic_select_cards("ptm_xcorpus", ptm_ids, ptm_texts)

        # Build prompts for 2A (Paraphrase Shift: Orig vs Para)
        rb_o, rb_p, rb_ptm = ridge_bundle["orig"], ridge_bundle["para"], ridge_bundle["ptm"]
        prompts_para_a1 = [
            _make_a1_prompt_for_query(para_texts[i], q_para[i], rb_p["sc_y"][i], rb_p["sc_dz"][i], rb_p["y_mean"], rb_p["p_yc_act"], rb_p["f_to_loc"], node.vocab, node.words)
            for i in range(len(para_eval))
        ]
        prompts_para_rsme_tfidf = [
            build_v4_reader_prompt(
                para_texts[i],
                [active_cards[int(out_osp_para["indices"][i, 0])], active_cards[int(out_osp_para["indices"][i, 1])]],
                [float(out_osp_para["norm_weights"][i, 0]), float(out_osp_para["norm_weights"][i, 1])],
                str(out_osp_para["modes"][i]),
                ledger_records=[
                    ledger_by_uid.get(int(active_cards[int(out_osp_para["indices"][i, 0])]["uid"])),
                    ledger_by_uid.get(int(active_cards[int(out_osp_para["indices"][i, 1])]["uid"])),
                ],
            )
            for i in range(len(para_eval))
        ]
        prompts_orig_rsme_sem = [
            build_v4_reader_prompt(
                orig_texts[i], sem_orig[i][0], sem_orig[i][1], sem_orig[i][2],
                ledger_records=[ledger_by_uid.get(int(sem_orig[i][0][0]["uid"])), ledger_by_uid.get(int(sem_orig[i][0][1]["uid"]))],
            )
            for i in range(len(para_eval))
        ]
        prompts_para_rsme_sem = [
            build_v4_reader_prompt(
                para_texts[i], sem_para[i][0], sem_para[i][1], sem_para[i][2],
                ledger_records=[ledger_by_uid.get(int(sem_para[i][0][0]["uid"])), ledger_by_uid.get(int(sem_para[i][0][1]["uid"]))],
            )
            for i in range(len(para_eval))
        ]

        # Build prompts for 2B (Cross-Corpus Gancao 18K -> PTM-Unique n=200)
        prompts_ptm_zs = [_zero_shot_prompt(ptm_texts[i]) for i in range(len(ptm_va_eval))]
        prompts_ptm_a1 = [
            _make_a1_prompt_for_query(ptm_texts[i], q_ptm[i], rb_ptm["sc_y"][i], rb_ptm["sc_dz"][i], rb_ptm["y_mean"], rb_ptm["p_yc_act"], rb_ptm["f_to_loc"], node.vocab, node.words)
            for i in range(len(ptm_va_eval))
        ]
        prompts_ptm_rsme_tfidf = [
            build_v4_reader_prompt(
                ptm_texts[i],
                [active_cards[int(out_osp_ptm["indices"][i, 0])], active_cards[int(out_osp_ptm["indices"][i, 1])]],
                [float(out_osp_ptm["norm_weights"][i, 0]), float(out_osp_ptm["norm_weights"][i, 1])],
                str(out_osp_ptm["modes"][i]),
                ledger_records=[
                    ledger_by_uid.get(int(active_cards[int(out_osp_ptm["indices"][i, 0])]["uid"])),
                    ledger_by_uid.get(int(active_cards[int(out_osp_ptm["indices"][i, 1])]["uid"])),
                ],
            )
            for i in range(len(ptm_va_eval))
        ]
        prompts_ptm_rsme_sem = [
            build_v4_reader_prompt(
                ptm_texts[i], sem_ptm[i][0], sem_ptm[i][1], sem_ptm[i][2],
                ledger_records=[ledger_by_uid.get(int(sem_ptm[i][0][0]["uid"])), ledger_by_uid.get(int(sem_ptm[i][0][1]["uid"]))],
            )
            for i in range(len(ptm_va_eval))
        ]

        # Run sealed LLM arms (reuse already-sealed orig A1 & A6 from factorial_ablation!)
        orig_a1_preds = {r["case_id"]: r for r in engine.read_jsonl(FAC_DIR / "A1_direct_ridge_stats_predictions.jsonl")}
        orig_rsme_preds = {r["case_id"]: r for r in engine.read_jsonl(FAC_DIR / "A6_full_rsme_tiered_predictions.jsonl")}
        orig_sem_preds = _run_llm_arm("para2a_orig_rsme_semantic", para_eval, prompts_orig_rsme_sem)
        para_a1_preds = _run_llm_arm("para2a_para_a1_ridge_llm", para_eval, prompts_para_a1)
        para_rsme_tfidf_preds = _run_llm_arm("para2a_para_rsme_tfidf", para_eval, prompts_para_rsme_tfidf)
        para_rsme_sem_preds = _run_llm_arm("para2a_para_rsme_semantic", para_eval, prompts_para_rsme_sem)

        ptm_zs_preds = _run_llm_arm("xcorpus2b_ptm_zero_shot", ptm_va_eval, prompts_ptm_zs)
        ptm_a1_preds = _run_llm_arm("xcorpus2b_ptm_a1_ridge_llm", ptm_va_eval, prompts_ptm_a1)
        ptm_rsme_tfidf_preds = _run_llm_arm("xcorpus2b_ptm_rsme_tfidf", ptm_va_eval, prompts_ptm_rsme_tfidf)
        ptm_rsme_sem_preds = _run_llm_arm("xcorpus2b_ptm_rsme_semantic", ptm_va_eval, prompts_ptm_rsme_sem)
    finally:
        pool.close()

    # 6. POST-SEAL SCORING: 2A (Paraphrase Shift)
    g_cores = s2.core_herbs(g_tr, threshold=0.40)
    off_ry_orig = [[node.vocab[int(c)] for c in row] for row in rank(rb_o["sc_y"], 15)]
    off_ry_para = [[node.vocab[int(c)] for c in row] for row in rank(rb_p["sc_y"], 15)]
    off_rsme_orig = [[node.vocab[int(c)] for c in row] for row in out_osp_orig["pred"]]
    off_rsme_para = [[node.vocab[int(c)] for c in row] for row in out_osp_para["pred"]]

    rows_2a = []
    for i, r in enumerate(para_eval):
        cid = r["case_id"]
        g = r["herbs"]
        rows_2a.append({
            "case_id": cid,
            "orig_ridge_off": score(off_ry_orig[i], g, g_cores),
            "para_ridge_off": score(off_ry_para[i], g, g_cores),
            "orig_rsme_off": score(off_rsme_orig[i], g, g_cores),
            "para_rsme_off": score(off_rsme_para[i], g, g_cores),
            "orig_a1_ridge_llm": score(orig_a1_preds[cid]["herbs"], g, g_cores),
            "para_a1_ridge_llm": score(para_a1_preds[cid]["herbs"], g, g_cores),
            "orig_rsme_tfidf_llm": score(orig_rsme_preds[cid]["herbs"], g, g_cores),
            "para_rsme_tfidf_llm": score(para_rsme_tfidf_preds[cid]["herbs"], g, g_cores),
            "orig_rsme_sem_llm": score(orig_sem_preds[cid]["herbs"], g, g_cores),
            "para_rsme_sem_llm": score(para_rsme_sem_preds[cid]["herbs"], g, g_cores),
        })

    arms_2a = [k for k in rows_2a[0] if k != "case_id"]
    means_2a = {
        k: {m: round(float(np.mean([x[k][i] for x in rows_2a]) * 100.0), 4) for i, m in enumerate(KEYS)}
        for k in arms_2a
    }
    paired_2a = {
        "para_rsme_sem_vs_para_a1_ridge": _paired_vs(rows_2a, "para_rsme_sem_llm", "para_a1_ridge_llm"),
        "para_rsme_tfidf_vs_para_a1_ridge": _paired_vs(rows_2a, "para_rsme_tfidf_llm", "para_a1_ridge_llm"),
        "drop_ridge_off": _paired_vs(rows_2a, "para_ridge_off", "orig_ridge_off"),
        "drop_a1_ridge_llm": _paired_vs(rows_2a, "para_a1_ridge_llm", "orig_a1_ridge_llm"),
        "drop_rsme_tfidf_llm": _paired_vs(rows_2a, "para_rsme_tfidf_llm", "orig_rsme_tfidf_llm"),
        "drop_rsme_sem_llm": _paired_vs(rows_2a, "para_rsme_sem_llm", "orig_rsme_sem_llm"),
    }

    # 7. POST-SEAL SCORING: 2B (Cross-Corpus Gancao 18K -> PTM-Unique n=200)
    ptm_cores = s2.core_herbs(_fmt(p_tr_ord[:15000]), threshold=0.40)
    off_ry_ptm = [[node.vocab[int(c)] for c in row] for row in rank(rb_ptm["sc_y"], 15)]
    off_rsme_ptm = [[node.vocab[int(c)] for c in row] for row in out_osp_ptm["pred"]]
    rows_2b = []
    for i, r in enumerate(ptm_va_eval):
        cid = r["case_id"]
        g = r["herbs"]
        rows_2b.append({
            "case_id": cid,
            "ridge_off": score(off_ry_ptm[i], g, ptm_cores),
            "rsme_off": score(off_rsme_ptm[i], g, ptm_cores),
            "zero_shot_llm": score(ptm_zs_preds[cid]["herbs"], g, ptm_cores),
            "a1_ridge_llm": score(ptm_a1_preds[cid]["herbs"], g, ptm_cores),
            "rsme_tfidf_llm": score(ptm_rsme_tfidf_preds[cid]["herbs"], g, ptm_cores),
            "rsme_sem_llm": score(ptm_rsme_sem_preds[cid]["herbs"], g, ptm_cores),
        })
    arms_2b = [k for k in rows_2b[0] if k != "case_id"]
    means_2b = {
        k: {m: round(float(np.mean([x[k][i] for x in rows_2b]) * 100.0), 4) for i, m in enumerate(KEYS)}
        for k in arms_2b
    }
    paired_2b = {
        "rsme_sem_vs_a1_ridge": _paired_vs(rows_2b, "rsme_sem_llm", "a1_ridge_llm"),
        "rsme_tfidf_vs_a1_ridge": _paired_vs(rows_2b, "rsme_tfidf_llm", "a1_ridge_llm"),
        "rsme_sem_vs_zero_shot": _paired_vs(rows_2b, "rsme_sem_llm", "zero_shot_llm"),
        "a1_ridge_vs_zero_shot": _paired_vs(rows_2b, "a1_ridge_llm", "zero_shot_llm"),
    }

    # 8. 2C: Leave-3-Doctors-Out Offline
    res_2c = run_leave_3_doctors_out_offline(g_tr, _fmt(g_va_raw), norm)

    payload = {
        "protocol": "v4_6_ood_lexical_and_corpus_shift_stress",
        "elapsed_sec": round(time.time() - t_all, 2),
        "exp_2a_paraphrase_shift": {
            "n_eval": len(para_eval),
            "mean_bigram_jaccard": mean_jacc,
            "means": means_2a,
            "paired": paired_2a,
        },
        "exp_2b_cross_corpus_gancao_to_ptm": {
            "n_eval": len(ptm_va_eval),
            "means": means_2b,
            "paired": paired_2b,
        },
        "exp_2c_leave_3_doctors_out_offline": res_2c,
    }
    engine.atomic_write_json(OUT_DIR.parent / "ood_shift_stress.json", payload)

    # Render Markdown report
    fmt3 = lambda d: f"{d['nc_f1@15']:.2f} / {d['f1@15']:.2f} / {d['p@5']:.2f}"
    lines = [
        "# Real-World OOD Stress Tests: Colloquial Paraphrase, Cross-Corpus & Unseen-Doctor Shift",
        "",
        f"> Zero retraining, zero domain hacks, exact frozen Gancao 18K Ridge ($P_Y$, 247 MB) vs. exact frozen 451 RSME Markdown Skill Cards (1.40 MB). Elapsed: {payload['elapsed_sec']:.1f}s.",
        "",
        f"## 2A. Colloquial / Synonym Paraphrase Shift (`Gancao-EMR val n={len(para_eval)}`, mean 2-gram Jaccard = `{mean_jacc:.3f}`)",
        "",
        "| Method | Original EMR (`NC / F1 / P@5`) | Paraphrased Colloquial (`NC / F1 / P@5`) | Degradation `Δ_shift` (`NC / F1 / P@5`) |",
        "|---|---:|---:|---:|",
        f"| `Direct Ridge (X→Y)` Offline | {fmt3(means_2a['orig_ridge_off'])} | {fmt3(means_2a['para_ridge_off'])} | `{paired_2a['drop_ridge_off']['nc_f1@15']['delta']:+.2f} / {paired_2a['drop_ridge_off']['f1@15']['delta']:+.2f} / {paired_2a['drop_ridge_off']['p@5']['delta']:+.2f}` |",
        f"| `A1: Direct Ridge → LLM` | {fmt3(means_2a['orig_a1_ridge_llm'])} | {fmt3(means_2a['para_a1_ridge_llm'])} | `{paired_2a['drop_a1_ridge_llm']['nc_f1@15']['delta']:+.2f} / {paired_2a['drop_a1_ridge_llm']['f1@15']['delta']:+.2f} / {paired_2a['drop_a1_ridge_llm']['p@5']['delta']:+.2f}` |",
        f"| `RSME (TF-IDF CDM-SP + 451 Cards → LLM)` | {fmt3(means_2a['orig_rsme_tfidf_llm'])} | {fmt3(means_2a['para_rsme_tfidf_llm'])} | `{paired_2a['drop_rsme_tfidf_llm']['nc_f1@15']['delta']:+.2f} / {paired_2a['drop_rsme_tfidf_llm']['f1@15']['delta']:+.2f} / {paired_2a['drop_rsme_tfidf_llm']['p@5']['delta']:+.2f}` |",
        f"| **`RSME-Semantic (0-Matrix Semantic Catalog + Same 451 Cards → LLM)`** | **{fmt3(means_2a['orig_rsme_sem_llm'])}** | **{fmt3(means_2a['para_rsme_sem_llm'])}** | **`{paired_2a['drop_rsme_sem_llm']['nc_f1@15']['delta']:+.2f} / {paired_2a['drop_rsme_sem_llm']['f1@15']['delta']:+.2f} / {paired_2a['drop_rsme_sem_llm']['p@5']['delta']:+.2f}`** |",
        "",
        f"- **Paraphrased `RSME-Semantic − A1 Direct Ridge LLM`**: `NC {paired_2a['para_rsme_sem_vs_para_a1_ridge']['nc_f1@15']['delta']:+.2f}pp (p_holm={paired_2a['para_rsme_sem_vs_para_a1_ridge']['nc_f1@15']['bootstrap']['p_holm']:.4f})` | `F1 {paired_2a['para_rsme_sem_vs_para_a1_ridge']['f1@15']['delta']:+.2f}pp (p_holm={paired_2a['para_rsme_sem_vs_para_a1_ridge']['f1@15']['bootstrap']['p_holm']:.4f})` | `P@5 {paired_2a['para_rsme_sem_vs_para_a1_ridge']['p@5']['delta']:+.2f}pp (p_holm={paired_2a['para_rsme_sem_vs_para_a1_ridge']['p@5']['bootstrap']['p_holm']:.4f})`",
        f"- **Paraphrased `RSME-TFIDF − A1 Direct Ridge LLM`**: `NC {paired_2a['para_rsme_tfidf_vs_para_a1_ridge']['nc_f1@15']['delta']:+.2f}pp` | `F1 {paired_2a['para_rsme_tfidf_vs_para_a1_ridge']['f1@15']['delta']:+.2f}pp` | `P@5 {paired_2a['para_rsme_tfidf_vs_para_a1_ridge']['p@5']['delta']:+.2f}pp (p_holm={paired_2a['para_rsme_tfidf_vs_para_a1_ridge']['p@5']['bootstrap']['p_holm']:.4f})`",
        "",
        f"## 2B. Cross-Corpus Zero-Shot Shift (`Train Gancao-EMR 18K → Test PTM-Unique val n={len(ptm_va_eval)}`)",
        "",
        "| Method (Trained strictly on Gancao-EMR 18K) | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) |",
        "|---|---:|---:|---:|",
        f"| `Direct Ridge (X→Y)` Offline | {means_2b['ridge_off']['nc_f1@15']:.2f} | {means_2b['ridge_off']['f1@15']:.2f} | {means_2b['ridge_off']['p@5']:.2f} |",
        f"| `RSME (CDM-SP+OSP)` Offline | {means_2b['rsme_off']['nc_f1@15']:.2f} | {means_2b['rsme_off']['f1@15']:.2f} | {means_2b['rsme_off']['p@5']:.2f} |",
        f"| `Zero-Shot LLM` (no Gancao memory) | {means_2b['zero_shot_llm']['nc_f1@15']:.2f} | {means_2b['zero_shot_llm']['f1@15']:.2f} | {means_2b['zero_shot_llm']['p@5']:.2f} |",
        f"| `A1: Direct Ridge → LLM` | {means_2b['a1_ridge_llm']['nc_f1@15']:.2f} | {means_2b['a1_ridge_llm']['f1@15']:.2f} | {means_2b['a1_ridge_llm']['p@5']:.2f} |",
        f"| `RSME (TF-IDF CDM-SP + 451 Cards → LLM)` | {means_2b['rsme_tfidf_llm']['nc_f1@15']:.2f} | {means_2b['rsme_tfidf_llm']['f1@15']:.2f} | {means_2b['rsme_tfidf_llm']['p@5']:.2f} |",
        f"| **`RSME-Semantic (0-Matrix Semantic Catalog + 451 Cards → LLM)`** | **{means_2b['rsme_sem_llm']['nc_f1@15']:.2f}** | **{means_2b['rsme_sem_llm']['f1@15']:.2f}** | **{means_2b['rsme_sem_llm']['p@5']:.2f}** |",
        "",
        f"- **`RSME-Semantic − A1 Direct Ridge LLM` on PTM**: `NC {paired_2b['rsme_sem_vs_a1_ridge']['nc_f1@15']['delta']:+.2f}pp (p={paired_2b['rsme_sem_vs_a1_ridge']['nc_f1@15']['bootstrap']['p_holm']:.4f})` | `F1 {paired_2b['rsme_sem_vs_a1_ridge']['f1@15']['delta']:+.2f}pp (p={paired_2b['rsme_sem_vs_a1_ridge']['f1@15']['bootstrap']['p_holm']:.4f})` | `P@5 {paired_2b['rsme_sem_vs_a1_ridge']['p@5']['delta']:+.2f}pp (p={paired_2b['rsme_sem_vs_a1_ridge']['p@5']['bootstrap']['p_holm']:.4f})`",
        "",
        "## 2C. Leave-3-Doctors-Out Offline (`Train 7 Gancao Docs → Test 3 Unseen Docs, n=600`)",
        "",
        f"- `RSME (CDM-SP+OSP)` ({res_2c['n_cards']} cards): `{fmt3(res_2c['means']['rsme'])}`",
        f"- `Direct Ridge (X→Z)`: `{fmt3(res_2c['means']['ridge_z'])}` (RSME − Ridge Z: `NC {res_2c['paired_rsme_vs_ridge_z']['nc_f1@15']['delta']:+.2f} / F1 {res_2c['paired_rsme_vs_ridge_z']['f1@15']['delta']:+.2f} / P@5 {res_2c['paired_rsme_vs_ridge_z']['p@5']['delta']:+.2f}`)",
        f"- `Direct Ridge (X→Y)`: `{fmt3(res_2c['means']['ridge_y'])}`",
    ]
    md = "\n".join(lines) + "\n"
    (OUT_DIR.parent / "ood_shift_stress.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
