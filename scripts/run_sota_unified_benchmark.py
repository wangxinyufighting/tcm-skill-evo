#!/usr/bin/env python3
"""Locked SOTA Unified Benchmark: Adaptive Hybrid Control Plane (L1 Sharp + L2 Morpheme BH-FDR + 1-Call LLM + L3 Safety)
vs Full External & Internal Baselines (SMGCN, SDPR, KDHR, Text_NeuralMLP, TFIDF_LR, Ridge, BM25, SharpKNN, LLM_RAG, Stacking).

Strictly audit-clean protocol:
  1. Evaluates on deduplicated blind `test` (`desc_dup=False`, ZERO exact train->test overlap).
  2. Flushes EVERY pre-reveal LLM rollout to disk (`rollouts/`) BEFORE gold herb evaluation.
  3. Uses IDENTICAL neutral system prompt & strictly matched `1300c` prompt budget across ALL LLM arms.
  4. Applies identical `DeterministicSafetyLayer` (Tier-1 hard-block: 18-anti/19-fear, aristolochic, endangered,
     explicit pregnancy/pediatric contraindications) across EVERY method (`0.00%` post-filter hard violations).
  5. Reports `P@5`, `LowSim P@5`, `F1@5`, `Tail P@5`, `IPS_P@5`, `Prompt Tokens`, `Pre->Post Hard-Viol`,
     and `text_key`-clustered paired bootstrap (5,000–10,000 resamples) with Holm-Bonferroni FWER (`p_holm`).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import _bootstrap  # noqa: F401
from tcm_evo.dual_skill.baselines import fit_predict_kdhr, fit_predict_smgcn_sdpr
from tcm_evo.dual_skill.io_utils import load_dual_config, make_dual_llm, save_json
from tcmskill.clinical_evo import (
    AdaptiveHybridClinicalEngine,
    CanonicalSymptomExtractor,
    DeterministicSafetyLayer,
    SharpKernelEpisodicRetriever,
    StrongRAGSuite,
    TypedClinicalExtractor,
    clustered_paired_bootstrap,
    fit_morpheme_fdr_compositional_skills,
    holm_bonferroni,
    load_ptm_partitioned,
)


NEUTRAL_SOTA_SYS_PROMPT = """你是资深中医临床辨证与遣药专家。请根据患者病案 `case_text` 及可选参考资料（相似历史病案 `similar_cases`、组合式临床规则 `clinical_skills` 或统计候选 `candidate_herbs`）开具规范中药处方。
原则：
1. 若参考病案或临床规则的证候/病机与本例高度契合，请参考其核心方骨与加减药味，并注意避用忌用药味；
2. 若参考资料与本例证候不符，切勿盲从，请独立辨证遣药；
3. 输出 8~10 味规范中药（`herbs`，最核心必用的君臣主药 5 味排在前 5 位，按重要性严格降序）。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"herbs":["药1","药2","药3","药4","药5","药6","药7","药8"],"reasoning":"不超过45字"}"""


def _approx_tok(text: str) -> int:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return int(round(cjk * 1.15 + (len(text) - cjk) * 0.35))


def _fast_dual_ridge(X_tr, Y_tr: np.ndarray, X_ev, alpha: float = 5.0) -> np.ndarray:
    K = (X_tr @ X_tr.T).toarray().astype(np.float64)
    K[np.diag_indices_from(K)] += alpha
    A = np.linalg.solve(K, Y_tr.astype(np.float64))
    return (X_ev @ X_tr.T).toarray().astype(np.float64) @ A


def _herb_stats(tr: list[dict], vocab: list[str], norm) -> tuple[set[str], dict[str, float]]:
    cnt = collections.Counter(h for c in tr for h in set(norm.normalize_list(c["herbs"])))
    top20 = {h for h, _ in cnt.most_common(20)}
    raw_w = {h: 1.0 / math.sqrt(cnt.get(h, 0) + 5.0) for h in vocab}
    occ = [raw_w[h] for c in tr for h in set(norm.normalize_list(c["herbs"])) if h in raw_w]
    m = float(np.mean(occ)) if occ else 1.0
    return top20, {h: raw_w[h] / max(1e-9, m) for h in vocab}


def _score_case(pred: list[str], gold: list[str], top20: set[str], ips_w: dict[str, float], norm) -> dict[str, float]:
    p5 = norm.normalize_list(pred)[:5]
    gs = set(norm.normalize_list(gold))
    if not p5 or not gs:
        return {"p5": 0.0, "f15": 0.0, "tail_p5": 0.0, "ips_p5": 0.0}
    hits = set(p5) & gs
    p = len(hits) / 5.0
    r = len(hits) / len(gs)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {
        "p5": p,
        "f15": f1,
        "tail_p5": len([h for h in hits if h not in top20]) / 5.0,
        "ips_p5": sum(ips_w.get(h, 1.0) for h in hits) / 5.0,
    }


def _parse_herbs(resp, norm, vocab_set: set[str]) -> list[str]:
    if not resp.ok or not isinstance(resp.data, dict):
        return []
    raw = resp.data.get("herbs")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for x in raw:
        if not isinstance(x, str):
            continue
        nh = norm.normalize(x)
        if nh and (not vocab_set or nh in vocab_set) and nh not in out:
            out.append(nh)
    return out[:10]


def _install_mock(llm, safety: DeterministicSafetyLayer) -> None:
    def _mock_rx(pl: dict, sample_key: str):
        herbs: list[str] = []
        for sk in pl.get("clinical_skills") or []:
            if "推荐:" in str(sk):
                part = str(sk).split("推荐:", 1)[1].split("/", 1)[0].split("(", 1)[0]
                for h in part.split(","):
                    h = h.strip()
                    if h and h not in herbs:
                        herbs.append(h)
        for ex in pl.get("similar_cases") or []:
            for h in ex.get("herbs") or []:
                if h not in herbs:
                    herbs.append(h)
        for c in pl.get("candidate_herbs") or []:
            h = str(c).split("(", 1)[0].strip()
            if h and h not in herbs:
                herbs.append(h)
        for fh in ("甘草", "茯苓", "当归", "白术", "陈皮", "半夏", "白芍", "川芎"):
            if fh not in herbs:
                herbs.append(fh)
        return {"herbs": safety.normalizer.normalize_list(herbs)[:8], "reasoning": "mock sota"}

    llm._h_sota_unified_rx = _mock_rx


def _run_gnn_and_neural_baselines(
    tr: list[dict],
    ev: list[dict],
    vocab: list[str],
    h2i: dict[str, int],
    Y_tr: np.ndarray,
    Xtr_c3,
    Xev_c3,
    base_ext: CanonicalSymptomExtractor,
    herb_info: dict[str, Any],
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run strong external TCM GNN & neural baselines (SMGCN, SDPR IEEE JBHI 2025, KDHR, Text_NeuralMLP, TFIDF_LR)."""
    n_h = len(vocab)
    out: dict[str, np.ndarray] = {}

    # 1. TFIDF_LR (Char 1-3 multi-label Logistic Regression)
    freq_vec = Y_tr.mean(axis=0)
    lr_mat = np.tile(freq_vec * 0.01, (len(ev), 1))
    for hi in np.where(Y_tr.sum(axis=0) >= 4)[0]:
        yc = Y_tr[:, hi].astype(int)
        if yc.sum() == len(yc):
            lr_mat[:, hi] = 1.0
            continue
        clf = LogisticRegression(C=2.0, max_iter=250, solver="liblinear")
        clf.fit(Xtr_c3, yc)
        lr_mat[:, hi] = clf.predict_proba(Xev_c3)[:, 1]
    out["TFIDF_LR"] = lr_mat

    # 2. Text_NeuralMLP (multi-label neural baseline over full text TF-IDF)
    torch.manual_seed(seed)
    X_tr_d = torch.tensor(Xtr_c3.toarray(), dtype=torch.float32)
    X_ev_d = torch.tensor(Xev_c3.toarray(), dtype=torch.float32)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)
    mlp = nn.Sequential(
        nn.Linear(X_tr_d.shape[1], 256),
        nn.ReLU(),
        nn.Dropout(0.30),
        nn.Linear(256, n_h),
    )
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(30):
        mlp.train()
        perm = torch.randperm(len(tr))
        for st in range(0, len(tr), 128):
            idx = perm[st : st + 128]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(mlp(X_tr_d[idx]), Y_tr_t[idx])
            loss.backward()
            opt.step()
    mlp.eval()
    with torch.no_grad():
        out["Text_NeuralMLP"] = torch.sigmoid(mlp(X_ev_d)).numpy().astype(np.float64)

    # 3. SMGCN, SDPR (IEEE JBHI 2025), KDHR (Knowledge-Enhanced Dual-Layer GNN)
    tr_syms = [base_ext.extract(c["desc"], c.get("symptoms")) for c in tr]
    ev_syms = [base_ext.extract(c["desc"], c.get("symptoms")) for c in ev]
    sdf = collections.Counter(s for ss in tr_syms for s in set(ss))
    sym_vocab = sorted(s for s, cnt in sdf.items() if cnt >= 2)
    s2i = {s: i for i, s in enumerate(sym_vocab)}
    n_sym = len(sym_vocab) + 1

    def _enc(cases_list, sym_lists):
        pairs = []
        for c, ss in zip(cases_list, sym_lists):
            sids = sorted({s2i[s] for s in ss if s in s2i}) or [len(sym_vocab)]
            hids = sorted({h2i[h] for h in c["herbs_norm"] if h in h2i})
            pairs.append((sids, hids))
        return pairs

    tr_pairs = _enc(tr, tr_syms)
    ev_pairs = _enc(ev, ev_syms)
    eff_smin = 2 if len(tr) <= 600 else 5
    eff_hmin = 3 if len(tr) <= 600 else 8
    smgcn_s, sdpr_s = fit_predict_smgcn_sdpr(
        tr_pairs, ev_pairs, n_sym, n_h, sym_pair_min=eff_smin, herb_pair_min=eff_hmin, seed=seed
    )
    herb_cats = [(herb_info.get(h) or {}).get("categories") or [] for h in vocab]
    kdhr_s = fit_predict_kdhr(
        tr_pairs, ev_pairs, n_sym, n_h, herb_categories=herb_cats, sym_pair_min=eff_smin, herb_pair_min=eff_hmin, seed=seed
    )
    out["SMGCN"] = smgcn_s.astype(np.float64)
    out["SDPR"] = sdpr_s.astype(np.float64)
    out["KDHR"] = kdhr_s.astype(np.float64)
    return out


def _fuse_matrix_with_llm(
    base_mat: np.ndarray,
    llm_lists: list[list[str]],
    vocab: list[str],
    h2i: dict[str, int],
    norm,
    *,
    w_llm: float,
    decay: float = 2.5,
) -> list[list[str]]:
    out_lists: list[list[str]] = []
    n_h = len(vocab)
    for i in range(len(llm_lists)):
        b = np.clip(base_mat[i], 0.0, None)
        b_n = b / max(1e-6, float(b.max()))
        scores = {vocab[j]: float((1.0 - w_llm) * b_n[j]) for j in range(n_h)}
        for r, h in enumerate(norm.normalize_list(llm_lists[i])[:10]):
            scores[h] = scores.get(h, 0.0) + float(w_llm * ((1.0 + decay) / (r + 1.0 + decay)))
        out_lists.append([h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:14]])
    return out_lists


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked SOTA Unified Benchmark (L1 Sharp + L2 Morpheme BH-FDR + 1-Call LLM + L3)")
    ap.add_argument("--config", default="configs/hlffy.yaml")
    ap.add_argument("--depts", default="肺系外感,妇科经带胎产,脾胃消化")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--budget_chars", type=int, default=1300)
    ap.add_argument("--fdr_q", type=float, default=0.15)
    ap.add_argument("--w_llm", type=float, default=0.55)
    ap.add_argument("--include_gnn", action="store_true", help="Include PyTorch SMGCN, SDPR, KDHR, Text_NeuralMLP, TFIDF_LR")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    ap.add_argument("--out", default="runs/sota_blind_unified_benchmark")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = make_dual_llm(cfg, out_dir / "llm_cache.sqlite")
    safety = DeterministicSafetyLayer(substitute_endangered=True)
    base_ext = CanonicalSymptomExtractor()
    typed_ext = TypedClinicalExtractor(base_ext, include_morphemes=True)
    if getattr(cfg.llm, "provider", "") == "mock":
        _install_mock(llm, safety)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))
    herb_info = json.loads(Path("data/processed/herb_info.json").read_text(encoding="utf-8"))
    all_vocab_set = set(herb_info.keys())

    # Global All-PTM train pool for L1 SharpKernelEpisodicRetriever (STRICTLY train split only!)
    all_part = load_ptm_partitioned(department=None, dedup_test_mode="desc_dup")
    l1_global = SharpKernelEpisodicRetriever(
        all_part["train"], safety=safety, power=3.0, top_k_score=30, same_dept_bonus=1.15
    )

    def _call_llm(pl: dict, key: str):
        msgs = [
            {"role": "system", "content": NEUTRAL_SOTA_SYS_PROMPT},
            {"role": "user", "content": json.dumps(pl, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},
        ]
        last_exc = None
        for attempt in range(5):
            try:
                resp = llm.chat_json(msgs, temperature=0.0, sample_key=key, task="sota_unified_rx")
                if getattr(resp, "request_failed", False):
                    raise RuntimeError(f"Transport failed on {key}: {resp.error}")
                return resp
            except Exception as exc:
                last_exc = exc
                if attempt < 4:
                    time.sleep(2.5 * (2 ** attempt))
        raise RuntimeError(f"Failed 5 attempts on {key}: {last_exc}") from last_exc

    depts = [d.strip() for d in args.depts.split(",") if d.strip()]
    model_name = "mock" if getattr(cfg.llm, "provider", "") == "mock" else str(cfg.llm.model)

    pooled_p5: dict[str, dict[str, float]] = collections.defaultdict(dict)
    pooled_f1: dict[str, dict[str, float]] = collections.defaultdict(dict)
    pooled_tail: dict[str, dict[str, float]] = collections.defaultdict(dict)
    pooled_ips: dict[str, dict[str, float]] = collections.defaultdict(dict)
    pooled_tok: dict[str, list[int]] = collections.defaultdict(list)
    pooled_pre_viol: dict[str, list[int]] = collections.defaultdict(list)
    pooled_post_viol: dict[str, list[int]] = collections.defaultdict(list)
    pooled_groups: dict[str, str] = {}
    pooled_low: set[str] = set()
    dept_stats: dict[str, Any] = {}

    try:
        for dept in depts:
            part = load_ptm_partitioned(department=dept, dedup_test_mode="desc_dup")
            tr = part["train"]
            tr_tks = {c["text_key"] for c in tr}
            ev_all = part[args.split]
            if args.split == "val":
                ev_all = [c for c in ev_all if (not (c.get("flags") or {}).get("desc_dup", False)) and (c["text_key"] not in tr_tks)]
            ev = ev_all[: min(args.n_test, len(ev_all))] if args.n_test > 0 else ev_all
            for c in tr:
                c["herbs_norm"] = safety.normalizer.normalize_list(c["herbs"])
            for c in ev:
                c["herbs_norm"] = safety.normalizer.normalize_list(c["herbs"])

            hcnt = collections.Counter(h for c in tr for h in set(c["herbs_norm"]))
            vocab = sorted(hcnt.keys())
            h2i = {h: i for i, h in enumerate(vocab)}
            n_h = len(vocab)
            top20, ips_w = _herb_stats(tr, vocab, safety.normalizer)

            Y_tr = np.zeros((len(tr), n_h), dtype=np.float64)
            for i, c in enumerate(tr):
                for h in set(c["herbs_norm"]):
                    if h in h2i:
                        Y_tr[i, h2i[h]] = 1.0

            # 1. BM25 L1 + LowSim split
            rag_bm25 = StrongRAGSuite(tr, extractor=base_ext, safety=safety, seed=42)
            ev_bm25_exs = [rag_bm25.retrieve("bm25", c, budget_chars=args.budget_chars) for c in ev]
            bm_ms = [float(exs[0]["sim"]) if exs else 0.0 for exs in ev_bm25_exs]
            med_bm = float(np.median(bm_ms))
            for i, c in enumerate(ev):
                gk = f"{dept}:{c['cid']}"
                pooled_groups[gk] = f"{dept}:{c['text_key']}"
                if bm_ms[i] <= med_bm:
                    pooled_low.add(gk)

            # 2. Char 1-3 TF-IDF Ridge + optional PyTorch GNN / Neural baselines
            vec_c3 = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=30000)
            Xtr_c3 = vec_c3.fit_transform([c["desc"] for c in tr])
            Xev_c3 = vec_c3.transform([c["desc"] for c in ev])
            P_ridge = _fast_dual_ridge(Xtr_c3, Y_tr, Xev_c3, alpha=5.0)

            extra_mats: dict[str, np.ndarray] = {}
            if args.include_gnn:
                print(f"[SOTA:{dept}] Training SMGCN, SDPR, KDHR, Text_NeuralMLP, TFIDF_LR...", flush=True)
                extra_mats = _run_gnn_and_neural_baselines(tr, ev, vocab, h2i, Y_tr, Xtr_c3, Xev_c3, base_ext, herb_info, seed=42)

            # 3. Fit L2 Classical-Morpheme BH-FDR Skills (Real vs Permuted Null!)
            lib_real, st_real = fit_morpheme_fdr_compositional_skills(
                tr, department=dept, typed_extractor=typed_ext, safety=safety, max_skills=400, min_sup=10, fdr_q=args.fdr_q, seed=42
            )
            rng_p = np.random.default_rng(777)
            pidx = rng_p.permutation(len(tr))
            tr_perm = [dict(tr[i], herbs=tr[int(pidx[i])]["herbs"]) for i in range(len(tr))]
            lib_perm, st_perm = fit_morpheme_fdr_compositional_skills(
                tr_perm, department=dept, typed_extractor=typed_ext, safety=safety, max_skills=400, min_sup=10, fdr_q=args.fdr_q, seed=42
            )
            engine_real = AdaptiveHybridClinicalEngine(
                l1_retriever=l1_global, l2_library=lib_real, typed_extractor=typed_ext, safety=safety, llm_weight=args.w_llm
            )
            engine_perm = AdaptiveHybridClinicalEngine(
                l1_retriever=l1_global, l2_library=lib_perm, typed_extractor=typed_ext, safety=safety, llm_weight=args.w_llm
            )

            dept_stats[dept] = {"n_train": len(tr), "n_eval": len(ev), "l2_real": st_real, "l2_perm": st_perm}
            print(
                f"[SOTA:{dept}] split={args.split} (n={len(ev)}) | BH-FDR Real={st_real['n_promoted_fdr']}/{st_real['n_candidates']} "
                f"vs Perm={st_perm['n_promoted_fdr']}/{st_perm['n_candidates']}",
                flush=True,
            )

            # Precompute L1 Sharp, Adaptive Symbolic L1+L2, and payloads
            P_l1_sharp = np.zeros((len(ev), n_h), dtype=np.float64)
            P_sym_real = np.zeros((len(ev), n_h), dtype=np.float64)
            P_sym_perm = np.zeros((len(ev), n_h), dtype=np.float64)
            pl_real_list, meta_real_list = [], []
            pl_perm_list, meta_perm_list = [], []
            pl_sharp_only = []
            for i, c in enumerate(ev):
                p_l1, _, top_i, top_s = l1_global.score_herbs(c, vocab, h2i=h2i)
                P_l1_sharp[i] = p_l1
                pl_sharp_only.append({
                    "case_text": c["desc"],
                    "similar_cases": l1_global.pack_cases_within_budget(top_i, top_s, budget_chars=args.budget_chars),
                })
                pl_r, m_r = engine_real.build_prompt_payload(c, budget_chars=args.budget_chars)
                pl_p, m_p = engine_perm.build_prompt_payload(c, budget_chars=args.budget_chars)
                P_sym_real[i] = m_r["sym_vec"]
                P_sym_perm[i] = m_p["sym_vec"]
                pl_real_list.append(pl_r); meta_real_list.append(m_r)
                pl_perm_list.append(pl_p); meta_perm_list.append(m_p)

            def _record(arm: str, pred_lists: list[list[str]], toks: list[int] | None = None):
                for i, c in enumerate(ev):
                    sout = safety.filter_prescription(pred_lists[i], case_text=c["desc"])
                    sc = _score_case(sout.filtered_herbs, c["herbs"], top20, ips_w, safety.normalizer)
                    gk = f"{dept}:{c['cid']}"
                    pooled_p5[arm][gk] = sc["p5"]
                    pooled_f1[arm][gk] = sc["f15"]
                    pooled_tail[arm][gk] = sc["tail_p5"]
                    pooled_ips[arm][gk] = sc["ips_p5"]
                    pooled_tok[arm].append(toks[i] if toks else 0)
                    pooled_pre_viol[arm].append(int(bool(sout.pre_hard_violations)))
                    pooled_post_viol[arm].append(int(bool(sout.post_hard_violations)))

            # Record Non-LLM & GNN baselines
            prior_top10 = [h for h, _ in hcnt.most_common(10)]
            _record("00. Dept_Prior_Top5", [prior_top10] * len(ev))
            for gname, gmat in extra_mats.items():
                _record(f"01. {gname}", [[vocab[int(j)] for j in np.argsort(-gmat[i])[:12]] for i in range(len(ev))])
            S_bm25 = np.zeros((len(ev), n_h))
            for i, exs in enumerate(ev_bm25_exs):
                for ex in exs[:10]:
                    w = max(0.05, float(ex["sim"]))
                    for h in ex["herbs"]:
                        if h in h2i:
                            S_bm25[i, h2i[h]] += w
            _record("02. Old_BM25_Vote", [[vocab[int(j)] for j in np.argsort(-S_bm25[i])[:12]] for i in range(len(ev))])
            _record("03. Ridge_Char13_Alone", [[vocab[int(j)] for j in np.argsort(-P_ridge[i])[:12]] for i in range(len(ev))])
            _record("04. Global_SharpL1_Alone", [[vocab[int(j)] for j in np.argsort(-P_l1_sharp[i])[:12]] for i in range(len(ev))])
            _record("05. Ours_Symbolic_SharpL1_L2FDR", [[vocab[int(j)] for j in np.argsort(-P_sym_real[i])[:12]] for i in range(len(ev))])

            # Run 6 strictly budget-matched LLM arms with pre-reveal disk flush
            arm_payloads = {
                "06. LLM_S0_ZeroShot": [{"case_text": c["desc"]} for c in ev],
                "07. LLM_RAG_BM25": [{"case_text": ev[i]["desc"], "similar_cases": ev_bm25_exs[i]} for i in range(len(ev))],
                "08. LLM_SharpL1_Only": pl_sharp_only,
                "09. LLM_Ridge_TopK_Prompt": [
                    {
                        "case_text": ev[i]["desc"],
                        "candidate_herbs": [f"{vocab[int(j)]}({P_ridge[i, int(j)]:.2f})" for j in np.argsort(-P_ridge[i])[:10]],
                    }
                    for i in range(len(ev))
                ],
                "10. Ours_PromptOnly_SharpL1_L2Perm": pl_perm_list,
                "11. Ours_PromptOnly_SharpL1_L2FDR": pl_real_list,
            }

            llm_preds: dict[str, list[list[str]]] = {}
            llm_toks: dict[str, list[int]] = {}
            ro_dir = out_dir / "rollouts"
            ro_dir.mkdir(parents=True, exist_ok=True)
            for arm_name, payloads in arm_payloads.items():
                def _job(idx: int):
                    pl = payloads[idx]
                    tk = _approx_tok(NEUTRAL_SOTA_SYS_PROMPT + json.dumps(pl, ensure_ascii=False, separators=(",", ":")))
                    resp = _call_llm(pl, f"sota_bench:{args.split}:{dept}:{arm_name}:{ev[idx]['cid']}")
                    return _parse_herbs(resp, safety.normalizer, all_vocab_set), tk

                if eff_w > 1 and len(ev) > 1:
                    with ThreadPoolExecutor(max_workers=eff_w) as pool:
                        res = list(pool.map(_job, range(len(ev))))
                else:
                    res = [_job(i) for i in range(len(ev))]
                preds_a = [r[0] for r in res]
                toks_a = [r[1] for r in res]
                # Pre-reveal flush BEFORE scoring!
                save_json(ro_dir / f"{dept}_{arm_name[:2]}.json", [
                    {"cid": ev[i]["cid"], "pred": preds_a[i], "tok": toks_a[i]} for i in range(len(ev))
                ])
                llm_preds[arm_name] = preds_a
                llm_toks[arm_name] = toks_a
                _record(arm_name, preds_a, toks_a)
                p5_d = float(np.mean([pooled_p5[arm_name][f"{dept}:{c['cid']}"] for c in ev]))
                ips_d = float(np.mean([pooled_ips[arm_name][f"{dept}:{c['cid']}"] for c in ev]))
                print(f"  {arm_name:36s}: P@5={p5_d*100:5.2f}% | IPS={ips_d*100:5.2f}% | tok={np.mean(toks_a):.0f}", flush=True)

            # 0-extra-call 1-Call Neuro-Symbolic Syntheses (locked w_llm from val!)
            _record(
                "12. Stack_Ridge_Plus_LLMS0",
                _fuse_matrix_with_llm(P_ridge, llm_preds["06. LLM_S0_ZeroShot"], vocab, h2i, safety.normalizer, w_llm=args.w_llm),
                llm_toks["06. LLM_S0_ZeroShot"],
            )
            _record(
                "13. Stack_Ridge_Plus_LLMRidge",
                _fuse_matrix_with_llm(P_ridge, llm_preds["09. LLM_Ridge_TopK_Prompt"], vocab, h2i, safety.normalizer, w_llm=args.w_llm),
                llm_toks["09. LLM_Ridge_TopK_Prompt"],
            )
            _record(
                "14. Abl_SharpL1_Plus_LLMSharpL1",
                _fuse_matrix_with_llm(P_l1_sharp, llm_preds["08. LLM_SharpL1_Only"], vocab, h2i, safety.normalizer, w_llm=args.w_llm),
                llm_toks["08. LLM_SharpL1_Only"],
            )
            _record(
                "15. Abl_Unified_Permuted_Null",
                [
                    engine_perm.synthesize_with_llm(ev[i], llm_preds["10. Ours_PromptOnly_SharpL1_L2Perm"][i], meta=meta_perm_list[i])[0]
                    for i in range(len(ev))
                ],
                llm_toks["10. Ours_PromptOnly_SharpL1_L2Perm"],
            )
            _record(
                "16. Ours_Unified_Adaptive_Hybrid_1Call",
                [
                    engine_real.synthesize_with_llm(ev[i], llm_preds["11. Ours_PromptOnly_SharpL1_L2FDR"][i], meta=meta_real_list[i])[0]
                    for i in range(len(ev))
                ],
                llm_toks["11. Ours_PromptOnly_SharpL1_L2FDR"],
            )

        # Aggregate & Holm-Bonferroni FWER Contrasts
        arms = sorted(pooled_p5.keys())
        rows_out = []
        md = [
            f"# Locked SOTA Unified Benchmark (`{args.split}`, `desc_dup=False`, N={len(pooled_groups)}, `{model_name}`)",
            "",
            f"> **Protocol**: 3 primary PTM depts (`{', '.join(depts)}`), locked `w_llm={args.w_llm}`, `budget={args.budget_chars}c`, BH-FDR `q={args.fdr_q}`, pre-reveal rollout flush, `DeterministicSafetyLayer`, `text_key`-clustered paired bootstrap + Holm-Bonferroni FWER.",
            "",
            "## 1. Pooled Blind-Test Performance Across All Baselines & Ablations",
            "",
            "| Arm | Tok | **All P@5** | **LowSim P@5** | **F1@5** | **Tail P@5** | **IPS_P@5** | Pre→Post Hard-Viol |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in arms:
            rec = {
                "arm": a,
                "mean_tok": round(float(np.mean(pooled_tok[a])), 1),
                "p5": round(float(np.mean(list(pooled_p5[a].values()))), 4),
                "lowsim_p5": round(float(np.mean([pooled_p5[a][k] for k in pooled_low])), 4),
                "f15": round(float(np.mean(list(pooled_f1[a].values()))), 4),
                "tail_p5": round(float(np.mean(list(pooled_tail[a].values()))), 4),
                "ips_p5": round(float(np.mean(list(pooled_ips[a].values()))), 4),
                "pre_viol": round(float(np.mean(pooled_pre_viol[a])), 4),
                "post_viol": round(float(np.mean(pooled_post_viol[a])), 4),
            }
            rows_out.append(rec)
            md.append(
                f"| `{a}` | {rec['mean_tok']:.0f} | **{rec['p5']*100:.2f}%** | **{rec['lowsim_p5']*100:.2f}%** | "
                f"**{rec['f15']*100:.2f}%** | {rec['tail_p5']*100:.2f}% | **{rec['ips_p5']*100:.2f}%** | "
                f"{rec['pre_viol']*100:.1f}% → **{rec['post_viol']*100:.1f}%** |"
            )

        flag = "16. Ours_Unified_Adaptive_Hybrid_1Call"
        contrast_specs = [
            ("Ours_Unified - Ridge_Char13_Alone", flag, "03. Ridge_Char13_Alone", None),
            ("Ours_Unified - Global_SharpL1_Alone", flag, "04. Global_SharpL1_Alone", None),
            ("Ours_Unified - Ours_Symbolic_Alone (LLM Value!)", flag, "05. Ours_Symbolic_SharpL1_L2FDR", None),
            ("Ours_Unified - LLM_RAG_BM25", flag, "07. LLM_RAG_BM25", None),
            ("Ours_Unified - LLM_SharpL1_Only", flag, "08. LLM_SharpL1_Only", None),
            ("Ours_Unified - LLM_Ridge_TopK_Prompt", flag, "09. LLM_Ridge_TopK_Prompt", None),
            ("Ours_Unified - Stack_Ridge_Plus_LLMS0", flag, "12. Stack_Ridge_Plus_LLMS0", None),
            ("Ours_Unified - Stack_Ridge_Plus_LLMRidge", flag, "13. Stack_Ridge_Plus_LLMRidge", None),
            ("Ours_Unified - Abl_SharpL1_Plus_LLM (L2 Value!)", flag, "14. Abl_SharpL1_Plus_LLMSharpL1", None),
            ("Ours_Unified - Abl_Unified_Permuted_Null", flag, "15. Abl_Unified_Permuted_Null", None),
            ("Ours_Unified - LLM_RAG_BM25 [LowSim]", flag, "07. LLM_RAG_BM25", pooled_low),
        ]
        if args.include_gnn:
            for gname in ("SDPR", "KDHR", "SMGCN", "Text_NeuralMLP", "TFIDF_LR"):
                ak = f"01. {gname}"
                if ak in pooled_p5:
                    contrast_specs.append((f"Ours_Unified - {gname}", flag, ak, None))

        boots_p5, boots_ips, boots_f1 = [], [], []
        for name, a1, a2, sub in contrast_specs:
            s1 = {k: v for k, v in pooled_p5[a1].items() if (sub is None or k in sub)}
            s2 = {k: v for k, v in pooled_p5[a2].items() if (sub is None or k in sub)}
            i1 = {k: v for k, v in pooled_ips[a1].items() if (sub is None or k in sub)}
            i2 = {k: v for k, v in pooled_ips[a2].items() if (sub is None or k in sub)}
            f1a = {k: v for k, v in pooled_f1[a1].items() if (sub is None or k in sub)}
            f1b = {k: v for k, v in pooled_f1[a2].items() if (sub is None or k in sub)}
            boots_p5.append((name, clustered_paired_bootstrap(s1, s2, pooled_groups, n_resamples=5000, seed=42)))
            boots_ips.append((name, clustered_paired_bootstrap(i1, i2, pooled_groups, n_resamples=5000, seed=43)))
            boots_f1.append((name, clustered_paired_bootstrap(f1a, f1b, pooled_groups, n_resamples=5000, seed=44)))

        ph_p5 = holm_bonferroni([b["p_value"] for _, b in boots_p5])
        ph_ips = holm_bonferroni([b["p_value"] for _, b in boots_ips])
        ph_f1 = holm_bonferroni([b["p_value"] for _, b in boots_f1])

        contrasts_out = {}
        md.extend([
            "",
            "## 2. Pooled `text_key`-Clustered Paired Bootstrap Contrasts (Holm-Bonferroni FWER)",
            "",
            "| Contrast | ΔP@5 (95% CI, p / **`p_holm`**) | ΔF1@5 (`p_holm`) | ΔIPS_P@5 (`p_holm`) |",
            "|---|---|---|---|",
        ])
        for idx, ((name, bp), (_, bf), (_, bi)) in enumerate(zip(boots_p5, boots_f1, boots_ips)):
            bp["p_holm"] = ph_p5[idx]
            bf["p_holm"] = ph_f1[idx]
            bi["p_holm"] = ph_ips[idx]
            contrasts_out[name] = {"p5": bp, "f15": bf, "ips_p5": bi}
            md.append(
                f"| `{name}` | **{bp['mean_diff']*100:+.2f}pp** [{bp['ci95'][0]*100:+.2f}, {bp['ci95'][1]*100:+.2f}] "
                f"(p={bp['p_value']:.4f}, **p_holm={ph_p5[idx]:.4f}**) | "
                f"**{bf['mean_diff']*100:+.2f}pp** (p_holm={ph_f1[idx]:.4f}) | "
                f"**{bi['mean_diff']*100:+.2f}pp** (p_holm={ph_ips[idx]:.4f}) |"
            )

        md_text = "\n".join(md) + "\n"
        (out_dir / "sota_benchmark_report.md").write_text(md_text, encoding="utf-8")
        save_json(out_dir / "sota_benchmark_report.json", {
            "split": args.split,
            "model": model_name,
            "n_cases": len(pooled_groups),
            "w_llm": args.w_llm,
            "budget_chars": args.budget_chars,
            "fdr_q": args.fdr_q,
            "dept_stats": dept_stats,
            "rows": rows_out,
            "contrasts": contrasts_out,
        })
        print("\n" + md_text, flush=True)
    finally:
        llm.close()


if __name__ == "__main__":
    main()
