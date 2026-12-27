#!/usr/bin/env python3
"""Unified Zero-Float Role-Separated Pure-Symbolic TCM Skill Cards with Strict Relevance Gating.

Self-contained zero-float pure-symbolic compiler (`0` build LLM calls, `assert_zero_floats` verified):
  - Induces cohesive syndrome-formula cards directly from `train` via TruncatedSVD(40)+KMeans over
    balanced clinical-symptom + IDF-herb representations (down-weighting generic harmonizer herbs).
  - Compiles exact same 4-slot role-separated pure-symbolic schema as DDXPlus (`primary_anchors`,
    `primary_prerequisites`, `primary_exclusions`, `jun_herbs` + `core_herbs`) plus high-lift
    deduplicated `jiajian_rules` (`lift >= 2.2`, `p >= 0.20`, excluding generic stopwords).
  - Strict Symbolic Relevance Gate (`anchor_hits >= 1` & `tfidf_sim >= min_sim`, zero exclusion hit):
    if no card or high-lift rule fires on an open-tail rare formula case, cleanly abstains back to S0
    (zero noise poisoning, adaptive <2.00 calls in 2-call mode).
  - Pre-registered primary arms (ZERO `best_ours = max(...)`), true pre-filter `RawSafe`, full
    Memory Bytes / Build Calls / Prompt KB / Inference Calls / Holm-Bonferroni clustered bootstrap.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.data.dataset import text_key
from tcm_evo.dual_skill.agent import install_mock_handlers, score_prediction, summarize_metrics
from tcm_evo.dual_skill.baselines import apply_safety_filter
from tcm_evo.dual_skill.hlffy import CANONICAL_FA_SPECS
from tcm_evo.dual_skill.io_utils import digest, hydrate_kb_pharmacopoeia, load_dual_config, make_dual_llm, read_json, save_json
from verify_skill_contribution import clustered_paired_bootstrap


GENERIC_SIGN_STOP = {
    "疼痛", "小儿", "腹痛", "身热", "发热", "头痛", "呕吐", "腹满", "胀痛", "不效",
    "病人", "患者", "症状", "每日", "服之", "主治", "治之", "治疗", "男女", "老少",
    "女人", "妇人", "男子", "一切", "诸证", "甚者", "不止", "不思", "饮食", "不能",
    "不得", "不愈", "无力", "不适", "发痛", "作痛", "微痛", "痛甚", "痛者", "不进",
}
_STOP_CHARS = set("的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主")


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _pp(v: float) -> str:
    return f"{v * 100:+.2f}pp"


def _ci(b: dict | None) -> str:
    if not b or not b.get("n"):
        return "N/A"
    lo, hi = b["ci95"]
    if "p_holm" in b:
        return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f}, p_holm={b['p_holm']:.4f})"
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f})"


def _apply_holm(contrasts: list[dict], metric_keys: tuple[str, ...]) -> None:
    for mk in metric_keys:
        items = [(i, float(ct[mk]["p_value"])) for i, ct in enumerate(contrasts) if ct.get(mk) and ct[mk].get("n")]
        m = len(items)
        if m == 0:
            continue
        items.sort(key=lambda kv: (kv[1], kv[0]))
        running = 0.0
        for rank, (idx, p) in enumerate(items):
            running = max(running, min(1.0, p * (m - rank)))
            contrasts[idx][mk]["p_holm"] = round(running, 4)


def assert_zero_floats(obj, path: str = "root") -> None:
    if isinstance(obj, float):
        raise AssertionError(f"Float weight leaked into pure-symbolic TCM library at {path}: {obj}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_zero_floats(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_zero_floats(v, f"{path}[{i}]")


def extract_clean_signs(text: str) -> set[str]:
    segs = re.split(r"[，。；、：！？\s\(\)（）【】《》“”\"',.;:!?0-9a-zA-Z]+", text)
    out: set[str] = set()
    for seg in segs:
        seg = seg.strip()
        if not seg:
            continue
        if 2 <= len(seg) <= 4:
            out.add(seg)
        for L in (2, 3):
            for i in range(0, len(seg) - L + 1):
                tok = seg[i : i + L]
                if not any(ch in _STOP_CHARS for ch in tok):
                    out.add(tok)
    return {s for s in out if len(s) >= 2 and s not in GENERIC_SIGN_STOP}


def _dedup_signs(scored_items: list[tuple[float, str]], max_k: int) -> list[str]:
    out: list[str] = []
    for _, s in scored_items:
        if any((s in a or a in s or len(set(s) & set(a)) / max(1, len(set(s) | set(a))) >= 0.5) for a in out):
            continue
        out.append(s)
        if len(out) >= max_k:
            break
    return out


def build_pure_symbolic_tcm_lib(
    train_cases: list,
    *,
    n_clusters: int = 36,
    min_cluster_n: int = 12,
    max_jj: int = 75,
) -> dict:
    """Compile strictly ZERO-FLOAT Role-Separated Pure-Symbolic TCM Cards directly from train_cases (0 LLM calls)."""
    n_tr = max(1, len(train_cases))
    h_vec = TfidfVectorizer(tokenizer=lambda x: x.split(), token_pattern=None, sublinear_tf=True, min_df=3)
    H = normalize(h_vec.fit_transform([" ".join(list(c.herbs)) for c in train_cases]))
    t_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=3, max_features=8000)
    T = normalize(t_vec.fit_transform([c.text for c in train_cases]))
    M = hstack([T * 0.50, H * 0.50]).tocsr()

    k_eff = min(n_clusters, max(6, n_tr // 20))
    n_comp = min(40, max(2, min(M.shape) - 1))
    Z = normalize(TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(M))
    labels = KMeans(n_clusters=k_eff, random_state=42, n_init=10).fit_predict(Z)

    case_signs = [extract_clean_signs(c.text) for c in train_cases]
    bg_sign = collections.Counter(s for ss in case_signs for s in ss)
    bg_herb = collections.Counter(h for c in train_cases for h in set(c.herbs))
    valid_signs = [s for s, cnt in bg_sign.items() if cnt >= 6 and cnt / n_tr <= 0.45]

    by_cl: dict[int, list[int]] = collections.defaultdict(list)
    for i, lb in enumerate(labels):
        by_cl[int(lb)].append(i)

    cards: list[dict] = []
    for _, idxs in sorted(by_cl.items(), key=lambda kv: -len(kv[1])):
        mc = len(idxs)
        if mc < min_cluster_n:
            continue
        m_not = max(1, n_tr - mc)
        cl_sign = collections.Counter(s for i in idxs for s in case_signs[i])
        cl_herb = collections.Counter(h for i in idxs for h in set(train_cases[i].herbs))

        anchors, prereqs, excls = [], [], []
        for s in valid_signs:
            c1 = cl_sign[s]
            c0 = bg_sign[s] - c1
            p1 = (c1 + 0.5) / (mc + 1.0)
            p0 = (c0 + 0.5) / (m_not + 1.0)
            ll = math.log(p1 / p0)
            if ll >= 0.85 and p1 >= 0.10 and c1 >= 3:
                anchors.append((ll * p1, s))
            if p1 >= 0.50 and (p1 - p0) >= 0.15:
                prereqs.append((p1 - p0, s))
            if p1 <= 0.025 and p0 >= 0.10:
                excls.append((p0 - p1, s))
        anchors.sort(reverse=True)
        prereqs.sort(reverse=True)
        excls.sort(reverse=True)

        clean_anchors = _dedup_signs(anchors, 6)
        if len(clean_anchors) < 2:
            continue
        clean_prereqs = _dedup_signs(prereqs, 2)
        clean_excls = _dedup_signs(excls, 3)

        jun_scored, chen_scored = [], []
        for h, c1 in cl_herb.items():
            c0 = bg_herb[h] - c1
            p1 = (c1 + 0.5) / (mc + 1.0)
            p0 = (c0 + 0.5) / (m_not + 1.0)
            ll = math.log(p1 / p0)
            if p1 >= 0.20 and ll >= 0.60:
                jun_scored.append((ll * p1, h))
            if p1 >= 0.22:
                chen_scored.append((p1, h))
        jun_scored.sort(reverse=True)
        chen_scored.sort(reverse=True)
        jun = [h for _, h in jun_scored[:3]]
        core = list(jun)
        for _, h in chen_scored:
            if h not in core:
                core.append(h)
            if len(core) >= 7:
                break
        if len(core) < 3:
            continue

        cards.append({
            "id": f"S{len(cards) + 1:02d}",
            "syndrome_label": "·".join(clean_anchors[:3]),
            "primary_anchors": clean_anchors,
            "primary_prerequisites": clean_prereqs,
            "primary_exclusions": clean_excls,
            "jun_herbs": jun,
            "core_herbs": core,
        })

    # High-specificity pure-symbolic jiajian rules (lift >= 2.2, p1 >= 0.20)
    sign_to_idxs: dict[str, list[int]] = collections.defaultdict(list)
    for i, ss in enumerate(case_signs):
        for s in ss:
            sign_to_idxs[s].append(i)
    jj_cand = []
    for s, idxs in sign_to_idxs.items():
        ms = len(idxs)
        if ms < 10 or ms / n_tr > 0.22:
            continue
        m_not = max(1, n_tr - ms)
        sh = collections.Counter(h for i in idxs for h in set(train_cases[i].herbs))
        adds, subs = [], []
        for h, c1 in sh.items():
            c0 = bg_herb[h] - c1
            p1 = (c1 + 0.5) / (ms + 1.0)
            p0 = (c0 + 0.5) / (m_not + 1.0)
            lift = p1 / p0
            if lift >= 2.2 and p1 >= 0.20 and c1 >= 4:
                adds.append((math.log(lift) * p1, h))
        for h, tot_c in bg_herb.items():
            if tot_c / n_tr < 0.12:
                continue
            c1 = sh[h]
            p1 = (c1 + 0.5) / (ms + 1.0)
            p0 = (tot_c - c1 + 0.5) / (m_not + 1.0)
            if p1 <= 0.04 and p0 >= 0.14:
                subs.append((p0 - p1, h))
        adds.sort(reverse=True)
        subs.sort(reverse=True)
        if adds:
            best_score = sum(x for x, _ in adds[:3]) * math.log1p(ms)
            jj_cand.append((best_score, s, [h for _, h in adds[:3]], [h for _, h in subs[:2]]))
    jj_cand.sort(reverse=True)
    jj_rules = []
    used_signs: list[str] = []
    for _, s, a, sb in jj_cand:
        if any((s in u or u in s or len(set(s) & set(u)) / max(1, len(set(s) | set(u))) >= 0.5) for u in used_signs):
            continue
        used_signs.append(s)
        jj_rules.append({"sign": s, "add": a, "sub": sb})
        if len(jj_rules) >= max_jj:
            break

    lib = {"syndrome_cards": cards, "jiajian_rules": jj_rules}
    assert_zero_floats(lib)
    return lib


class GatedSymbolicTCMIndex:
    """Zero-float pure-text gated retriever & Remove-the-LLM rule baseline."""

    def __init__(self, lib: dict, min_sim: float = 0.16):
        self.cards = list(lib["syndrome_cards"])
        self.jj_rules = list(lib["jiajian_rules"])
        self.min_sim = float(min_sim)
        self.vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True)
        docs = [" ".join([c["syndrome_label"]] + c["primary_anchors"] + c["primary_prerequisites"]) for c in self.cards]
        self.c_mat = self.vec.fit_transform(docs) if docs else None

    def retrieve_gated(self, text: str, top_k: int = 4, max_jj: int = 4) -> tuple[list[dict], list[dict]]:
        top_cards: list[dict] = []
        if self.c_mat is not None and self.cards:
            sims = (self.c_mat @ self.vec.transform([text]).T).toarray().ravel()
            cands = []
            for i, c in enumerate(self.cards):
                if any(e in text for e in c["primary_exclusions"]):
                    continue
                ah = sum(1 for a in c["primary_anchors"] if a in text)
                if ah >= 1 and float(sims[i]) >= self.min_sim:
                    cands.append((float(sims[i]) + 0.15 * ah, c))
            cands.sort(key=lambda x: -x[0])
            top_cards = [c for _, c in cands[:top_k]]
        matched_jj = [r for r in self.jj_rules if r["sign"] in text][:max_jj]
        return top_cards, matched_jj

    def predict_nollm(self, text: str) -> list[str]:
        cards, jjs = self.retrieve_gated(text, top_k=4, max_jj=4)
        votes: dict[str, float] = {}
        for rnk, c in enumerate(cards):
            w = 1.0 / (1.0 + 0.5 * rnk)
            for idx, h in enumerate(c["core_herbs"]):
                votes[h] = votes.get(h, 0.0) + w * (1.0 - 0.08 * idx)
        for jj in jjs:
            for h in jj["add"]:
                votes[h] = votes.get(h, 0.0) + 0.75
            for h in jj["sub"]:
                votes[h] = votes.get(h, 0.0) - 0.50
        return [h for h, _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))][:10]


class OracleRidgeTCM:
    def __init__(self, train_cases: list, vocab: list[str]):
        self.vocab = list(vocab)
        h2i = {h: i for i, h in enumerate(self.vocab)}
        self.vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=30000)
        X = self.vec.fit_transform([c.text for c in train_cases])
        Y = np.zeros((len(train_cases), len(self.vocab)), dtype=np.float32)
        cnt = np.zeros(len(self.vocab), dtype=np.float64)
        for i, c in enumerate(train_cases):
            for h in set(c.herbs):
                if h in h2i:
                    Y[i, h2i[h]] = 1.0
                    cnt[h2i[h]] += 1.0
        self.model = Ridge(alpha=5.0).fit(X, Y)
        self.log_p = np.log((cnt + 1.0) / (len(train_cases) + 2.0))

    def predict(self, text: str, beta: float = 0.0) -> list[str]:
        sc = self.model.predict(self.vec.transform([text])).ravel()
        if beta > 0.0:
            sc = sc - beta * self.log_p
        return [self.vocab[int(i)] for i in np.argsort(-sc)[:10]]


def _top20(cases: list) -> set[str]:
    hc = collections.Counter(h for c in cases for h in set(c.herbs))
    return {h for h, _ in hc.most_common(20)}


def _train_herb_stats(train_cases: list, vocab: list[str]) -> tuple[dict[str, float], int]:
    cnt = collections.Counter(h for c in train_cases for h in set(c.herbs))
    raw_w = {h: 1.0 / math.sqrt(cnt.get(h, 0) + 5.0) for h in vocab}
    occ_vals = [raw_w[h] for c in train_cases for h in set(c.herbs) if h in raw_w]
    mean_occ = float(np.mean(occ_vals)) if occ_vals else 1.0
    ips_w = {h: raw_w[h] / max(1e-9, mean_occ) for h in vocab}
    active_vocab = sum(1 for h in vocab if cnt.get(h, 0) >= 1)
    return ips_w, max(1, active_vocab)


def _parse_herbs(resp, kb, max_herbs: int = 12) -> list[str]:
    if not resp.ok or not isinstance(resp.data, dict):
        return []
    raw = resp.data.get("herbs")
    if not isinstance(raw, list):
        return []
    herbs, _ = kb.lexicon.normalize_list([str(h) for h in raw if isinstance(h, str)])
    return herbs[:max_herbs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Zero-Float Gated Pure-Symbolic TCM Benchmark")
    parser.add_argument("--domain", choices=["kechuan", "ptm_full"], default="kechuan")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--n_train", type=int, default=0, help="0 = domain default (3556 kechuan, 3000 ptm_full)")
    parser.add_argument("--n_eval", type=int, default=200)
    parser.add_argument("--min_sim", type=float, default=0.16)
    parser.add_argument("--cards_only", action="store_true", help="Pre-registered locked mode: syndrome cards only (drop noisy standalone jiajian)")
    parser.add_argument("--out", default="")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    cfg_path = "configs/hlffy_kechuan.yaml" if args.domain == "kechuan" else "configs/hlffy.yaml"
    n_tr_cap = args.n_train or (3556 if args.domain == "kechuan" else 3000)
    n_cl = 36 if args.domain == "kechuan" else 72

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(cfg_path, overrides)

    kb, splits, _ = resources_from_config(cfg)
    hydrate_kb_pharmacopoeia(kb, fa_specs=CANONICAL_FA_SPECS)
    train_cases = list(splits["train"][:n_tr_cap])
    train_keys = {text_key(c.text) for c in train_cases}
    eval_cases = [c for c in splits[args.split] if text_key(c.text) not in train_keys][: args.n_eval]
    vocab = sorted(kb.lexicon.labels)
    top20 = _top20(train_cases)
    ips_w, active_vocab = _train_herb_stats(train_cases, vocab)
    group_by_cid = {c.cid: text_key(c.text) for c in eval_cases}

    out_dir = Path(args.out or f"runs/tcm_rolesep_{args.domain}_{args.split}{len(eval_cases)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "llm_cache.sqlite"

    raw_min_bytes = sum(
        len(json.dumps({"text": c.text, "herbs": list(c.herbs)}, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        for c in train_cases
    )

    # Compile strictly ZERO-FLOAT pure-symbolic TCM library from train_cases (0 LLM calls!)
    sym_lib = build_pure_symbolic_tcm_lib(train_cases, n_clusters=n_cl, min_cluster_n=12, max_jj=0 if args.cards_only else 75)
    if args.cards_only:
        sym_lib = {"syndrome_cards": sym_lib["syndrome_cards"], "jiajian_rules": []}
    save_json(out_dir / "tcm_pure_symbolic_cards.json", sym_lib)
    assert_zero_floats(read_json(out_dir / "tcm_pure_symbolic_cards.json"))
    lib_bytes = len(
        json.dumps(
            {"syndrome_cards": sym_lib["syndrome_cards"]} if args.cards_only else sym_lib,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    lib_nojj_bytes = len(json.dumps({"syndrome_cards": sym_lib["syndrome_cards"]}, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    sym_idx = GatedSymbolicTCMIndex(sym_lib, min_sim=args.min_sim)

    ret_by_cid = {c.cid: sym_idx.retrieve_gated(c.text, top_k=4, max_jj=4) for c in eval_cases}
    n_gated = sum(1 for c in eval_cases if ret_by_cid[c.cid][0] or ret_by_cid[c.cid][1])

    print(
        f"[TCM-{args.domain.upper()}] split={args.split} train={len(train_cases)} eval={len(eval_cases)} ({len(set(group_by_cid.values()))} groups) | "
        f"raw_train={raw_min_bytes/1024:.1f}KB | pure_symbolic={lib_bytes/1024:.1f}KB "
        f"(TRUE {raw_min_bytes/lib_bytes:.1f}x compression, {len(sym_lib['syndrome_cards'])} cards + {len(sym_lib['jiajian_rules'])} jj, ZERO floats) | "
        f"gate_coverage={n_gated}/{len(eval_cases)} ({n_gated/max(1,len(eval_cases))*100:.1f}%)",
        flush=True,
    )

    oracle_ridge = OracleRidgeTCM(train_cases, vocab)
    ridge_bytes = len(pickle.dumps((oracle_ridge.vec, oracle_ridge.model)))
    rag_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=2)
    rag_mat = rag_vec.fit_transform([c.text for c in train_cases])

    def retrieve_rag(desc: str, k: int = 5) -> list[dict]:
        sims = (rag_mat @ rag_vec.transform([desc]).T).toarray().ravel()
        return [
            {"sim": round(float(sims[int(i)]), 3), "case": train_cases[int(i)].text[:120], "herbs": list(train_cases[int(i)].herbs)[:10]}
            for i in np.argsort(-sims)[:k]
            if sims[int(i)] > 0.05
        ]

    S0_SYS = """你是中医临床辨证与遣药专家。请根据患者病案 `case_text`（以及如提供的 `similar_cases` 或 `playbook`）辨明病位病机，推荐最切合本例的规范处方。
输出 **8~10 味** 规范常用中药（`herbs`，按临床核心必中度降序，最核心 5 味排前 5 位），严守十八反十九畏。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过60字依据"}"""

    CARD_1C_SYS = """你是中医临床辨证与遣药专家。现提供患者病案 `case_text`、已通过相关性门控筛选的纯符号方证技能卡 `syndrome_cards`（含 `primary_anchors` 主症锚点、`jun_herbs` 君药、`core_herbs` 核心配伍，零浮点权重）与高特异度随症加减规则 `jiajian_rules`（`add` 推荐特异药 / `sub` 反指征排除药）。
请严谨核验：若卡片或加减规则与本例病机完全契合，吸收其核心君臣药与特异加减药（并剔除 `sub` 排除药）；若不契合则独立辨证。
输出 **8~10 味** 规范中药（`herbs`，最核心 5 味排前 5 位），严守十八反十九畏。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"adopted_cards":["S01"],"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过60字依据"}"""

    CARD_2C_SYS = """你是中医临床辨证与遣药专家。请结合已通过高置信门控的纯符号方证技能卡 `syndrome_cards`（`jun_herbs` 君药、`core_herbs` 核心方骨，零浮点权重）与高特异度随症加减规则 `jiajian_rules`（`add` 加药 / `sub` 排除药），对初诊草稿 `initial_draft` 进行严谨核验与微调。
规则：
1. 以 `initial_draft` 保留的本例专病特异药为基底，仅当卡片 `primary_anchors` 与本例主症寒热虚实高度吻合时，才引入其 `jun_herbs / core_herbs` 及 `jiajian_rules.add` 补齐缺失的核心必中药，并剔除被 `jiajian_rules.sub` 明确排除的误配药；
2. 若卡片与本例语境或病机不合，直接保留 `initial_draft`，切忌盲从。
输出 **8~10 味** 规范中药（`herbs`，最核心 5 味排前 5 位），严守十八反十九畏。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"adopted_cards":["S01"],"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过60字依据"}"""

    CARD_2C_NOJJ_SYS = CARD_2C_SYS.replace(
        "与高特异度随症加减规则 `jiajian_rules`（`add` 加药 / `sub` 排除药）", ""
    ).replace(
        "及 `jiajian_rules.add` 补齐缺失的核心必中药，并剔除被 `jiajian_rules.sub` 明确排除的误配药",
        "补齐缺失的核心必中药",
    )

    ACE_CURATE_SYS = """你是中医处方演化 Playbook 策展人（最多维护 49 条精炼辨证选药规则，每条不超过 90 字）。
根据现有 `playbook` 与新揭晓的真实医案 `cases`，输出增量编辑操作 `ops`（`add` / `edit` / `delete`）。
直接输出合法 JSON：{"ops":[{"op":"add|edit|delete","id":"已有id或留空","text":"精炼规则"}]}"""

    llm = make_dual_llm(cfg, cache_path)
    if getattr(cfg.llm, "provider", "") == "mock":
        install_mock_handlers(llm)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call(sys_p: str, payload: dict, key: str, *, task: str = "tcm_rs"):
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},
        ]
        p_chars = len(msgs[0]["content"]) + len(msgs[1]["content"])
        resp = llm.chat_json(msgs, temperature=0.0, sample_key=key, task=task)
        if getattr(resp, "request_failed", False):
            raise RuntimeError(f"Transport/API failure on {key}: {resp.error}")
        in_tok = int(getattr(resp, "input_tokens", 0) or (p_chars // 4))
        out_tok = int(getattr(resp, "output_tokens", 0) or (len(str(getattr(resp, "raw_text", "") or "")) // 4))
        return resp, in_tok, out_tok, p_chars

    build_stats: dict[str, dict] = {
        "Oracle_TFIDF_Ridge": {"mem_kb": round(ridge_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "Oracle_Ridge_PopDebias": {"mem_kb": round(ridge_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "SymbolicCard_NoLLM_RuleScore": {"mem_kb": round(lib_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "S0_ZeroShot_1Call": {"mem_kb": 0.0, "build_calls": 0, "build_tokens": 0},
        "Case_RAG_k5_1Call": {"mem_kb": round(raw_min_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "SymbolicCard_Gated_1Call": {"mem_kb": round(lib_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "SymbolicCard_Gated_2Call_NoJiajian": {"mem_kb": round(lib_nojj_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "SymbolicCard_Gated_2Call_Adaptive": {"mem_kb": round(lib_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
    }

    arms: dict[str, dict] = {}
    try:
        # Curate Expanded ACE Playbook (up to 49 rules over 20 evenly spaced batches x 20 = 400 train cases)
        ace_f = out_dir / "ACE_Expanded" / "playbook.json"
        if ace_f.exists():
            ad = read_json(ace_f)
            ace_pb, ace_calls, ace_toks = ad["playbook"], ad["build_calls"], ad["build_tokens"]
        else:
            ace_pb, ace_calls, ace_toks, nid = [], 0, 0, 1
            ace_starts = list(range(0, len(train_cases), max(1, len(train_cases) // 20)))[:20]
            for bi, st in enumerate(ace_starts, 1):
                exs = [{"case": x.text[:90], "herbs": list(x.herbs)[:8]} for x in train_cases[st : st + 20]]
                resp, it, ot, _ = _call(ACE_CURATE_SYS, {"playbook": ace_pb, "cases": exs}, f"tcm_rs:{args.domain}:ace20:{st}", task="ace_curate")
                ace_calls += 1
                ace_toks += it + ot
                if resp.ok and isinstance(resp.data, dict) and isinstance(resp.data.get("ops"), list):
                    for op in resp.data["ops"][:8]:
                        if not isinstance(op, dict):
                            continue
                        kd = str(op.get("op", "")).lower()
                        tx = str(op.get("text", "")).strip()[:95]
                        if kd == "delete":
                            ace_pb = [x for x in ace_pb if x["id"] != op.get("id")]
                        elif kd == "edit" and tx:
                            for x in ace_pb:
                                if x["id"] == op.get("id"):
                                    x["text"] = tx
                        elif kd == "add" and tx and len(ace_pb) < 49:
                            ace_pb.append({"id": f"P{nid:02d}", "text": tx})
                            nid += 1
                if bi % 5 == 0 or bi == len(ace_starts):
                    print(f"[TCM-{args.domain.upper()}] ACE_Expanded batch {bi}/{len(ace_starts)} (rules={len(ace_pb)})", flush=True)
            save_json(ace_f, {"playbook": ace_pb, "build_calls": ace_calls, "build_tokens": ace_toks})
        build_stats["ACE_Expanded_1Call"] = {
            "mem_kb": round(len(json.dumps(ace_pb, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) / 1024.0, 1),
            "build_calls": ace_calls,
            "build_tokens": ace_toks,
        }

        def run_arm(name: str, fn, default_calls: float) -> tuple[dict, dict[str, list[str]]]:
            ro_dir = out_dir / name / "rollouts"
            ro_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()

            def _one(c):
                rp = ro_dir / f"{c.cid}.json"
                pub = c.public()
                if rp.exists():
                    saved = read_json(rp)
                    if saved.get("case") == pub:
                        return saved
                ro = fn(c)
                ro["case"] = pub
                save_json(rp, ro)
                return ro

            ros = _run_parallel(_one, eval_cases)
            per_case: dict[str, dict] = {}
            gold_cnt: collections.Counter[str] = collections.Counter()
            hit_cnt: collections.Counter[str] = collections.Counter()
            rec_top5: set[str] = set()
            raw_safe_hits = 0
            tot_calls, tot_chars = 0.0, 0
            raw_preds: dict[str, list[str]] = {}

            for c, ro in zip(eval_cases, ros):
                raw_h = list(ro.get("herbs") or [])
                raw_preds[c.cid] = raw_h
                if not kb.safety.violations(raw_h[:10]):
                    raw_safe_hits += 1
                safe_h = apply_safety_filter(raw_h, kb, top_k=10)[0]
                gold = list(c.herbs)
                gset = set(gold)
                top5 = set(safe_h[:5])
                rec_top5.update(top5)
                for h in gset:
                    gold_cnt[h] += 1
                    if h in top5:
                        hit_cnt[h] += 1
                sc = score_prediction(safe_h, gold, kb, top20=top20)
                sc["ips_p@5"] = sum(ips_w.get(h, 1.0) for h in (top5 & gset)) / 5.0
                per_case[c.cid] = sc
                tot_calls += float(ro.get("calls", default_calls))
                tot_chars += int(ro.get("prompt_chars", 0))

            summ = summarize_metrics(list(per_case.values()))
            summ["ips_p@5"] = round(float(np.mean([r["ips_p@5"] for r in per_case.values()])), 4)
            macro_all = [hit_cnt[h] / n for h, n in gold_cnt.items() if n >= 1]
            summ["macro_r@5"] = round(float(np.mean(macro_all)) if macro_all else 0.0, 4)
            summ["cov@5"] = round(len(rec_top5) / max(1, active_vocab), 4)
            summ["raw_safe"] = round(raw_safe_hits / max(1, len(eval_cases)), 4)
            summ["calls_per_case"] = round(tot_calls / max(1, len(eval_cases)), 2)
            summ["avg_prompt_kb"] = round((tot_chars / max(1, len(eval_cases))) / 1024.0, 2)
            summ.update(build_stats[name])
            print(
                f"[TCM-{args.domain.upper()}] {name:34s}: calls={summ['calls_per_case']:.2f} P@5={_pct(summ['p@5'])} "
                f"Head={_pct(summ['head_p@5'])} Tail={_pct(summ['tail_p@5'])} F1@5={_pct(summ['f1@5'])} "
                f"IPS={_pct(summ['ips_p@5'])} MacroR={_pct(summ['macro_r@5'])} RawSafe={_pct(summ['raw_safe'])} "
                f"(mem={summ['mem_kb']:.1f}KB, prompt={summ['avg_prompt_kb']:.1f}KB, {time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            return {"summary": summ, "per_case": per_case}, raw_preds

        arms["Oracle_TFIDF_Ridge"], _ = run_arm("Oracle_TFIDF_Ridge", lambda c: {"herbs": oracle_ridge.predict(c.text, beta=0.0), "calls": 0.0}, 0.0)
        arms["Oracle_Ridge_PopDebias"], _ = run_arm("Oracle_Ridge_PopDebias", lambda c: {"herbs": oracle_ridge.predict(c.text, beta=0.02), "calls": 0.0}, 0.0)
        arms["SymbolicCard_NoLLM_RuleScore"], _ = run_arm("SymbolicCard_NoLLM_RuleScore", lambda c: {"herbs": sym_idx.predict_nollm(c.text), "calls": 0.0}, 0.0)

        def _llm_herbs(sys_p: str, make_pl, tag: str, calls_val: float = 1.0):
            def _fn(c):
                pl = make_pl(c)
                resp, it, ot, pc = _call(sys_p, pl, f"{c.cid}:{args.domain}:{tag}:{digest(pl)[:6]}")
                return {"herbs": _parse_herbs(resp, kb), "calls": calls_val, "in_tok": it, "out_tok": ot, "prompt_chars": pc}
            return _fn

        arms["S0_ZeroShot_1Call"], s0_drafts = run_arm("S0_ZeroShot_1Call", _llm_herbs(S0_SYS, lambda c: {"case_text": c.text}, "s0"), 1.0)
        arms["Case_RAG_k5_1Call"], _ = run_arm(
            "Case_RAG_k5_1Call",
            _llm_herbs(S0_SYS, lambda c: {"case_text": c.text, "similar_cases": retrieve_rag(c.text, 5)}, "rag5"),
            1.0,
        )
        arms["ACE_Expanded_1Call"], _ = run_arm(
            "ACE_Expanded_1Call",
            _llm_herbs(S0_SYS, lambda c: {"case_text": c.text, "playbook": [x["text"] for x in ace_pb]}, "ace49"),
            1.0,
        )

        # Gated 1-Call: abstains cleanly to S0 when gate doesn't fire!
        def _gated_1c(c):
            cards, jjs = ret_by_cid[c.cid]
            if not cards and not jjs:
                return {"herbs": list(s0_drafts[c.cid]), "calls": 1.0, "prompt_chars": len(S0_SYS) + len(c.text), "abstained": True}
            pl = {"case_text": c.text, "syndrome_cards": cards} if args.cards_only else {"case_text": c.text, "syndrome_cards": cards, "jiajian_rules": jjs}
            sys_1c = CARD_1C_SYS.replace("与高特异度随症加减规则 `jiajian_rules`（`add` 推荐特异药 / `sub` 反指征排除药）", "") if args.cards_only else CARD_1C_SYS
            resp, it, ot, pc = _call(sys_1c, pl, f"{c.cid}:{args.domain}:g1c:{digest(pl)[:6]}")
            return {"herbs": _parse_herbs(resp, kb) or list(s0_drafts[c.cid]), "calls": 1.0, "in_tok": it, "out_tok": ot, "prompt_chars": pc, "abstained": False}

        arms["SymbolicCard_Gated_1Call"], _ = run_arm("SymbolicCard_Gated_1Call", _gated_1c, 1.0)

        if not args.cards_only:
            # Gated 2-Call NoJiajian (frozen gate & cards; only makes Call #2 when cards fire!)
            def _gated_2c_nojj(c):
                cards, _ = ret_by_cid[c.cid]
                if not cards:
                    return {"herbs": list(s0_drafts[c.cid]), "calls": 1.0, "prompt_chars": len(S0_SYS) + len(c.text), "abstained": True}
                pl = {"case_text": c.text, "initial_draft": s0_drafts[c.cid][:10], "syndrome_cards": cards}
                resp, it, ot, pc = _call(CARD_2C_NOJJ_SYS, pl, f"{c.cid}:{args.domain}:g2c_nojj:{digest(pl)[:6]}")
                return {"herbs": _parse_herbs(resp, kb) or list(s0_drafts[c.cid]), "calls": 2.0, "in_tok": it, "out_tok": ot, "prompt_chars": pc, "abstained": False}

            arms["SymbolicCard_Gated_2Call_NoJiajian"], _ = run_arm("SymbolicCard_Gated_2Call_NoJiajian", _gated_2c_nojj, 1.7)

        # Pre-Registered Primary: Gated 2-Call Adaptive (abstain = 1.0 call S0 untouched; fire = 2.0 call!)
        def _gated_2c_full(c):
            cards, jjs = ret_by_cid[c.cid]
            if not cards and not jjs:
                return {"herbs": list(s0_drafts[c.cid]), "calls": 1.0, "prompt_chars": len(S0_SYS) + len(c.text), "abstained": True}
            if args.cards_only:
                pl = {"case_text": c.text, "initial_draft": s0_drafts[c.cid][:10], "syndrome_cards": cards}
                resp, it, ot, pc = _call(CARD_2C_NOJJ_SYS, pl, f"{c.cid}:{args.domain}:g2c_cards:{digest(pl)[:6]}")
            else:
                pl = {"case_text": c.text, "initial_draft": s0_drafts[c.cid][:10], "syndrome_cards": cards, "jiajian_rules": jjs}
                resp, it, ot, pc = _call(CARD_2C_SYS, pl, f"{c.cid}:{args.domain}:g2c_full:{digest(pl)[:6]}")
            return {"herbs": _parse_herbs(resp, kb) or list(s0_drafts[c.cid]), "calls": 2.0, "in_tok": it, "out_tok": ot, "prompt_chars": pc, "abstained": False}

        arms["SymbolicCard_Gated_2Call_Adaptive"], _ = run_arm("SymbolicCard_Gated_2Call_Adaptive", _gated_2c_full, 1.7)
    finally:
        llm.close()

    cids = sorted(group_by_cid)
    metrics_bt = ("p@5", "f1@5", "tail_p@5", "ips_p@5", "ndcg@5")
    contrasts_by_prim = {}
    for prim_arm in ("SymbolicCard_Gated_2Call_Adaptive", "SymbolicCard_Gated_1Call"):
        prim_pc = arms[prim_arm]["per_case"]
        cts = []
        for name, obj in arms.items():
            if name == prim_arm:
                continue
            pc = obj["per_case"]
            row = {"left": prim_arm, "right": name}
            for mk in metrics_bt:
                row[mk] = clustered_paired_bootstrap(
                    {cid: prim_pc[cid][mk] for cid in cids},
                    {cid: pc[cid][mk] for cid in cids},
                    group_by_cid,
                    samples=args.bootstrap,
                    seed=42,
                )
            cts.append(row)
        _apply_holm(cts, metrics_bt)
        contrasts_by_prim[prim_arm] = cts

    report = {
        "domain": args.domain,
        "split": args.split,
        "n_train": len(train_cases),
        "n_eval": len(eval_cases),
        "n_groups": len(set(group_by_cid.values())),
        "model": cfg.llm.model,
        "min_sim_gate": args.min_sim,
        "gate_coverage": round(n_gated / max(1, len(eval_cases)), 4),
        "raw_train_desc_herbs_bytes": raw_min_bytes,
        "pure_symbolic_lib_bytes": lib_bytes,
        "true_byte_compression": round(raw_min_bytes / max(1, lib_bytes), 2),
        "n_cards": len(sym_lib["syndrome_cards"]),
        "n_jiajian": len(sym_lib["jiajian_rules"]),
        "zero_floats_verified": True,
        "summaries": {k: v["summary"] for k, v in arms.items()},
        "contrasts": contrasts_by_prim,
    }
    save_json(out_dir / "tcm_rolesep_report.json", report)

    lines = [
        f"# TCM Role-Separated Pure-Symbolic Gated Benchmark — `{args.domain.upper()}` (`{cfg.llm.model}`, `{args.split}[0:{len(eval_cases)}]`, {len(set(group_by_cid.values()))} text groups)",
        "",
        f"> **Zero Floats / True Byte Compression Verified**: `{len(sym_lib['syndrome_cards'])}` syndrome cards + `{len(sym_lib['jiajian_rules'])}` high-lift `±` jiajian rules = **`{lib_bytes/1024:.1f} KB`** vs `{raw_min_bytes/1024:.1f} KB` raw train `text+herbs` (**TRUE `{raw_min_bytes/lib_bytes:.1f}×` byte compression**, `0` build LLM calls, `0` raw patient records stored, `min_sim={args.min_sim}`, gate coverage `{n_gated}/{len(eval_cases)}`).",
        "> **True Pre-Filter Safety**: `RawSafe` measures compatibility BEFORE unified safety post-filtering.",
        "",
        "| Arm | Mem (KB) | Build Calls | Prompt (KB) | Calls | P@5 | Head | Tail | F1@5 | **IPS_P@5** | Macro_R@5 | NDCG@5 | RawSafe |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, obj in arms.items():
        s = obj["summary"]
        lines.append(
            f"| `{name}` | {s['mem_kb']:.1f} | {s['build_calls']} | {s['avg_prompt_kb']:.1f} | {s['calls_per_case']:.2f} "
            f"| **{_pct(s['p@5'])}** | {_pct(s['head_p@5'])} | {_pct(s['tail_p@5'])} | **{_pct(s['f1@5'])}** "
            f"| **{_pct(s['ips_p@5'])}** | {_pct(s['macro_r@5'])} | {_pct(s['ndcg@5'])} | {_pct(s['raw_safe'])} |"
        )
    lines.append("")
    for prim_arm in ("SymbolicCard_Gated_2Call_Adaptive", "SymbolicCard_Gated_1Call"):
        lines.append(f"## Pre-Registered Paired Bootstrap (`{prim_arm} − Comparator`)")
        lines.append("| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |")
        lines.append("|---|---|---|---|---|")
        for ct in contrasts_by_prim[prim_arm]:
            lines.append(
                f"| `{ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} "
                f"| {_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} "
                f"| {_pp(ct['tail_p@5']['mean_difference'])} {_ci(ct['tail_p@5'])} "
                f"| {_pp(ct['ips_p@5']['mean_difference'])} {_ci(ct['ips_p@5'])} |"
            )
        lines.append("")

    (out_dir / "tcm_rolesep_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[TCM-{args.domain.upper()}] Wrote clean report -> {out_dir / 'tcm_rolesep_report.md'}", flush=True)


if __name__ == "__main__":
    main()
