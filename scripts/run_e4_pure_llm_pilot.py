#!/usr/bin/env python3
"""E4 Pure-LLM External Memory Pilot (Full 3,000-Case Stream, Matched Call Budgets, Zero System-1 Ranker).

Evaluates strictly FROZEN-LLM external memory methods on `val` with:
  - ZERO System-1 numeric ranker at inference time
  - ZERO external card-weight RRF voting in any LLM arm
  - 100% zero-memory Track-1 `d1` drafts for both train consolidation and eval
  - Full-stream (3,000-case) curation for verbal memory baselines (`ACE_Playbook`,
    `Dynamic_Cheatsheet`, `ExpeL`) reusing the zero-memory train drafts (zero extra train S0 calls)
  - Partial rollout reuse from prior `val` runs so extended slices (`val[200:300]`) incur no duplicate calls
  - Unified 十八反/十九畏 safety post-filtering across all arms + Holm-Bonferroni clustered bootstrap
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.data.dataset import text_key
from tcm_evo.dual_skill import prompts
from tcm_evo.dual_skill.agent import install_mock_handlers, score_prediction, summarize_metrics
from tcm_evo.dual_skill.baselines import apply_safety_filter
from tcm_evo.dual_skill.hlffy import (
    CANONICAL_FA_SPECS,
    HLFFYMemory,
    _GENERIC_SYMBOLIC_TRIGGERS,
    extract_hlffy_features,
)
from tcm_evo.dual_skill.io_utils import (
    digest,
    hydrate_kb_pharmacopoeia,
    load_dual_config,
    make_dual_llm,
    read_json,
    save_json,
)
from tcm_evo.dual_skill.schema import DeliberativeOutput
from verify_skill_contribution import clustered_paired_bootstrap


DISTILLED_1CALL_OR_FREECONSULT_PROMPT = """你是中医临床辨证与遣药专家。现提供患者病案 `case_text`，以及从既往已揭晓医案库蒸馏归纳出的纯文本【实证方证技能卡（distilled_skill_cards）】、【随症加减正负残差规则（jiajian_residual_skills，含特异性加药 `add_herbs` 与反指征排除药 `subtract_herbs`）】与【随症实证药表（distilled_sign_rules）】（如有极高相似既往原案还会提供 `high_sim_anchors`；均不知道真实原方）。

请严格遵循以下辨证与会诊规范：
1. 先依据 `case_text` 独立辨明寒热虚实、病位病机与语体（`历代古方` 或 `现代药典`），逐一核查每张技能卡的 `li`、`fa` 与 `contraindications`（反指征），给出核验结论 `consultation_fit`（`"high"` / `"partial"` / `"mismatch"`）及采纳卡片编号 `adopted_cards`（若主症或寒热虚实冲突，必须果断判 `"mismatch"` 且 `adopted_cards=[]`，切勿盲从）。
2. 当卡片、残差规则或高相似原案契合时，采用“方骨 + 随症加减”范式：以契合方证卡的骨架为基础，重点结合 `jiajian_residual_skills` 中的 `add_herbs` 补齐专病特异长尾药，并剔除被 `subtract_herbs` 排除的不合证候药（避免用泛化头药挤占前 5 位特异主药）。
3. 输出 **8~10 味** 规范词表内中药（`herbs`，按临床核心必中度降序，最核心必中 5 味排前 5 位），严守十八反十九畏。

直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"consultation_fit":"high|partial|mismatch","adopted_cards":["F001"],"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过80字的核验与遣药依据"}"""

DISTILLED_CRITIQUE_PROMPT = """你是中医临床辨证与遣药专家。请结合纯文本实证技能记忆对初诊草稿 `initial_draft` 进行严谨的临床核验与重排（不知道真实原方）。
输入包含：
- `case_text`：患者原始病案；
- `initial_draft`：未参考技能库时的初诊草案（常保留切合本例的特异长尾药，但也可能遗漏古方经典配伍）；
- `distilled_skill_cards`：实证方证技能卡（含 `empirical_herb_profile` 出现率 `rate`、特异度 `lift` 与反指征 `contraindications`）；
- `jiajian_residual_skills`：Stage-4 随症加减正负残差规则（见特定主症时应特异性加入的 `add_herbs` 与应排除的 `subtract_herbs`）；
- `distilled_sign_rules`：随症实证药表；
- `high_sim_anchors`（如有）：极高相似或卡片未充分覆盖时的既往原案参考；
- `distilled_candidate_pool`：融合方证与随症正负残差的综合候选药池（附溯源说明）。

请严格执行：
1. 核查每张技能卡是否与本例寒热虚实/主症一致；若明显不契合或命中反指征，必须判 `"mismatch"` 并以 `initial_draft` 为主。
2. 当卡片或高相似原案契合时，采用“初诊特异药 + 方证骨架 + 随症正负加减”融合：优先提权被多源交叉印证及 `jiajian_residual_skills.add_herbs` 强支持的核心与特异长尾药，并剔除被 `subtract_herbs` 明确排除的误配药。
3. 输出 **8~10 味** 规范词表内中药（`herbs`，前 5 位最核心），严守十八反十九畏。

直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"consultation_fit":"high|partial|mismatch","adopted_cards":["F001"],"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过80字的核验与重排依据"}"""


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


def _strip_sign_prefix(sign: str) -> str:
    return sign.split(":", 1)[1] if ":" in sign else sign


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


def _rrf_two_llm_lists(h1: list[str], h2: list[str], w1: float = 0.90, w2: float = 1.00) -> list[str]:
    rrf: dict[str, float] = {}
    for rnk, h in enumerate(h1[:12]):
        rrf[h] = rrf.get(h, 0.0) + w1 / (3.0 + rnk)
    for rnk, h in enumerate(h2[:12]):
        rrf[h] = rrf.get(h, 0.0) + w2 / (3.0 + rnk)
    return [h for h, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))][:12]


def _score_arm(
    preds_by_cid: dict[str, list[str]],
    raw_safe_hits: int,
    eval_cases: list,
    kb,
    top20: set[str],
    ips_w: dict[str, float],
    active_vocab: int,
    calls_per_case: float,
    extra: dict | None = None,
) -> dict:
    per_case: dict[str, dict] = {}
    gold_cnt: collections.Counter[str] = collections.Counter()
    hit_cnt: collections.Counter[str] = collections.Counter()
    rec_top5: set[str] = set()
    for c in eval_cases:
        pred = preds_by_cid[c.cid]
        gold = list(c.herbs)
        gset = set(gold)
        top5 = set(pred[:5])
        rec_top5.update(top5)
        for h in gset:
            gold_cnt[h] += 1
            if h in top5:
                hit_cnt[h] += 1
        sc = score_prediction(pred, gold, kb, top20=top20)
        sc["ips_p@5"] = sum(ips_w.get(h, 1.0) for h in (top5 & gset)) / 5.0
        per_case[c.cid] = sc
    summ = summarize_metrics(list(per_case.values()))
    summ["ips_p@5"] = round(float(np.mean([r["ips_p@5"] for r in per_case.values()])), 4)
    macro_all = [hit_cnt[h] / n for h, n in gold_cnt.items() if n >= 1]
    summ["macro_r@5"] = round(float(np.mean(macro_all)) if macro_all else 0.0, 4)
    summ["cov@5"] = round(len(rec_top5) / max(1, active_vocab), 4)
    summ["unique_herbs@5"] = len(rec_top5)
    summ["raw_safety"] = round(raw_safe_hits / max(1, len(eval_cases)), 4)
    summ["calls_per_case"] = round(float(calls_per_case), 2)
    out = {"summary": summ, "per_case": per_case}
    if extra:
        out["meta"] = extra
    return out


# ============================================================================
# Standalone Distilled Symbolic Card Library + Pure-JSON TF-IDF Card Retriever
# ============================================================================

def distill_standalone_card_library(readable_skills: dict, train_cases: list, kb) -> dict:
    """Enrich `skills_lffy_readable.json` with high-purity empirical card & sign profiles
    strictly from `train_cases` (100% pure editable JSON, zero System-1 matrices).

    Uses the FULL learned routing feature space (`症:`, `自悟症:`, `复症:`, `症根:`, `特征:`, `人群:`, `语体:`)
    when matching card members and computing empirical profiles, while cleaning literal `triggers`
    and preserving canonical high-probability core herbs alongside their specificity lift.
    """
    out = copy.deepcopy(readable_skills)
    learned_signs = set(
        out.get("stage0_learned_clinical_signs")
        or out.get("stage0_learned_clinical_signs_sample")
        or []
    )
    cues = dict(out.get("discovered_cues") or {})
    n_tr = max(1, len(train_cases))

    herb_cnt: collections.Counter[str] = collections.Counter()
    sign_cnt: collections.Counter[str] = collections.Counter()
    sign_base_df: collections.Counter[str] = collections.Counter()
    sign_herb_cnt: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    tr_records: list[tuple[set[str], set[str], set[str], str]] = []

    for c in train_cases:
        gset = set(c.herbs)
        for h in gset:
            herb_cnt[h] += 1
        sg, _, _ = extract_hlffy_features(c.text, None, kb, learned_signs, cues)
        clean_disp = {
            s
            for s in sg
            if "∧" not in s
            and s.startswith(("症:", "自悟症:", "特征:", "人群:"))
            and len(_strip_sign_prefix(s)) >= 2
            and s != "人群:通用"
        }
        bases = {_strip_sign_prefix(s) for s in clean_disp}
        tr_records.append((set(sg), bases, gset, c.text))
        for b in bases:
            sign_base_df[b] += 1
        for s in clean_disp:
            sign_cnt[s] += 1
            for h in gset:
                sign_herb_cnt[s][h] += 1

    base_p = {h: (cnt + 1.0) / (n_tr + 2.0) for h, cnt in herb_cnt.items()}

    for card in out.get("stage3_formula_syndrome_cards") or []:
        trigs = [
            str(t).strip()
            for t in (card.get("triggers") or [])
            if "∧" not in str(t) and str(t).strip() not in _GENERIC_SYMBOLIC_TRIGGERS and len(str(t).strip()) >= 2
        ]
        card["triggers"] = trigs
        core_h = set(card.get("jun_herbs") or []) | set(card.get("chen_herbs") or [])
        pos_sigs = {k: float(w) for k, w in (card.get("routing_positive_signs") or {}).items()}
        neg_sigs = {k: abs(float(w)) for k, w in (card.get("routing_contraindications") or {}).items()}

        scored_members: list[tuple[float, int]] = []
        for idx_tr, (full_sg, _, gset, txt) in enumerate(tr_records):
            h_hit = len(core_h & gset)
            if h_hit < 1:
                continue
            r_sc = sum(w for k, w in pos_sigs.items() if k in full_sg) - 0.80 * sum(w for k, w in neg_sigs.items() if k in full_sg)
            t_lit = sum(1 for t in trigs if t in txt)
            tot_sc = r_sc + 0.15 * t_lit
            if tot_sc > 0.02 or h_hit >= 3:
                scored_members.append((tot_sc + 0.15 * h_hit, idx_tr))
        scored_members.sort(key=lambda x: (-x[0], x[1]))
        target_m = max(18, min(140, int(2.5 * max(12, int(card.get("n_cases", 20))))))
        chosen_idx = [i for _, i in scored_members[:target_m]]

        mem_cnt = len(chosen_idx)
        mem_h: collections.Counter[str] = collections.Counter()
        mem_sg: collections.Counter[str] = collections.Counter()
        ex_snips: list[str] = []
        seen_snips: set[str] = set()
        for i in chosen_idx:
            _, bases, gset, txt = tr_records[i]
            for h in gset:
                mem_h[h] += 1
            for b in bases:
                mem_sg[b] += 1
            sn = txt.strip()[:45]
            if sn and sn not in seen_snips and len(ex_snips) < 12:
                seen_snips.add(sn)
                ex_snips.append(sn)

        prof: list[dict] = []
        lw = dict(card.get("learned_herb_weights") or {})
        if mem_cnt >= 5:
            for h, cnt in mem_h.most_common(18):
                p = (cnt + 1.0) / (mem_cnt + 2.0)
                lift = p / max(1e-4, base_p.get(h, 1e-4))
                if p >= 0.12 and lift >= 1.15:
                    prof.append({
                        "herb": h,
                        "prob": round(p, 3),
                        "rate": f"{p*100:.0f}%",
                        "lift": round(lift, 2),
                        "spec_score": round(p * math.log(max(1.0, lift) + 1.0), 4),
                    })
            have = {x["herb"] for x in prof}
            for h, w in sorted(lw.items(), key=lambda kv: -kv[1])[:5]:
                if h not in have and w >= 0.28:
                    cnt = mem_h.get(h, 0)
                    p = max(0.18, (cnt + 1.0) / (mem_cnt + 2.0))
                    lift = max(1.80, p / max(1e-4, base_p.get(h, 1e-4)))
                    prof.append({
                        "herb": h,
                        "prob": round(p, 3),
                        "rate": f"{p*100:.0f}%",
                        "lift": round(lift, 2),
                        "spec_score": round(p * math.log(max(1.0, lift) + 1.0), 4),
                    })
            prof.sort(key=lambda x: (-x["spec_score"], -x["prob"]))
        else:
            for h in list(card.get("jun_herbs") or []) + list(card.get("chen_herbs") or []):
                prof.append({"herb": h, "prob": 0.45, "rate": "45%", "lift": 2.2, "spec_score": 0.52})

        top_terms = sorted(
            [(b, (cnt / max(1, mem_cnt)) / ((sign_base_df[b] + 2.0) / n_tr)) for b, cnt in mem_sg.items() if cnt >= 2],
            key=lambda kv: (-kv[1], kv[0]),
        )[:16]
        card["empirical_member_cases"] = mem_cnt
        card["empirical_herb_profile"] = prof[:10]
        card["specific_core_herbs"] = [x for x in prof if x["lift"] >= 1.80][:7]
        card["common_adjunct_herbs"] = [x for x in prof if x["lift"] < 1.80][:4]
        card["clinical_profile_terms"] = [b for b, _ in top_terms]
        card["exemplar_text"] = " ".join(ex_snips)[:400]

    max_sign_df = max(20, int(0.25 * n_tr))
    sign_by_base: dict[str, tuple[int, str, list[dict]]] = {}
    for s, df in sign_cnt.items():
        if df < 6 or df > max_sign_df:
            continue
        items = []
        for h, cnt in sign_herb_cnt[s].most_common(15):
            p = (cnt + 1.0) / (df + 2.0)
            lift = p / max(1e-4, base_p.get(h, 1e-4))
            if p >= 0.16 and lift >= 1.50:
                items.append({"herb": h, "prob": round(p, 3), "rate": f"{p*100:.0f}%", "lift": round(lift, 2)})
        if not items:
            continue
        base = _strip_sign_prefix(s)
        prev = sign_by_base.get(base)
        if prev is None or df > prev[0]:
            sign_by_base[base] = (df, s, items[:6])
    out["distilled_sign_rules"] = [
        {"sign": base, "raw_sign": raw_s, "n_cases": df, "herbs": items}
        for base, (df, raw_s, items) in sorted(sign_by_base.items(), key=lambda kv: -kv[1][0])
    ]
    return out


class PureSymbolicCardIndex:
    """Zero-weight pure-JSON card + Stage-4 positive/negative jiajian residual skill retriever (zero d1_herbs drift)."""

    def __init__(self, distilled_skills: dict):
        self.skills = distilled_skills
        self.cards = list(distilled_skills.get("stage3_formula_syndrome_cards") or [])
        self.distilled_signs = list(distilled_skills.get("distilled_sign_rules") or [])
        self.sign_by_base = {str(x["sign"]): x for x in self.distilled_signs}
        self.jj_by_raw = {
            str(x["clinical_sign"]): x
            for x in (distilled_skills.get("stage4_jiajian_residual_skills_top400") or [])
            if isinstance(x, dict) and x.get("clinical_sign")
        }
        self.learned_signs = set(
            distilled_skills.get("stage0_learned_clinical_signs")
            or distilled_skills.get("stage0_learned_clinical_signs_sample")
            or []
        )
        self.cues = dict(distilled_skills.get("discovered_cues") or {})

        card_docs_txt: list[str] = []
        for c in self.cards:
            trigs = [str(t).strip() for t in (c.get("triggers") or []) if "∧" not in str(t) and str(t).strip() not in _GENERIC_SYMBOLIC_TRIGGERS and len(str(t).strip()) >= 2]
            ex_txt = str(c.get("exemplar_text") or "")
            prof_terms = list(c.get("clinical_profile_terms") or [])
            doc_txt = " ".join([ex_txt, str(c.get("name", "")), str(c.get("li", "")), str(c.get("fa", ""))] + trigs * 2 + prof_terms)
            card_docs_txt.append(doc_txt)

        self.vec_txt = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
        self.mat_txt = self.vec_txt.fit_transform(card_docs_txt) if card_docs_txt else None

    def retrieve(
        self,
        case_text: str,
        kb,
        d1: DeliberativeOutput | None = None,
        *,
        top_cards: int = 3,
        top_signs: int = 4,
        min_conf: float = 0.06,
    ) -> dict | None:
        if self.mat_txt is None and not self.distilled_signs:
            return None

        sg, _, _ = extract_hlffy_features(case_text, None, kb, self.learned_signs, self.cues)
        full_sg = set(sg)
        clean_disp = {
            s
            for s in full_sg
            if "∧" not in s
            and s.startswith(("症:", "自悟症:", "特征:", "人群:"))
            and len(_strip_sign_prefix(s)) >= 2
            and s != "人群:通用"
        }
        has_heat = any(k in case_text for k in ("热", "火", "渴", "烦", "黄痰", "痰黄", "咽痛", "赤", "毒", "骨蒸"))
        has_cold = any(k in case_text for k in ("受冷", "风寒", "恶寒", "畏寒", "肢冷", "气血两亏", "虚弱", "阳虚"))

        d1_herbs = list(d1.herbs[:10]) if (d1 is not None and d1.ok) else []
        d1_formula = str(d1.formula or "").strip() if (d1 is not None and d1.ok) else ""
        # Strictly text-grounded query (ZERO d1_herbs query drift!)
        sims = (self.mat_txt @ self.vec_txt.transform([case_text]).T).toarray().ravel() if self.mat_txt is not None else np.zeros(0, dtype=np.float64)

        scored_cards: list[tuple[float, dict, list[str]]] = []
        for idx, c in enumerate(self.cards):
            fa_str = str(c.get("fa", ""))
            if ("清热" in fa_str) and has_cold and not has_heat:
                continue
            if ("温里" in fa_str) and has_heat and not has_cold:
                continue
            pos_sigs = c.get("routing_positive_signs") or {}
            neg_sigs = c.get("routing_contraindications") or {}
            r_pos = sum(float(w) for k, w in pos_sigs.items() if k in full_sg)
            matched_neg = [_strip_sign_prefix(s) for s in neg_sigs if s in full_sg and "∧" not in s]
            r_neg = sum(abs(float(w)) for k, w in neg_sigs.items() if k in full_sg)
            fm_bonus = 0.08 if (d1_formula and len(d1_formula) >= 2 and d1_formula in str(c.get("name", ""))) else 0.0
            comb = 0.45 * float(sims[idx]) + 0.55 * max(0.0, r_pos - 0.85 * r_neg) + fm_bonus - 0.03 * len(matched_neg)
            if comb >= min_conf:
                scored_cards.append((comb, c, matched_neg[:4]))
        scored_cards.sort(key=lambda x: (-x[0], -float(x[1].get("oof_p5", 0.0))))
        chosen_cards = scored_cards[:top_cards]

        seen_b: set[str] = set()
        matched_signs = []
        for s in clean_disp:
            b = _strip_sign_prefix(s)
            if b in self.sign_by_base and b not in seen_b:
                seen_b.add(b)
                matched_signs.append(self.sign_by_base[b])
        matched_signs.sort(key=lambda x: (int(x["n_cases"]), x["sign"]))
        chosen_signs = matched_signs[:top_signs]

        if not chosen_cards and not chosen_signs:
            return None

        cand_scores: dict[str, float] = collections.defaultdict(float)
        cand_sources: dict[str, list[str]] = collections.defaultdict(list)
        if d1 is not None and d1.ok:
            for rnk, h in enumerate(d1_herbs[:10]):
                cand_scores[h] += 0.90 / (1.0 + 0.14 * rnk)
                cand_sources[h].append(f"初诊(#{rnk+1})")

        distilled_cards_view = []
        w_sum = sum(x[0] for x in chosen_cards) if chosen_cards else 1.0
        for sc_val, c, m_neg in chosen_cards:
            wt = sc_val / max(1e-6, w_sum)
            fid = str(c.get("fid", ""))
            prof = list(c.get("empirical_herb_profile") or [])
            contras = [_strip_sign_prefix(k) for k in list((c.get("routing_contraindications") or {}).keys()) if "∧" not in k][:5]
            distilled_cards_view.append({
                "fid": fid,
                "name": str(c.get("name", "")),
                "verification_status": c.get("verification_status", ""),
                "n_cases": int(c.get("empirical_member_cases", c.get("n_cases", 0))),
                "match_sim": round(float(sc_val), 3),
                "li": c.get("li", ""),
                "fa": c.get("fa", ""),
                "triggers": (c.get("triggers") or [])[:4],
                "matched_contraindications": m_neg,
                "contraindications": contras,
                "empirical_herb_profile": [
                    {"herb": x["herb"], "rate": x["rate"], "lift": f"{x['lift']}x"} for x in prof[:10]
                ],
            })
            for x in prof[:10]:
                h = str(x["herb"])
                p = float(x["prob"])
                lift = float(x["lift"])
                cand_scores[h] += 0.68 * wt * p * min(2.2, max(0.85, lift ** 0.45))
                cand_sources[h].append(f"{fid}({x['rate']},{lift}x)")

        distilled_sign_view = []
        for so in chosen_signs:
            snm = str(so["sign"])
            hs = list(so["herbs"])
            distilled_sign_view.append({
                "sign": snm,
                "n_cases": int(so["n_cases"]),
                "herbs": [{"herb": x["herb"], "rate": x["rate"], "lift": f"{x['lift']}x"} for x in hs[:5]],
            })
            for x in hs[:5]:
                h = str(x["herb"])
                p = float(x["prob"])
                lift = float(x["lift"])
                cand_scores[h] += 0.16 * p * min(2.2, lift ** 0.45)
                cand_sources[h].append(f"症[{snm}]({x['rate']},{lift}x)")

        # Stage-4 Pure-JSON positive/negative 随症加减 residual skills (+add_herbs / -subtract_herbs)
        matched_jj_raw = [self.jj_by_raw[s] for s in full_sg if s in self.jj_by_raw]
        jiajian_view = []
        if matched_jj_raw:
            jj_scale = 0.70 / math.sqrt(len(matched_jj_raw))
            seen_jj_disp: set[str] = set()
            for rj in sorted(matched_jj_raw, key=lambda x: (int(x.get("n_cases", 9999)), str(x.get("clinical_sign", "")))):
                cs_nm = str(rj.get("clinical_sign", ""))
                adds = dict(rj.get("add_herbs") or {})
                subs = dict(rj.get("subtract_herbs") or {})
                for h, w in adds.items():
                    cand_scores[h] += jj_scale * float(w)
                    if float(w) >= 0.35:
                        cand_sources[h].append(f"+加减[{_strip_sign_prefix(cs_nm)}](+{float(w):.2f})")
                for h, w in subs.items():
                    cand_scores[h] += jj_scale * float(w)  # negative rule-out penalty!
                    if float(w) <= -0.35 and h in cand_sources:
                        cand_sources[h].append(f"-排除[{_strip_sign_prefix(cs_nm)}]({float(w):.2f})")
                disp_nm = _strip_sign_prefix(cs_nm)
                if "∧" not in cs_nm and disp_nm not in seen_jj_disp and len(jiajian_view) < 5:
                    seen_jj_disp.add(disp_nm)
                    top_a = [h for h, _ in sorted(adds.items(), key=lambda kv: -float(kv[1]))[:6]]
                    top_s = [h for h, _ in sorted(subs.items(), key=lambda kv: float(kv[1]))[:4]]
                    if top_a or top_s:
                        jiajian_view.append({
                            "sign": disp_nm,
                            "n_cases": int(rj.get("n_cases", 0)),
                            "add_herbs": top_a,
                            "subtract_herbs": top_s,
                        })

        ranked_cands = sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        candidate_pool_view = [
            {"herb": h, "evidence_score": round(float(sc), 3), "sources": cand_sources[h][:4]}
            for h, sc in ranked_cands[:15]
            if sc > 0.05
        ]
        top_card_conf = float(chosen_cards[0][0]) if chosen_cards else 0.0
        return {
            "distilled_skill_cards": distilled_cards_view,
            "jiajian_residual_skills": jiajian_view,
            "distilled_sign_rules": distilled_sign_view,
            "distilled_candidate_pool": candidate_pool_view,
            "heuristic_herbs": [h for h, _ in ranked_cands[:16]],
            "n_cards": len(chosen_cards),
            "n_signs": len(chosen_signs),
            "n_jiajian": len(jiajian_view),
            "top_card_conf": round(top_card_conf, 4),
        }


def _d1_summary_view(d1: DeliberativeOutput) -> dict:
    return {
        "syndrome": d1.syndrome,
        "principle": d1.principle,
        "formula": d1.formula,
        "primary_herbs": list(d1.herbs[:10]),
        "alt_herbs": list(d1.alt_herbs[:4]),
    }


def _select_contrastive_examples(batch: list, train_d1_herbs: dict[str, list[str]], k_fail: int = 5, k_succ: int = 5) -> list[dict]:
    scored = []
    for c in batch:
        pred = train_d1_herbs.get(c.cid) or []
        p5 = len(set(pred[:5]) & set(c.herbs)) / 5.0
        scored.append((p5, c, pred))
    scored.sort(key=lambda x: (x[0], x[1].cid))
    chosen = scored[:k_fail] + scored[-k_succ:]
    seen: set[str] = set()
    out = []
    for p5, c, pred in chosen:
        if c.cid in seen:
            continue
        seen.add(c.cid)
        out.append({
            "text": c.text[:120],
            "pred": pred[:8],
            "gold": list(c.herbs)[:10],
            "outcome": "success" if p5 >= 0.4 else "failure",
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="E4 Pure-LLM External Memory Pilot (Full Stream)")
    parser.add_argument("--config", default="configs/hlffy.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--eval_start", type=int, default=0)
    parser.add_argument("--n_eval", type=int, default=300)
    parser.add_argument("--n_train", type=int, default=3000)
    parser.add_argument("--val_d1_dir", required=True)
    parser.add_argument("--train_d1_dir", default="", help="Zero-memory train d1 rollouts dir (reused for fresh card consolidation + full-stream ACE/DC/ExpeL)")
    parser.add_argument("--skills_json", default="", help="Optional pre-exported skills_lffy_readable.json (used if --train_d1_dir omitted)")
    parser.add_argument("--reuse_dirs", default="", help="Comma-separated prior E4 dirs for per-case baseline rollout reuse (Case_RAG/MemRL/SC2/Case_RAG_2Call)")
    parser.add_argument("--skip_verbal", action="store_true")
    parser.add_argument("--out", default="runs/v6_e4_full_ptm_val300")
    parser.add_argument("--cache_path", default="")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = resources_from_config(cfg)
    hydrate_kb_pharmacopoeia(kb, fa_specs=CANONICAL_FA_SPECS)

    train_cases = splits["train"][: args.n_train] if args.n_train > 0 else splits["train"]
    eval_cases = splits[args.split][args.eval_start : args.eval_start + args.n_eval]
    vocab = sorted(kb.lexicon.labels)
    top20 = _top20(train_cases)
    ips_w, active_vocab = _train_herb_stats(train_cases, vocab)
    group_by_cid = {c.cid: (getattr(c, "text_key", "") or text_key(c.text)) for c in eval_cases}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / "llm_cache.sqlite")
    reuse_roots = [Path(p.strip()) for p in args.reuse_dirs.split(",") if p.strip()]

    val_ro_dir = Path(args.val_d1_dir)
    if (val_ro_dir / "rollouts").is_dir():
        val_ro_dir = val_ro_dir / "rollouts"
    eval_d1: dict[str, DeliberativeOutput] = {}
    for c in eval_cases:
        saved = read_json(val_ro_dir / f"{c.cid}.json")
        if saved.get("case") != c.public():
            raise ValueError(f"Case mismatch for {c.cid}")
        eval_d1[c.cid] = DeliberativeOutput.from_dict(saved["deliberative"])

    # Consolidate 100% clean zero-memory skill library + collect train_d1_herbs for verbal baselines
    train_d1_herbs: dict[str, list[str]] = {}
    skills_zero_mem_path = out_dir / "skills_zero_mem_readable.json"
    if args.train_d1_dir:
        tr_ro_dir = Path(args.train_d1_dir)
        if (tr_ro_dir / "rollouts").is_dir():
            tr_ro_dir = tr_ro_dir / "rollouts"
        if skills_zero_mem_path.exists():
            readable_skills = read_json(skills_zero_mem_path)
            for c in train_cases:
                rf = tr_ro_dir / f"{c.cid}.json"
                if rf.exists():
                    d_obj = DeliberativeOutput.from_dict(read_json(rf)["deliberative"])
                    train_d1_herbs[c.cid] = list(d_obj.herbs) if d_obj.ok else []
        else:
            print(f"[E4] Consolidating 100% zero-memory skill library from {tr_ro_dir} (n={len(train_cases)})...", flush=True)
            mem = HLFFYMemory(vocab, seed=cfg.seed)
            mem.episodes = []
            for c in train_cases:
                rf = tr_ro_dir / f"{c.cid}.json"
                if not rf.exists():
                    raise FileNotFoundError(f"Missing train zero-memory d1 rollout: {rf}")
                d_raw = read_json(rf)["deliberative"]
                d_obj = DeliberativeOutput.from_dict(d_raw)
                train_d1_herbs[c.cid] = list(d_obj.herbs) if d_obj.ok else []
                gold = list(c.herbs)
                mem.episodes.append({
                    "cid": c.cid,
                    "text": c.text,
                    "text_key": getattr(c, "text_key", "") or text_key(c.text),
                    "gold": gold,
                    "gold_idx": sorted({mem.h2i[h] for h in gold if h in mem.h2i}),
                    "delib": d_raw,
                    "delib_obj": d_obj,
                })
            mem._revealed_cids = {e["cid"] for e in mem.episodes}
            mem.n_cases = len(mem.episodes)
            mem.consolidate_hierarchy(kb)
            readable_skills = mem.export_readable_lffy_skills()
            save_json(skills_zero_mem_path, readable_skills)
            print(f"[E4] Exported clean zero-memory skill library -> {skills_zero_mem_path} ({readable_skills['summary_counts']})", flush=True)
    elif args.skills_json:
        readable_skills = read_json(args.skills_json)
    else:
        raise ValueError("Provide either --train_d1_dir or --skills_json")

    distilled_path = out_dir / "skills_zero_mem_distilled_v4.json"
    if distilled_path.exists():
        distilled_skills = read_json(distilled_path)
    else:
        distilled_skills = distill_standalone_card_library(readable_skills, train_cases, kb)
        save_json(distilled_path, distilled_skills)
        print(
            f"[E4] Distilled pure-JSON cards -> {distilled_path} "
            f"(cards={len(distilled_skills.get('stage3_formula_syndrome_cards', []))}, signs={len(distilled_skills.get('distilled_sign_rules', []))})",
            flush=True,
        )
    card_index = PureSymbolicCardIndex(distilled_skills)

    # Strict train-only TF-IDF indices for Case_RAG & MemRL
    vec_txt = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
    tr_mat = vec_txt.fit_transform([c.text for c in train_cases])
    vec_exp = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
    tr_exp_mat = vec_exp.fit_transform([f"{c.text} {' '.join(list(c.herbs)[:8])}" for c in train_cases])

    q_file = out_dir / "memrl_q.json"
    if q_file.exists():
        q_vals = np.array(read_json(q_file)["q_values"], dtype=np.float64)
    else:
        n_tr = len(train_cases)
        q_vals = np.full(n_tr, 0.30, dtype=np.float64)
        if n_tr >= 2:
            sim_tr = (tr_mat @ tr_mat.T).toarray()
            np.fill_diagonal(sim_tr, -1.0)
            gold_sets = [set(c.herbs) for c in train_cases]
            for _ in range(3):
                for i in range(n_tr):
                    for j in np.argsort(-sim_tr[i])[:8]:
                        if sim_tr[i, j] <= 0.08:
                            continue
                        r_ij = len(set(train_cases[int(j)].herbs[:5]) & gold_sets[i]) / 5.0
                        q_vals[int(j)] += 0.15 * (r_ij - q_vals[int(j)])
        save_json(q_file, {"q_values": [round(float(x), 4) for x in q_vals]})

    def retrieve_case_rag(query_text: str, use_exp: bool = False, k: int = 5) -> list[dict]:
        sims = ((tr_exp_mat @ vec_exp.transform([query_text]).T) if use_exp else (tr_mat @ vec_txt.transform([query_text]).T)).toarray().ravel()
        return [
            {"text": train_cases[int(i)].text[:120], "herbs": list(train_cases[int(i)].herbs)[:10]}
            for i in np.argsort(-sims)[:k]
            if sims[i] > 0.05
        ]

    def retrieve_memrl(query_text: str, k: int = 5) -> list[dict]:
        sims = (tr_mat @ vec_txt.transform([query_text]).T).toarray().ravel()
        cand = [int(i) for i in np.argsort(-sims)[:15] if sims[i] > 0.05]
        if not cand:
            return []
        s_arr = np.array([sims[i] for i in cand], dtype=np.float64)
        q_arr = np.array([q_vals[i] for i in cand], dtype=np.float64)
        s_n = (s_arr - s_arr.min()) / max(1e-6, s_arr.max() - s_arr.min())
        q_n = (q_arr - q_arr.min()) / max(1e-6, q_arr.max() - q_arr.min())
        best = [cand[int(x)] for x in np.argsort(-(0.5 * s_n + 0.5 * q_n))[:k]]
        return [
            {"text": train_cases[i].text[:120], "herbs": list(train_cases[i].herbs)[:10], "utility_q": round(float(q_vals[i]), 3)}
            for i in best
        ]

    llm = make_dual_llm(cfg, cache_path)
    is_mock = hasattr(llm, "calls")
    if is_mock:
        install_mock_handlers(llm)
    vocab_text = None if is_mock else "、".join(kb.lexicon.labels)
    eff_w = 1 if is_mock else max(1, int(args.workers))

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call_json_safe(system_prompt: str, payload: dict, sample_key: str, *, temperature: float = 0.0, task: str = "baseline_prescribe", attach_vocab: bool = True):
        if is_mock:
            payload = dict(payload)
            payload["vocabulary"] = kb.lexicon.labels
        sys_full = (system_prompt if (not attach_vocab or not vocab_text) else f"{system_prompt}\n\n【规范药名词表】\n{vocab_text}")
        msgs = [
            {"role": "system", "content": sys_full},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
        ]
        resp = llm.chat_json(msgs, temperature=temperature, sample_key=sample_key, task=task)
        if getattr(resp, "request_failed", False):
            raise RuntimeError(f"Transport/API failure on {sample_key}: {resp.error}")
        return resp

    def _try_reuse_rollout(arm_name: str, case) -> dict | None:
        for root in reuse_roots:
            rf = root / arm_name / "rollouts" / f"{case.cid}.json"
            if rf.exists():
                saved = read_json(rf)
                if saved.get("case") == case.public():
                    return saved
        return None

    def run_arm(name: str, per_case_fn, default_calls: float, *, allow_reuse: bool = False) -> tuple[dict, list[dict]]:
        ro_dir = out_dir / name / "rollouts"
        ro_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        reused_cnt = 0

        def _one(case):
            nonlocal reused_cnt
            rp = ro_dir / f"{case.cid}.json"
            if rp.exists():
                saved = read_json(rp)
                if saved.get("case") == case.public():
                    return saved
            if allow_reuse:
                prev = _try_reuse_rollout(name, case)
                if prev is not None:
                    save_json(rp, prev)
                    reused_cnt += 1
                    return prev
            ro = per_case_fn(case)
            ro["case"] = case.public()
            save_json(rp, ro)
            return ro

        ros = _run_parallel(_one, eval_cases)
        preds, raw_safe, tot_c = {}, 0, 0.0
        fit_cnt: collections.Counter[str] = collections.Counter()
        for c, ro in zip(eval_cases, ros):
            rh = list(ro.get("raw_herbs") or ro.get("herbs") or [])
            if not kb.safety.violations(rh[:10]):
                raw_safe += 1
            preds[c.cid] = apply_safety_filter(rh, kb, top_k=10)[0]
            tot_c += float(ro.get("calls", default_calls))
            if "fit" in ro:
                fit_cnt[str(ro["fit"])] += 1
        res = _score_arm(
            preds, raw_safe, eval_cases, kb, top20, ips_w, active_vocab,
            tot_c / max(1, len(eval_cases)),
            extra={"fit_counts": dict(fit_cnt), "reused": reused_cnt} if (fit_cnt or reused_cnt) else None,
        )
        s = res["summary"]
        print(
            f"[E4] {name:28s}: calls={s['calls_per_case']:.2f} P@5={_pct(s['p@5'])} R@5={_pct(s['r@5'])} "
            f"F1@5={_pct(s['f1@5'])} F1@1={_pct(s['f1@1'])} NDCG={_pct(s['ndcg@5'])} MacroR5={_pct(s['macro_r@5'])} IPS={_pct(s['ips_p@5'])} (reused={reused_cnt}, {time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        return res, ros

    arms: dict[str, dict] = {}
    try:
        # 1. S0_ZeroShot_1Call (exact Track-1 independent zero-memory d1)
        preds_s0, rs_s0 = {}, 0
        for c in eval_cases:
            rh = list(eval_d1[c.cid].herbs) if eval_d1[c.cid].ok else []
            if not kb.safety.violations(rh[:10]):
                rs_s0 += 1
            preds_s0[c.cid] = apply_safety_filter(rh, kb, top_k=10)[0]
        arms["S0_ZeroShot_1Call"] = _score_arm(preds_s0, rs_s0, eval_cases, kb, top20, ips_w, active_vocab, 1.0)
        ss0 = arms["S0_ZeroShot_1Call"]["summary"]
        print(f"[E4] {'S0_ZeroShot_1Call':28s}: calls=1.00 P@5={_pct(ss0['p@5'])} R@5={_pct(ss0['r@5'])} F1@5={_pct(ss0['f1@5'])} MacroR5={_pct(ss0['macro_r@5'])} IPS={_pct(ss0['ips_p@5'])}", flush=True)

        # 2. 1-Call Case_RAG & MemRL (reusing prior val[0:200] rollouts when available!)
        arms["Case_RAG_1Call"], _ = run_arm(
            "Case_RAG_1Call",
            lambda c: {
                "raw_herbs": _parse_herbs(
                    _call_json_safe(prompts.BASELINE_PRESCRIBE_CLEAN, {"case_text": c.text, "cases": retrieve_case_rag(c.text)}, f"{text_key(c.text)[:16]}:e4:rag1"),
                    kb,
                ),
                "calls": 1.0,
            },
            1.0,
            allow_reuse=True,
        )
        arms["MemRL_1Call"], _ = run_arm(
            "MemRL_1Call",
            lambda c: {
                "raw_herbs": _parse_herbs(
                    _call_json_safe(prompts.BASELINE_PRESCRIBE_CLEAN, {"case_text": c.text, "cases": retrieve_memrl(c.text)}, f"{text_key(c.text)[:16]}:e4:memrl1"),
                    kb,
                ),
                "calls": 1.0,
            },
            1.0,
            allow_reuse=True,
        )

        # 3. Full-Stream Verbal Memory Baselines (ACE_Playbook, Dynamic_Cheatsheet, ExpeL) over ALL 3,000 train cases!
        if not args.skip_verbal:
            if not all(c.cid in train_d1_herbs for c in train_cases):
                raise ValueError("Full-stream verbal memory curation requires --train_d1_dir covering all n_train cases.")

            def _curate_ace() -> list[dict]:
                f = out_dir / "ACE_Playbook_1Call" / "playbook.json"
                if f.exists():
                    return read_json(f)["playbook"]
                t0 = time.monotonic()
                pb: list[dict] = []
                nid = 1
                for st in range(0, len(train_cases), 25):
                    exs = _select_contrastive_examples(train_cases[st : st + 25], train_d1_herbs)
                    resp = _call_json_safe(prompts.ACE_CURATE_PROMPT, {"playbook": pb, "cases": exs}, f"e4_full:ace:{st}", task="ace_curate", attach_vocab=False)
                    if resp.ok and isinstance(resp.data.get("ops"), list):
                        for op in resp.data["ops"][:5]:
                            if not isinstance(op, dict):
                                continue
                            kd = str(op.get("op", "")).lower()
                            tx = str(op.get("text", "")).strip()[:90]
                            if kd == "delete":
                                pb = [x for x in pb if x["id"] != op.get("id")]
                            elif kd == "edit" and tx:
                                for x in pb:
                                    if x["id"] == op.get("id"):
                                        x["text"] = tx
                            elif kd == "add" and tx and len(pb) < 15:
                                pb.append({"id": f"A{nid:02d}", "text": tx})
                                nid += 1
                save_json(f, {"playbook": pb, "n_train_curated": len(train_cases)})
                print(f"[E4] Curated ACE_Playbook over {len(train_cases)} cases -> {len(pb)} bullets ({time.monotonic()-t0:.1f}s)", flush=True)
                return pb

            def _curate_dc() -> str:
                f = out_dir / "Dynamic_Cheatsheet_1Call" / "cheatsheet.json"
                if f.exists():
                    return read_json(f)["cheatsheet"]
                t0 = time.monotonic()
                cs = ""
                for st in range(0, len(train_cases), 25):
                    exs = _select_contrastive_examples(train_cases[st : st + 25], train_d1_herbs)
                    resp = _call_json_safe(prompts.DC_UPDATE_PROMPT, {"current_cheatsheet": cs, "cases": exs}, f"e4_full:dc:{st}", task="dc_update", attach_vocab=False)
                    if resp.ok and isinstance(resp.data.get("cheatsheet"), str) and resp.data["cheatsheet"].strip():
                        cs = resp.data["cheatsheet"].strip()[:2000]
                save_json(f, {"cheatsheet": cs, "n_train_curated": len(train_cases)})
                print(f"[E4] Curated Dynamic_Cheatsheet over {len(train_cases)} cases -> {len(cs)} chars ({time.monotonic()-t0:.1f}s)", flush=True)
                return cs

            def _curate_expel() -> tuple[list[str], list[dict]]:
                f = out_dir / "ExpeL_1Call" / "expel.json"
                if f.exists():
                    obj = read_json(f)
                    return obj["insights"], obj["successes"]
                t0 = time.monotonic()
                insights: list[str] = []
                for st in range(0, len(train_cases), 25):
                    exs = _select_contrastive_examples(train_cases[st : st + 25], train_d1_herbs)
                    resp = _call_json_safe(prompts.EXPEL_INSIGHT_PROMPT, {"insights": insights, "cases": exs}, f"e4_full:expel:{st}", task="expel_insight", attach_vocab=False)
                    if resp.ok and isinstance(resp.data.get("ops"), list):
                        for op in resp.data["ops"][:4]:
                            if not isinstance(op, dict):
                                continue
                            kd = str(op.get("op", "")).upper()
                            tx = str(op.get("text", "")).strip()[:80]
                            idx = int(op.get("idx", 0)) if str(op.get("idx", "")).isdigit() else -1
                            if kd == "DELETE" and 0 <= idx < len(insights):
                                insights.pop(idx)
                            elif kd == "EDIT" and tx and 0 <= idx < len(insights):
                                insights[idx] = tx
                            elif kd == "ADD" and tx and len(insights) < 12 and tx not in insights:
                                insights.append(tx)
                succ_cases = [
                    {"cid": c.cid, "text": c.text[:120], "herbs": list(c.herbs)[:10]}
                    for c in train_cases
                    if (len(set((train_d1_herbs.get(c.cid) or [])[:5]) & set(c.herbs)) / 5.0) >= 0.4
                ]
                save_json(f, {"insights": insights, "successes": succ_cases, "n_train_curated": len(train_cases)})
                print(f"[E4] Curated ExpeL over {len(train_cases)} cases -> {len(insights)} insights, {len(succ_cases)} successes ({time.monotonic()-t0:.1f}s)", flush=True)
                return insights, succ_cases

            # Run the 3 sequential verbal curation streams in parallel (3 threads)
            if eff_w > 1:
                with ThreadPoolExecutor(max_workers=3) as cpool:
                    f_ace = cpool.submit(_curate_ace)
                    f_dc = cpool.submit(_curate_dc)
                    f_ex = cpool.submit(_curate_expel)
                    ace_pb = f_ace.result()
                    dc_text = f_dc.result()
                    expel_ins, expel_succ = f_ex.result()
            else:
                ace_pb = _curate_ace()
                dc_text = _curate_dc()
                expel_ins, expel_succ = _curate_expel()

            arms["ACE_Playbook_1Call"], _ = run_arm(
                "ACE_Playbook_1Call",
                lambda c: {
                    "raw_herbs": _parse_herbs(
                        _call_json_safe(prompts.BASELINE_PRESCRIBE_CLEAN, {"case_text": c.text, "playbook": [x["text"] for x in ace_pb]}, f"{text_key(c.text)[:16]}:e4full:ace1"),
                        kb,
                    ),
                    "calls": 1.0,
                },
                1.0,
                allow_reuse=True,
            )
            arms["Dynamic_Cheatsheet_1Call"], _ = run_arm(
                "Dynamic_Cheatsheet_1Call",
                lambda c: {
                    "raw_herbs": _parse_herbs(
                        _call_json_safe(prompts.BASELINE_PRESCRIBE_CLEAN, {"case_text": c.text, "cheatsheet": dc_text}, f"{text_key(c.text)[:16]}:e4full:dc1"),
                        kb,
                    ),
                    "calls": 1.0,
                },
                1.0,
                allow_reuse=True,
            )
            if expel_succ:
                ex_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
                ex_mat = ex_vec.fit_transform([x["text"] for x in expel_succ])
            else:
                ex_vec, ex_mat = None, None

            def _expel_call(c):
                pl: dict = {"case_text": c.text}
                if expel_ins:
                    pl["rules"] = expel_ins[:12]
                if ex_mat is not None:
                    sims = (ex_mat @ ex_vec.transform([c.text]).T).toarray().ravel()
                    ex_cs = [
                        {"text": expel_succ[int(i)]["text"], "herbs": expel_succ[int(i)]["herbs"]}
                        for i in np.argsort(-sims)[:3]
                        if sims[i] > 0.05
                    ]
                    if ex_cs:
                        pl["cases"] = ex_cs
                return {
                    "raw_herbs": _parse_herbs(
                        _call_json_safe(prompts.BASELINE_PRESCRIBE_CLEAN, pl, f"{text_key(c.text)[:16]}:e4full:expel1"),
                        kb,
                    ),
                    "calls": 1.0,
                }

            arms["ExpeL_1Call"], _ = run_arm("ExpeL_1Call", _expel_call, 1.0, allow_reuse=True)

        # 4. Distilled_Card_1Call (100% zero-memory Stage-3 Cards + Stage-4 +/- JiaJian Residual Skills, strict 1.00 call parity!)
        def _dist_1call(c):
            pkt = card_index.retrieve(c.text, kb, d1=None)
            if pkt is None:
                return {"raw_herbs": list(eval_d1[c.cid].herbs) if eval_d1[c.cid].ok else [], "calls": 1.0, "fit": "no_card"}
            pl = {
                "case_text": c.text,
                "distilled_skill_cards": pkt["distilled_skill_cards"],
                "jiajian_residual_skills": pkt["jiajian_residual_skills"],
                "distilled_sign_rules": pkt["distilled_sign_rules"],
            }
            resp = _call_json_safe(DISTILLED_1CALL_OR_FREECONSULT_PROMPT, pl, f"{text_key(c.text)[:16]}:e4v5:dist1:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "partial")).strip().lower() if resp.ok else "error"
            h = _parse_herbs(resp, kb) or (list(eval_d1[c.cid].herbs) if eval_d1[c.cid].ok else [])
            return {"raw_herbs": h, "calls": 1.0, "fit": fit, "adopted_cards": list((resp.data or {}).get("adopted_cards") or []) if resp.ok else []}

        arms["Distilled_Card_1Call"], _ = run_arm("Distilled_Card_1Call", _dist_1call, 1.0)

        # 4b. Clean Pure-LLM CLS 1-Call (strict 1.00 call/case: Stage-3/4 Cards + selective high-sim episodic anchor)
        def _cls_1call(c):
            pkt = card_index.retrieve(c.text, kb, d1=None)
            sims = (tr_mat @ vec_txt.transform([c.text]).T).toarray().ravel()
            max_sim = float(sims.max()) if len(sims) else 0.0
            top_c = float(pkt["top_card_conf"]) if pkt is not None else 0.0
            anchors = []
            if max_sim >= 0.42 or (top_c < 0.25 and max_sim >= 0.28):
                anchors = [
                    {"sim": round(float(sims[int(i)]), 3), "text": train_cases[int(i)].text[:120], "herbs": list(train_cases[int(i)].herbs)[:10]}
                    for i in np.argsort(-sims)[:2]
                    if sims[int(i)] >= 0.28
                ]
            if pkt is None and not anchors:
                return {"raw_herbs": list(eval_d1[c.cid].herbs) if eval_d1[c.cid].ok else [], "calls": 1.0, "fit": "no_card", "used_anchor": False}
            pl: dict = {"case_text": c.text}
            if pkt is not None:
                pl["distilled_skill_cards"] = pkt["distilled_skill_cards"]
                pl["jiajian_residual_skills"] = pkt["jiajian_residual_skills"]
                pl["distilled_sign_rules"] = pkt["distilled_sign_rules"]
            if anchors:
                pl["high_sim_anchors"] = anchors
            resp = _call_json_safe(DISTILLED_1CALL_OR_FREECONSULT_PROMPT, pl, f"{text_key(c.text)[:16]}:e4v5:cls1:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "partial")).strip().lower() if resp.ok else "error"
            h = _parse_herbs(resp, kb) or (list(eval_d1[c.cid].herbs) if eval_d1[c.cid].ok else [])
            return {"raw_herbs": h, "calls": 1.0, "fit": fit, "used_anchor": bool(anchors)}

        arms["CLS_Card_Anchor_1Call"], _ = run_arm("CLS_Card_Anchor_1Call", _cls_1call, 1.0)

        # 5. 2-Call Compute-Matched Controls: Self_Consistency_2Call & Case_RAG_2Call_FreeConsult
        def _sc2(c):
            h1 = list(eval_d1[c.cid].herbs) if eval_d1[c.cid].ok else []
            pl2 = {"case_text": c.text, "perspective": "请从鉴别证候与代表方骨另一视角独立核验遣药"}
            r2 = _call_json_safe(prompts.BASELINE_PRESCRIBE_CLEAN, pl2, f"{text_key(c.text)[:16]}:e4:sc2_s2", temperature=0.7)
            h2 = _parse_herbs(r2, kb)
            return {"raw_herbs": _rrf_two_llm_lists(h1, h2, w1=1.0, w2=0.92), "calls": 2.0, "h1": h1, "h2": h2}

        arms["Self_Consistency_2Call"], _ = run_arm("Self_Consistency_2Call", _sc2, 2.0, allow_reuse=True)

        def _rag2_free(c):
            d1 = eval_d1[c.cid]
            d1_h = list(d1.herbs) if d1.ok else []
            cases_ret = retrieve_case_rag(f"{c.text} {' '.join(d1_h[:6])}", use_exp=True, k=5)
            if not cases_ret:
                return {"raw_herbs": d1_h, "calls": 1.0, "d1_herbs": d1_h}
            pl = {"case_text": c.text, "cases": cases_ret}
            resp = _call_json_safe(prompts.BASELINE_PRESCRIBE_CLEAN, pl, f"{text_key(c.text)[:16]}:e4v2:rag2free:{digest(cases_ret)[:8]}")
            h2 = _parse_herbs(resp, kb) or d1_h
            return {"raw_herbs": h2, "calls": 2.0, "d1_herbs": d1_h}

        arms["Case_RAG_2Call_FreeConsult"], ros_rag2 = run_arm("Case_RAG_2Call_FreeConsult", _rag2_free, 2.0, allow_reuse=True)

        # 6. Distilled_Card_2Call_Free + LLM-only RRF + Distilled_Card_2Call_Critique (100% zero-memory cards!)
        def _dist2_free(c):
            d1 = eval_d1[c.cid]
            d1_h = list(d1.herbs) if d1.ok else []
            pkt = card_index.retrieve(c.text, kb, d1=d1)
            if pkt is None:
                return {"raw_herbs": d1_h, "calls": 1.0, "fit": "no_card", "d1_herbs": d1_h}
            pl = {
                "case_text": c.text,
                "distilled_skill_cards": pkt["distilled_skill_cards"],
                "jiajian_residual_skills": pkt["jiajian_residual_skills"],
                "distilled_sign_rules": pkt["distilled_sign_rules"],
            }
            resp = _call_json_safe(DISTILLED_1CALL_OR_FREECONSULT_PROMPT, pl, f"{text_key(c.text)[:16]}:e4v5:dist2free:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "mismatch")).strip().lower() if resp.ok else "error"
            h2 = _parse_herbs(resp, kb)
            final_h = h2 if (fit in {"high", "partial"} and len(h2) >= 3) else d1_h
            return {
                "raw_herbs": final_h,
                "calls": 2.0,
                "fit": fit,
                "adopted_cards": list((resp.data or {}).get("adopted_cards") or []) if resp.ok else [],
                "d1_herbs": d1_h,
            }

        arms["Distilled_Card_2Call_Free"], ros_d2f = run_arm("Distilled_Card_2Call_Free", _dist2_free, 2.0)

        preds_d2_rrf, rs_d2_rrf = {}, 0
        for c, ro in zip(eval_cases, ros_d2f):
            merged = (
                _rrf_two_llm_lists(list(ro.get("d1_herbs") or []), list(ro.get("raw_herbs") or []))
                if ro.get("fit") in {"high", "partial"}
                else list(ro.get("d1_herbs") or [])
            )
            if not kb.safety.violations(merged[:10]):
                rs_d2_rrf += 1
            preds_d2_rrf[c.cid] = apply_safety_filter(merged, kb, top_k=10)[0]
        arms["Distilled_Card_2Call_LLM_RRF"] = _score_arm(preds_d2_rrf, rs_d2_rrf, eval_cases, kb, top20, ips_w, active_vocab, 2.0)
        sd = arms["Distilled_Card_2Call_LLM_RRF"]["summary"]
        print(f"[E4] {'Distilled_Card_2Call_LLM_RRF':28s}: calls=2.00 P@5={_pct(sd['p@5'])} R@5={_pct(sd['r@5'])} F1@5={_pct(sd['f1@5'])} F1@1={_pct(sd['f1@1'])} NDCG={_pct(sd['ndcg@5'])} MacroR5={_pct(sd['macro_r@5'])} IPS={_pct(sd['ips_p@5'])}", flush=True)

        def _dist2_crit(c):
            d1 = eval_d1[c.cid]
            d1_h = list(d1.herbs) if d1.ok else []
            pkt = card_index.retrieve(c.text, kb, d1=d1)
            if pkt is None:
                return {"raw_herbs": d1_h, "calls": 1.0, "fit": "no_card", "heuristic_herbs": d1_h}
            pl = {
                "case_text": c.text,
                "initial_draft": _d1_summary_view(d1),
                "distilled_skill_cards": pkt["distilled_skill_cards"],
                "jiajian_residual_skills": pkt["jiajian_residual_skills"],
                "distilled_sign_rules": pkt["distilled_sign_rules"],
                "distilled_candidate_pool": pkt["distilled_candidate_pool"],
            }
            resp = _call_json_safe(DISTILLED_CRITIQUE_PROMPT, pl, f"{text_key(c.text)[:16]}:e4v5:dist2crit:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "mismatch")).strip().lower() if resp.ok else "error"
            h2 = _parse_herbs(resp, kb)
            final_h = h2 if (fit in {"high", "partial"} and len(h2) >= 3) else d1_h
            return {
                "raw_herbs": final_h,
                "calls": 2.0,
                "fit": fit,
                "adopted_cards": list((resp.data or {}).get("adopted_cards") or []) if resp.ok else [],
                "heuristic_herbs": pkt["heuristic_herbs"],
            }

        arms["Distilled_Card_2Call_Critique"], _ = run_arm("Distilled_Card_2Call_Critique", _dist2_crit, 2.0)

        # 6b. Clean Pure-LLM CLS Dual-Memory: Skill Cards (neocortex) + Confidence-Gated High-Sim Anchor (hippocampus)
        def _cls_card_anchor(c):
            d1 = eval_d1[c.cid]
            d1_h = list(d1.herbs) if d1.ok else []
            pkt = card_index.retrieve(c.text, kb, d1=d1)
            sims = (tr_mat @ vec_txt.transform([c.text]).T).toarray().ravel()
            max_sim = float(sims.max()) if len(sims) else 0.0
            top_c = float(pkt["top_card_conf"]) if pkt is not None else 0.0
            anchors = []
            if max_sim >= 0.42 or (top_c < 0.25 and max_sim >= 0.28):
                anchors = [
                    {"sim": round(float(sims[int(i)]), 3), "text": train_cases[int(i)].text[:120], "herbs": list(train_cases[int(i)].herbs)[:10]}
                    for i in np.argsort(-sims)[:2]
                    if sims[int(i)] >= 0.28
                ]
            if pkt is None and not anchors:
                return {"raw_herbs": d1_h, "calls": 1.0, "fit": "no_card", "used_anchor": False}
            pl: dict = {"case_text": c.text, "initial_draft": _d1_summary_view(d1)}
            if pkt is not None:
                pl["distilled_skill_cards"] = pkt["distilled_skill_cards"]
                pl["jiajian_residual_skills"] = pkt["jiajian_residual_skills"]
                pl["distilled_sign_rules"] = pkt["distilled_sign_rules"]
                pl["distilled_candidate_pool"] = pkt["distilled_candidate_pool"]
            if anchors:
                pl["high_sim_anchors"] = anchors
            resp = _call_json_safe(DISTILLED_CRITIQUE_PROMPT, pl, f"{text_key(c.text)[:16]}:e4v5:cls2:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "mismatch")).strip().lower() if resp.ok else "error"
            h2 = _parse_herbs(resp, kb)
            final_h = h2 if (fit in {"high", "partial"} and len(h2) >= 3) else d1_h
            return {
                "raw_herbs": final_h,
                "calls": 2.0,
                "fit": fit,
                "used_anchor": bool(anchors),
                "adopted_cards": list((resp.data or {}).get("adopted_cards") or []) if resp.ok else [],
            }

        arms["CLS_Card_Anchor_2Call"], _ = run_arm("CLS_Card_Anchor_2Call", _cls_card_anchor, 2.0)

        # 7. Diagnostic Control: De-Biased Pure-JSON Heuristic (zero Call-2 LLM!)
        hp, hs_n = {}, 0
        for c in eval_cases:
            d1 = eval_d1[c.cid]
            pkt = card_index.retrieve(c.text, kb, d1=d1)
            rh = pkt["heuristic_herbs"] if pkt is not None else (list(d1.herbs) if d1.ok else [])
            if not kb.safety.violations(rh[:10]):
                hs_n += 1
            hp[c.cid] = apply_safety_filter(rh, kb, top_k=10)[0]
        arms["Distilled_Card_NoLLM_Heur_v2"] = _score_arm(hp, hs_n, eval_cases, kb, top20, ips_w, active_vocab, 1.0)
        sh = arms["Distilled_Card_NoLLM_Heur_v2"]["summary"]
        print(f"[E4] {'Distilled_Card_NoLLM_Heur_v2':28s}: calls=1.00 P@5={_pct(sh['p@5'])} R@5={_pct(sh['r@5'])} F1@5={_pct(sh['f1@5'])} F1@1={_pct(sh['f1@1'])} NDCG={_pct(sh['ndcg@5'])} MacroR5={_pct(sh['macro_r@5'])} IPS={_pct(sh['ips_p@5'])}", flush=True)
    finally:
        llm.close()

    # Bootstrap contrasts for BOTH best 2-Call card arm and best 1-Call card arm
    best_card_arm = max(
        ("CLS_Card_Anchor_2Call", "Distilled_Card_2Call_Critique", "Distilled_Card_2Call_Free", "Distilled_Card_2Call_LLM_RRF"),
        key=lambda k: (arms[k]["summary"]["f1@5"], arms[k]["summary"]["p@5"]),
    )
    best_1c_arm = max(
        ("CLS_Card_Anchor_1Call", "Distilled_Card_1Call"),
        key=lambda k: (arms[k]["summary"]["f1@5"], arms[k]["summary"]["p@5"]),
    )

    def _build_contrasts(left_name: str) -> list[dict]:
        prim_pc = arms[left_name]["per_case"]
        cids = sorted(prim_pc)
        out_c = []
        for name, obj in arms.items():
            if name == left_name:
                continue
            pc = obj["per_case"]
            row = {"left": left_name, "right": name}
            for mk in ("p@5", "r@5", "f1@5", "f1@1", "ndcg@5", "ips_p@5"):
                row[mk] = clustered_paired_bootstrap(
                    {c: prim_pc[c][mk] for c in cids},
                    {c: pc[c][mk] for c in cids},
                    group_by_cid,
                    samples=args.bootstrap,
                    seed=42,
                )
            out_c.append(row)
        _apply_holm(out_c, ("p@5", "r@5", "f1@5", "f1@1", "ndcg@5", "ips_p@5"))
        return out_c

    contrasts_2c = _build_contrasts(best_card_arm)
    contrasts_1c = _build_contrasts(best_1c_arm)

    save_json(
        out_dir / "e4_full_report.json",
        {
            "split": f"{args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}]",
            "n_eval": len(eval_cases),
            "n_groups": len(set(group_by_cid.values())),
            "n_train": len(train_cases),
            "model": cfg.llm.model,
            "n_distilled_cards": len(distilled_skills.get("stage3_formula_syndrome_cards", [])),
            "best_card_arm": best_card_arm,
            "best_1c_arm": best_1c_arm,
            "summaries": {k: v["summary"] for k, v in arms.items()},
            "metas": {k: v.get("meta") for k, v in arms.items() if v.get("meta")},
            "contrasts_best_2call": contrasts_2c,
            "contrasts_1call": contrasts_1c,
        },
    )

    lines = [
        f"# E4 Full Pure-LLM External Memory Pilot (`{cfg.llm.model}`, {args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}], n={len(eval_cases)}, {len(set(group_by_cid.values()))} groups, n_train={len(train_cases)})",
        "",
        f"> **100% Zero-Memory Consolidation & Full-Stream Verbal Baselines**: All cards ({len(distilled_skills.get('stage3_formula_syndrome_cards', []))} compact JSON cards vs {len(train_cases)} raw cases) and all verbal memory baselines (`ACE_Playbook`, `Dynamic_Cheatsheet`, `ExpeL`) are induced strictly over the same {len(train_cases)} zero-memory training stream (`train[0:{len(train_cases)}]`). Zero System-1 numeric ranker at inference; unified 十八反/十九畏 safety post-filter parity.",
        "",
        "| Arm | Calls/Case | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Macro_R@5 | IPS_P@5 | Cov@5 | RawSafe |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, obj in arms.items():
        s = obj["summary"]
        lines.append(
            f"| `{name}` | {s['calls_per_case']:.2f} | **{_pct(s['p@5'])}** | {_pct(s['r@5'])} | **{_pct(s['f1@5'])}** | "
            f"{_pct(s['f1@1'])} | {_pct(s['ndcg@5'])} | {_pct(s['macro_r@5'])} | {_pct(s['ips_p@5'])} | {_pct(s['cov@5'])} | {_pct(s['raw_safety'])} |"
        )
    lines.extend([
        "",
        f"## Paired Clustered Bootstrap with Holm-Bonferroni (`{best_card_arm} − Baseline`)",
        "",
        "| Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |",
        "|---|---|---|---|---|---|",
    ])
    for ct in contrasts_2c:
        lines.append(
            f"| `{best_card_arm} − {ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} | "
            f"{_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} | "
            f"{_pp(ct['f1@1']['mean_difference'])} {_ci(ct['f1@1'])} | "
            f"{_pp(ct['ndcg@5']['mean_difference'])} {_ci(ct['ndcg@5'])} | "
            f"{_pp(ct['ips_p@5']['mean_difference'])} {_ci(ct['ips_p@5'])} |"
        )
    lines.extend([
        "",
        f"## Paired Clustered Bootstrap with Holm-Bonferroni (`{best_1c_arm} − Baseline`)",
        "",
        "| Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |",
        "|---|---|---|---|---|---|",
    ])
    for ct in contrasts_1c:
        lines.append(
            f"| `{best_1c_arm} − {ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} | "
            f"{_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} | "
            f"{_pp(ct['f1@1']['mean_difference'])} {_ci(ct['f1@1'])} | "
            f"{_pp(ct['ndcg@5']['mean_difference'])} {_ci(ct['ndcg@5'])} | "
            f"{_pp(ct['ips_p@5']['mean_difference'])} {_ci(ct['ips_p@5'])} |"
        )
    md_path = out_dir / "e4_full_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[E4] ALL DONE -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
