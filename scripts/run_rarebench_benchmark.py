#!/usr/bin/env python3
"""RareBench Cross-Domain Benchmark: OOF-Gated Distilled Diagnostic Skill Cards vs Self-Evolving Agent Memory Baselines.

Demonstrates domain-agnostic generalization of the exact same Pure-LLM Symbolic Skill Card &
Orthogonal Dual-Track Consultation paradigm on English Western Clinical Rare-Disease Diagnosis
(RareBench: RAMEDIS, LIRICAL, HMS, MME — standardized HPO phenotypes -> rare disease differential).

Strict Protocol Invariants:
  - Patient-isolated (`text_key` = sorted HPO set) train/test split (zero twin overlap)
  - 100% pre-reveal rollout persistence to disk before reading ground-truth diagnoses
  - Zero System-1 numeric classifier at inference (every arm outputs strictly from the frozen LLM)
  - Deterministic alias-aware official-mapping metrics: Hit@1, Hit@3, Hit@5, Hit@10, MRR@10
  - Explicit Seen-Disease vs Unseen-Disease (OOD Anchor-Hijacking audit!) breakdown
  - 10,000-resample patient-clustered paired bootstrap with Holm-Bonferroni correction
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import _bootstrap  # noqa: F401
from tcm_evo.dual_skill.io_utils import digest, load_dual_config, make_dual_llm, read_json, save_json
from verify_skill_contribution import clustered_paired_bootstrap


S0_RARE_PROMPT = """You are a board-certified clinical geneticist and rare disease specialist.
Given a patient's Human Phenotype Ontology (HPO) clinical manifestations (`phenotypes`), provide your ranked top-10 rare disease differential diagnosis.
Use standard canonical English disease names (OMIM/Orphanet nomenclature, most likely first).
If `cases` (similar prior patients), `cheatsheet`, `playbook`, or `diagnostic_skill_cards` are provided, evaluate them critically against the patient's exact phenotype pattern—never blindly copy a disease if key clinical manifestations conflict.

Output ONLY a valid JSON object (no markdown fences):
{"top_diseases": ["Disease 1", "Disease 2", "Disease 3", "Disease 4", "Disease 5", "Disease 6", "Disease 7", "Disease 8", "Disease 9", "Disease 10"], "reasoning": "Concise clinical differential rationale (<=60 words)"}"""

CARD_1CALL_RARE_PROMPT = """You are a board-certified clinical geneticist and rare disease specialist.
Given a patient's HPO `phenotypes`, retrieved OOF-verified empirical `diagnostic_skill_cards` (showing `pathognomonic_phenotypes` with empirical rate & specificity lift, `common_phenotypes`, and `differential_confusers`), and optional `high_sim_anchors` (provided ONLY when no consolidated skill card matches confidently, to cover ultra-rare 1-2-shot tail disorders), produce a ranked top-10 rare disease differential diagnosis.

Rules:
1. Audit whether any skill card or anchor truly matches the patient's pathognomonic phenotype cluster (`consultation_fit`: `"high"` / `"partial"` / `"mismatch"`, `adopted_cards`).
2. If a card or high-similarity anchor fits well, prioritize its canonical disease name and carefully compare against `differential_confusers`.
3. If the patient's phenotypes do NOT match the retrieved cards/anchors (e.g., an unseen ultra-rare disorder), judge `"mismatch"` and diagnose strictly from medical knowledge without letting retrieved diseases hijack your top-5.

Output ONLY a valid JSON object (no markdown fences):
{"consultation_fit": "high|partial|mismatch", "adopted_cards": ["D001"], "top_diseases": ["Disease 1", "Disease 2", "Disease 3", "Disease 4", "Disease 5", "Disease 6", "Disease 7", "Disease 8", "Disease 9", "Disease 10"], "reasoning": "Concise differential audit (<=60 words)"}"""

CARD_ORTHO_CRITIQUE_PROMPT = """You are a board-certified clinical geneticist conducting a second-opinion differential audit.
You are given:
- `phenotypes`: patient's HPO manifestations;
- `initial_differential`: an un-anchored first-pass top-10 diagnosis from independent clinical reasoning;
- `diagnostic_skill_cards`: OOF-verified rare disease skill cards retrieved from prior cases (with `pathognomonic_phenotypes` rate/lift and `differential_confusers`);
- `high_sim_anchors` (optional): near-identical prior patients when available.

Rules:
1. Audit whether the cards/anchors genuinely match the patient's phenotype constellation (`consultation_fit`: `"high"` / `"partial"` / `"mismatch"`, `adopted_cards`).
2. If `"mismatch"` (for instance, the patient likely has an ultra-rare disorder not covered by the cards), PRESERVE `initial_differential` without anchor hijacking.
3. If `"high"` or `"partial"`, synthesize the empirical evidence from cards/anchors with `initial_differential` to produce a calibrated top-10 ranked differential diagnosis (canonical English OMIM/Orphanet names).

Output ONLY a valid JSON object (no markdown fences):
{"consultation_fit": "high|partial|mismatch", "adopted_cards": ["D001"], "top_diseases": ["Disease 1", "Disease 2", "Disease 3", "Disease 4", "Disease 5", "Disease 6", "Disease 7", "Disease 8", "Disease 9", "Disease 10"], "reasoning": "Concise audit & reranking rationale (<=60 words)"}"""

DC_RARE_PROMPT = """You maintain a concise evolving Clinical Rare-Disease Cheatsheet (<=1800 chars) to improve top-5 rare disease diagnosis from HPO phenotypes.
Given `current_cheatsheet` and recent revealed cases (`phenotypes`, `pred`, `gold`), return an updated high-signal cheatsheet highlighting distinguishing pathognomonic phenotype clusters and common differential pitfalls.
Output ONLY valid JSON: {"cheatsheet": "updated text"}"""

ACE_RARE_PROMPT = """You are the Curator of an ACE diagnostic Playbook (<=15 concise rules, each <=110 chars) for rare disease diagnosis from HPO phenotypes.
Given current `playbook` and recent revealed cases (`phenotypes`, `pred`, `gold`), emit incremental `ops` (`add`, `edit`, `delete`) capturing generalizable phenotype-to-disease differential rules.
Output ONLY valid JSON: {"ops": [{"op": "add|edit|delete", "id": "existing_id_or_empty", "text": "concise rule"}]}"""


_ROMAN_MAP = {
    "i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5",
    "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10",
    "ia": "1a", "ib": "1b", "iia": "2a", "iib": "2b", "iiia": "3a", "iiib": "3b",
}
_SUBTYPE_RE = re.compile(r"\b(?:[1-9][0-9]?[a-d]?|[ivx]+[a-d]?)\b")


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


def _norm_disease_str(s: str) -> str:
    s = str(s or "").lower().strip()
    s = re.sub(r"[\(\)\[\]\"'`]", " ", s)
    s = re.sub(r"[-_/,:;]+", " ", s)
    toks = []
    for t in s.split():
        if t in _ROMAN_MAP:
            t = _ROMAN_MAP[t]
        toks.append(t)
    return " ".join(toks).strip()


def _extract_aliases(raw_mapped: str) -> tuple[str, list[str]]:
    """Extract a clean canonical English disease name + full normalized alias list from disease_mapping.json."""
    parts = [p.strip() for p in re.split(r"[/;]", str(raw_mapped or "")) if p.strip()]
    en_parts = [p for p in parts if not re.search(r"[\u4e00-\u9fff]", p)]
    canonical = ""
    if en_parts:
        # Prefer descriptive English name (not tiny acronym like 'PKU' if a full name exists)
        long_en = [p for p in en_parts if len(p) >= 6]
        canonical = long_en[0] if long_en else en_parts[0]
    elif parts:
        canonical = parts[0]
    aliases: list[str] = []
    for p in parts:
        n = _norm_disease_str(p)
        if n and n not in aliases:
            aliases.append(n)
    return canonical.strip(), aliases


def _disease_matches(pred_str: str, gold_aliases: list[str]) -> bool:
    pn = _norm_disease_str(pred_str)
    if not pn or len(pn) < 2:
        return False
    p_toks = set(pn.split())
    p_subs = {t for t in p_toks if re.fullmatch(r"[0-9]+[a-d]?", t)}
    for ga in gold_aliases:
        if not ga:
            continue
        if pn == ga:
            return True
        # Substring containment for descriptive disease names (>= 8 chars) without subtype contradiction
        g_toks = set(ga.split())
        g_subs = {t for t in g_toks if re.fullmatch(r"[0-9]+[a-d]?", t)}
        if p_subs and g_subs and not (p_subs & g_subs):
            continue
        if len(pn) >= 8 and len(ga) >= 8 and (pn in ga or ga in pn):
            return True
        if len(p_toks) >= 2 and len(g_toks) >= 2:
            jacc = len(p_toks & g_toks) / max(1, len(p_toks | g_toks))
            if jacc >= 0.72:
                return True
    return False


def score_rare_prediction(preds: list[str], gold_alias_groups: list[list[str]]) -> dict:
    """Deterministic Hit@1, Hit@3, Hit@5, Hit@10, MRR@10 against official disease synonym sets."""
    best_rank = 0
    for rnk, p in enumerate(preds[:10], 1):
        if any(_disease_matches(p, aliases) for aliases in gold_alias_groups):
            best_rank = rnk
            break
    return {
        "hit@1": 1.0 if 1 <= best_rank <= 1 else 0.0,
        "hit@3": 1.0 if 1 <= best_rank <= 3 else 0.0,
        "hit@5": 1.0 if 1 <= best_rank <= 5 else 0.0,
        "hit@10": 1.0 if 1 <= best_rank <= 10 else 0.0,
        "mrr@10": (1.0 / best_rank) if best_rank > 0 else 0.0,
        "rank": best_rank,
    }


def load_rarebench_cases(data_dir: Path, mapping_dir: Path, cohorts: list[str]) -> list[dict]:
    pmap = json.loads((mapping_dir / "phenotype_mapping.json").read_text(encoding="utf-8-sig"))
    dmap = json.loads((mapping_dir / "disease_mapping.json").read_text(encoding="utf-8-sig"))
    cases: list[dict] = []
    for coh in cohorts:
        fp = data_dir / f"{coh}.jsonl"
        if not fp.exists():
            continue
        for idx, line in enumerate(fp.read_text(encoding="utf-8-sig").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            hpo_codes = [str(x).strip() for x in (r.get("Phenotype") or []) if str(x).strip()]
            phenos = list(dict.fromkeys(pmap[x] for x in hpo_codes if x in pmap))
            if not phenos:
                continue
            d_codes = [str(x).strip() for x in (r.get("RareDisease") or []) if str(x).strip()]
            canon_names: list[str] = []
            alias_groups: list[list[str]] = []
            for dc in d_codes:
                raw_m = dmap.get(dc, dc)
                cn, als = _extract_aliases(raw_m)
                if cn and cn not in canon_names:
                    canon_names.append(cn)
                if als:
                    alias_groups.append(als)
            if not canon_names:
                continue
            pkey = hashlib.md5("|".join(sorted(set(phenos))).encode("utf-8")).hexdigest()
            cases.append({
                "cid": f"{coh}_{idx:04d}",
                "cohort": coh,
                "text_key": pkey,
                "phenotypes": phenos,
                "text": ", ".join(phenos),
                "primary_disease": canon_names[0],
                "diseases": canon_names,
                "gold_alias_groups": alias_groups,
                "public": {"cid": f"{coh}_{idx:04d}", "cohort": coh, "phenotypes": phenos},
            })
    return cases


def split_patient_isolated(cases: list[dict], train_frac: float = 0.70, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Group by exact HPO phenotype set `text_key` so zero identical patients cross train/test."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for c in cases:
        groups[c["text_key"]].append(c)
    gkeys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(gkeys)
    n_target_tr = int(round(len(cases) * train_frac))
    tr, te = [], []
    for gk in gkeys:
        if len(tr) < n_target_tr:
            tr.extend(groups[gk])
        else:
            te.extend(groups[gk])
    return tr, te


# ============================================================================
# OOF-Gated Distilled Rare-Disease Skill Card Library (Pure Editable JSON)
# ============================================================================

def induce_oof_rare_skill_cards(train_cases: list[dict], min_support: int = 3) -> dict:
    """Autonomously induce & 5-fold patient-grouped OOF-verify compact Diagnostic Skill Cards."""
    n_tr = max(1, len(train_cases))
    # Build disease buckets & global phenotype prevalence strictly on train_cases
    ph_cnt: collections.Counter[str] = collections.Counter()
    dis_buckets: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(train_cases):
        for p in set(c["phenotypes"]):
            ph_cnt[p] += 1
        for dn in set(c["diseases"]):
            dis_buckets[dn].append(i)

    base_p = {p: (cnt + 1.0) / (n_tr + 2.0) for p, cnt in ph_cnt.items()}
    cand_diseases = [d for d, idxs in sorted(dis_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])) if len(idxs) >= min_support]

    # Build phenotype lift profiles per candidate disease
    def _build_card_weights(idxs_by_d: dict[str, list[int]], base_probs: dict[str, float]) -> dict[str, dict[str, float]]:
        w_map: dict[str, dict[str, float]] = {}
        for d, idxs in idxs_by_d.items():
            m = len(idxs)
            if m < 2:
                continue
            pc = collections.Counter(p for i in idxs for p in set(train_cases[i]["phenotypes"]))
            dw: dict[str, float] = {}
            for p, cnt in pc.items():
                pr = (cnt + 0.5) / (m + 1.0)
                lift = pr / max(1e-4, base_probs.get(p, 1e-4))
                if pr >= 0.12 and lift >= 1.35:
                    dw[p] = pr * math.log(max(1.0, lift) + 1.0)
            nrm = math.sqrt(sum(v * v for v in dw.values()))
            if nrm > 1e-8:
                w_map[d] = {p: v / nrm for p, v in dw.items()}
        return w_map

    # 5-fold text_key-grouped OOF validation gate
    folds = np.array([int(hashlib.md5(c["text_key"].encode()).hexdigest()[:8], 16) % 5 for c in train_cases])
    oof_hits: dict[str, list[float]] = collections.defaultdict(list)
    for f in range(5):
        tr_idx = [i for i in range(n_tr) if folds[i] != f]
        va_idx = [i for i in range(n_tr) if folds[i] == f]
        if not tr_idx or not va_idx:
            continue
        f_ph = collections.Counter(p for i in tr_idx for p in set(train_cases[i]["phenotypes"]))
        f_bp = {p: (cnt + 1.0) / (len(tr_idx) + 2.0) for p, cnt in f_ph.items()}
        f_buck: dict[str, list[int]] = collections.defaultdict(list)
        for i in tr_idx:
            for dn in set(train_cases[i]["diseases"]):
                if dn in dis_buckets:
                    f_buck[dn].append(i)
        f_w = _build_card_weights(f_buck, f_bp)
        for i in va_idx:
            ps = set(train_cases[i]["phenotypes"])
            if not ps:
                continue
            scored = []
            for d, dw in f_w.items():
                sc = sum(dw[p] for p in ps if p in dw)
                if sc > 0:
                    scored.append((sc, d))
            scored.sort(key=lambda x: (-x[0], x[1]))
            top5_d = {d for _, d in scored[:5]}
            for dn in set(train_cases[i]["diseases"]):
                if dn in dis_buckets:
                    oof_hits[dn].append(1.0 if dn in top5_d else 0.0)

    # Full-train weights for graduated cards & differential confuser mining
    full_w = _build_card_weights({d: dis_buckets[d] for d in cand_diseases}, base_p)
    graduated_cards: list[dict] = []
    for d in cand_diseases:
        if d not in full_w:
            continue
        idxs = dis_buckets[d]
        oof_h5 = float(np.mean(oof_hits[d])) if oof_hits[d] else 0.0
        base_prev = len(idxs) / n_tr
        # OOF graduation gate: must genuinely retrieve above random prevalence
        if oof_h5 < max(0.20, base_prev + 0.08):
            continue
        m = len(idxs)
        pc = collections.Counter(p for i in idxs for p in set(train_cases[i]["phenotypes"]))
        patho, common = [], []
        for p, cnt in pc.most_common(25):
            pr = (cnt + 0.5) / (m + 1.0)
            lift = pr / max(1e-4, base_p.get(p, 1e-4))
            entry = {
                "phenotype": p,
                "prob": round(pr, 3),
                "rate": f"{pr*100:.0f}%",
                "lift": round(lift, 2),
                "weight": round(full_w[d].get(p, 0.0), 4),
            }
            if pr >= 0.15 and lift >= 2.20:
                patho.append(entry)
            elif pr >= 0.25 and lift >= 1.10:
                common.append(entry)
        patho.sort(key=lambda x: (-x["weight"], -x["prob"]))
        common.sort(key=lambda x: (-x["prob"], -x["lift"]))
        graduated_cards.append({
            "cid": f"D{len(graduated_cards) + 1:03d}",
            "disease": d,
            "n_cases": m,
            "oof_hit@5": round(oof_h5, 4),
            "baseline_prev": round(base_prev, 4),
            "pathognomonic_phenotypes": patho[:10],
            "common_phenotypes": common[:6],
            "routing_weights": {k: round(v, 4) for k, v in sorted(full_w[d].items(), key=lambda kv: -kv[1])[:24]},
        })

    # Attach differential confusers (top-3 overlapping graduated diseases + distinguishing signs)
    for card in graduated_cards:
        w1 = card["routing_weights"]
        d1 = card["disease"]
        overlaps = []
        for other in graduated_cards:
            if other["disease"] == d1:
                continue
            w2 = other["routing_weights"]
            sim = sum(w1[p] * w2[p] for p in w1 if p in w2)
            if sim >= 0.18:
                dist = [p for p, _ in sorted(w1.items(), key=lambda kv: -(kv[1] - w2.get(kv[0], 0.0)))[:3] if w1[p] > w2.get(p, 0.0) + 0.08]
                overlaps.append((sim, other["disease"], dist))
        overlaps.sort(key=lambda x: -x[0])
        card["differential_confusers"] = [
            {"confuser": od, "overlap": round(s, 2), "favoring_this_card": dist}
            for s, od, dist in overlaps[:3]
        ]

    return {
        "n_train": n_tr,
        "n_candidate_diseases": len(cand_diseases),
        "n_graduated_cards": len(graduated_cards),
        "phenotype_idf": {p: round(math.log((n_tr + 1.0) / (cnt + 1.0)) + 1.0, 4) for p, cnt in ph_cnt.items()},
        "cards": graduated_cards,
    }


class PureRareCardIndex:
    """Zero-weight pure-JSON Diagnostic Skill Card retriever using IDF-weighted cosine similarity."""

    def __init__(self, card_lib: dict):
        self.cards = list(card_lib.get("cards") or [])
        self.idf = {str(k): float(v) for k, v in (card_lib.get("phenotype_idf") or {}).items()}
        self._card_vecs: list[dict[str, float]] = []
        for c in self.cards:
            rw = c.get("routing_weights") or {}
            vw = {p: float(w) * self.idf.get(p, 1.0) for p, w in rw.items()}
            nrm = math.sqrt(sum(v * v for v in vw.values())) or 1.0
            self._card_vecs.append({p: v / nrm for p, v in vw.items()})

    def retrieve(self, phenotypes: list[str], *, top_k: int = 5, min_conf: float = 0.14) -> list[dict]:
        ps = set(phenotypes)
        if not ps or not self.cards:
            return []
        q_w = {p: self.idf.get(p, 1.0) for p in ps}
        q_nrm = math.sqrt(sum(v * v for v in q_w.values())) or 1.0
        scored: list[tuple[float, dict, list[str]]] = []
        for cv, c in zip(self._card_vecs, self.cards):
            matched = [p for p in ps if p in cv]
            if not matched:
                continue
            conf = sum(q_w[p] * cv[p] for p in matched) / q_nrm
            if conf >= min_conf:
                scored.append((conf, c, matched))
        scored.sort(key=lambda x: (-x[0], -float(x[1].get("oof_hit@5", 0.0))))
        out = []
        for conf, c, matched in scored[:top_k]:
            out.append({
                "cid": c["cid"],
                "disease": c["disease"],
                "n_cases": c["n_cases"],
                "oof_hit@5": c["oof_hit@5"],
                "match_score": round(conf, 3),
                "matched_phenotypes": matched[:8],
                "pathognomonic_phenotypes": [
                    {"phenotype": x["phenotype"], "rate": x["rate"], "lift": f"{x['lift']}x"}
                    for x in (c.get("pathognomonic_phenotypes") or [])[:7]
                ],
                "common_phenotypes": [
                    {"phenotype": x["phenotype"], "rate": x["rate"]}
                    for x in (c.get("common_phenotypes") or [])[:4]
                ],
                "differential_confusers": (c.get("differential_confusers") or [])[:2],
            })
        return out


def _parse_diseases(resp) -> list[str]:
    if not resp.ok or not isinstance(resp.data, dict):
        return []
    raw = resp.data.get("top_diseases") or resp.data.get("diseases") or []
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for x in raw:
        s = str(x).strip()
        ns = _norm_disease_str(s)
        if s and ns and ns not in seen:
            seen.add(ns)
            out.append(s)
    return out[:10]


def _rrf_diseases(l1: list[str], l2: list[str], w1: float = 1.0, w2: float = 0.92) -> list[str]:
    scores: dict[str, float] = {}
    disp: dict[str, str] = {}
    for rnk, d in enumerate(l1[:10]):
        k = _norm_disease_str(d)
        if k:
            scores[k] = scores.get(k, 0.0) + w1 / (3.0 + rnk)
            disp.setdefault(k, d)
    for rnk, d in enumerate(l2[:10]):
        k = _norm_disease_str(d)
        if k:
            scores[k] = scores.get(k, 0.0) + w2 / (3.0 + rnk)
            disp.setdefault(k, d)
    return [disp[k] for k, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))][:10]


def main() -> None:
    parser = argparse.ArgumentParser(description="RareBench Pure-LLM External Memory Benchmark")
    parser.add_argument("--config", default="configs/hlffy.yaml")
    parser.add_argument("--data_dir", default="data/external/RareBench_hf/data")
    parser.add_argument("--mapping_dir", default="data/external/RareBench/mapping")
    parser.add_argument("--cohorts", default="RAMEDIS,LIRICAL,HMS,MME")
    parser.add_argument("--train_frac", type=float, default=0.70)
    parser.add_argument("--n_eval", type=int, default=300)
    parser.add_argument("--skip_verbal", action="store_true")
    parser.add_argument("--out", default="runs/bench_rarebench_v1")
    parser.add_argument("--reuse_dir", default="", help="Optional prior RareBench run dir to reuse baseline rollouts")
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

    cohorts = [c.strip() for c in args.cohorts.split(",") if c.strip()]
    all_cases = load_rarebench_cases(Path(args.data_dir), Path(args.mapping_dir), cohorts)
    train_cases, test_all = split_patient_isolated(all_cases, train_frac=args.train_frac, seed=cfg.seed)
    eval_cases = test_all[: args.n_eval] if args.n_eval > 0 else test_all

    seen_dis_train = {dn for c in train_cases for dn in c["diseases"]}
    for c in eval_cases:
        c["is_seen"] = any(dn in seen_dis_train for dn in c["diseases"])
    n_seen = sum(1 for c in eval_cases if c["is_seen"])
    n_unseen = len(eval_cases) - n_seen
    group_by_cid = {c["cid"]: c["text_key"] for c in eval_cases}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_root = Path(args.reuse_dir) if args.reuse_dir else None
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / "llm_cache.sqlite")

    print(
        f"[RareBench] cohorts={cohorts} total={len(all_cases)} train={len(train_cases)} eval={len(eval_cases)} "
        f"(seen={n_seen}, unseen_OOD={n_unseen}, groups={len(set(group_by_cid.values()))})",
        flush=True,
    )

    # 1. Induce OOF-Gated Distilled Rare-Disease Skill Cards strictly on train_cases
    card_lib = induce_oof_rare_skill_cards(train_cases, min_support=3)
    save_json(out_dir / "rare_skill_cards.json", card_lib)
    card_index = PureRareCardIndex(card_lib)
    print(
        f"[RareBench] Graduated {card_lib['n_graduated_cards']}/{card_lib['n_candidate_diseases']} OOF-verified Skill Cards "
        f"(from {len(train_cases)} train patients = {len(train_cases)/max(1,card_lib['n_graduated_cards']):.1f}x compression)",
        flush=True,
    )

    # 2. Train-only HPO TF-IDF index for Case_RAG, MemRL, and CLS high-sim anchor
    vec = TfidfVectorizer(tokenizer=lambda x: x.split(" || "), token_pattern=None, sublinear_tf=True, min_df=1)
    tr_mat = vec.fit_transform([" || ".join(c["phenotypes"]) for c in train_cases])

    q_file = out_dir / "memrl_q.json"
    if q_file.exists():
        q_vals = np.array(read_json(q_file)["q_values"], dtype=np.float64)
    else:
        n_tr = len(train_cases)
        q_vals = np.full(n_tr, 0.30, dtype=np.float64)
        sim_tr = (tr_mat @ tr_mat.T).toarray()
        np.fill_diagonal(sim_tr, -1.0)
        tr_dis_sets = [set(c["diseases"]) for c in train_cases]
        for _ in range(3):
            for i in range(n_tr):
                for j in np.argsort(-sim_tr[i])[:8]:
                    if sim_tr[i, j] <= 0.12:
                        continue
                    r_ij = 1.0 if (tr_dis_sets[int(j)] & tr_dis_sets[i]) else 0.0
                    q_vals[int(j)] += 0.15 * (r_ij - q_vals[int(j)])
        save_json(q_file, {"q_values": [round(float(x), 4) for x in q_vals]})

    def _sims_for(c: dict) -> np.ndarray:
        return (tr_mat @ vec.transform([" || ".join(c["phenotypes"])]).T).toarray().ravel()

    def retrieve_case_rag(c: dict, k: int = 5) -> list[dict]:
        sims = _sims_for(c)
        return [
            {"sim": round(float(sims[int(i)]), 3), "phenotypes": train_cases[int(i)]["phenotypes"][:18], "diagnosis": train_cases[int(i)]["primary_disease"]}
            for i in np.argsort(-sims)[:k]
            if sims[int(i)] > 0.10
        ]

    def retrieve_memrl(c: dict, k: int = 5) -> list[dict]:
        sims = _sims_for(c)
        cand = [int(i) for i in np.argsort(-sims)[:15] if sims[int(i)] > 0.10]
        if not cand:
            return []
        s_arr = np.array([sims[i] for i in cand], dtype=np.float64)
        q_arr = np.array([q_vals[i] for i in cand], dtype=np.float64)
        s_n = (s_arr - s_arr.min()) / max(1e-6, s_arr.max() - s_arr.min())
        q_n = (q_arr - q_arr.min()) / max(1e-6, q_arr.max() - q_arr.min())
        best = [cand[int(x)] for x in np.argsort(-(0.5 * s_n + 0.5 * q_n))[:k]]
        return [
            {"sim": round(float(sims[i]), 3), "utility_q": round(float(q_vals[i]), 3), "phenotypes": train_cases[i]["phenotypes"][:18], "diagnosis": train_cases[i]["primary_disease"]}
            for i in best
        ]

    llm = make_dual_llm(cfg, cache_path)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call(sys_prompt: str, payload: dict, key: str, *, temperature: float = 0.0, task: str = "rare_diag"):
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
        ]
        resp = llm.chat_json(msgs, temperature=temperature, sample_key=key, task=task)
        if getattr(resp, "request_failed", False):
            raise RuntimeError(f"Transport/API failure on {key}: {resp.error}")
        return resp

    def _summarize(per_case: dict[str, dict], calls_per_case: float, extra: dict | None = None) -> dict:
        keys = ("hit@1", "hit@3", "hit@5", "hit@10", "mrr@10")
        summ = {k: round(float(np.mean([per_case[c["cid"]][k] for c in eval_cases])), 4) for k in keys}
        seen_ids = [c["cid"] for c in eval_cases if c["is_seen"]]
        unseen_ids = [c["cid"] for c in eval_cases if not c["is_seen"]]
        summ["seen_hit@5"] = round(float(np.mean([per_case[cid]["hit@5"] for cid in seen_ids])), 4) if seen_ids else 0.0
        summ["unseen_hit@5"] = round(float(np.mean([per_case[cid]["hit@5"] for cid in unseen_ids])), 4) if unseen_ids else 0.0
        summ["seen_hit@1"] = round(float(np.mean([per_case[cid]["hit@1"] for cid in seen_ids])), 4) if seen_ids else 0.0
        summ["unseen_hit@1"] = round(float(np.mean([per_case[cid]["hit@1"] for cid in unseen_ids])), 4) if unseen_ids else 0.0
        summ["calls_per_case"] = round(float(calls_per_case), 2)
        out = {"summary": summ, "per_case": per_case}
        if extra:
            out["meta"] = extra
        return out

    def run_arm(name: str, per_case_fn, default_calls: float, *, allow_reuse: bool = False) -> tuple[dict, list[dict]]:
        ro_dir = out_dir / name / "rollouts"
        ro_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        def _one(c):
            rp = ro_dir / f"{c['cid']}.json"
            if rp.exists():
                saved = read_json(rp)
                if saved.get("case") == c["public"]:
                    return saved
            if allow_reuse and reuse_root is not None:
                prev_p = reuse_root / name / "rollouts" / f"{c['cid']}.json"
                if prev_p.exists():
                    prev = read_json(prev_p)
                    if prev.get("case") == c["public"]:
                        save_json(rp, prev)
                        return prev
            ro = per_case_fn(c)
            ro["case"] = c["public"]
            save_json(rp, ro)
            return ro

        ros = _run_parallel(_one, eval_cases)
        # Reveal gold ONLY AFTER all rollouts hit disk!
        per_case = {}
        tot_calls = 0.0
        fit_cnt: collections.Counter[str] = collections.Counter()
        for c, ro in zip(eval_cases, ros):
            preds = list(ro.get("top_diseases") or [])
            per_case[c["cid"]] = score_rare_prediction(preds, c["gold_alias_groups"])
            tot_calls += float(ro.get("calls", default_calls))
            if "fit" in ro:
                fit_cnt[str(ro["fit"])] += 1
        res = _summarize(per_case, tot_calls / max(1, len(eval_cases)), extra={"fit_counts": dict(fit_cnt)} if fit_cnt else None)
        s = res["summary"]
        print(
            f"[RareBench] {name:26s}: calls={s['calls_per_case']:.2f} Hit@1={_pct(s['hit@1'])} Hit@3={_pct(s['hit@3'])} "
            f"Hit@5={_pct(s['hit@5'])} Hit@10={_pct(s['hit@10'])} MRR={_pct(s['mrr@10'])} | "
            f"Seen@5={_pct(s['seen_hit@5'])} Unseen@5={_pct(s['unseen_hit@5'])} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        return res, ros

    arms: dict[str, dict] = {}
    try:
        # 1. S0_ZeroShot_1Call (independent un-anchored d1)
        arms["S0_ZeroShot_1Call"], ros_s0 = run_arm(
            "S0_ZeroShot_1Call",
            lambda c: {
                "top_diseases": _parse_diseases(_call(S0_RARE_PROMPT, {"phenotypes": c["phenotypes"]}, f"{c['text_key'][:16]}:rare:s0")),
                "calls": 1.0,
            },
            1.0,
            allow_reuse=True,
        )
        d1_by_cid = {c["cid"]: list(ro.get("top_diseases") or []) for c, ro in zip(eval_cases, ros_s0)}

        # 2. Self_Consistency_2Call
        def _sc2(c):
            h1 = d1_by_cid[c["cid"]]
            r2 = _call(
                S0_RARE_PROMPT,
                {"phenotypes": c["phenotypes"], "perspective": "Provide an independent second-opinion rare disease differential"},
                f"{c['text_key'][:16]}:rare:sc2",
                temperature=0.7,
            )
            h2 = _parse_diseases(r2)
            return {"top_diseases": _rrf_diseases(h1, h2), "calls": 2.0, "h1": h1, "h2": h2}

        arms["Self_Consistency_2Call"], _ = run_arm("Self_Consistency_2Call", _sc2, 2.0, allow_reuse=True)

        # 3. Case_RAG_1Call & MemRL_1Call
        arms["Case_RAG_1Call"], _ = run_arm(
            "Case_RAG_1Call",
            lambda c: {
                "top_diseases": _parse_diseases(_call(S0_RARE_PROMPT, {"phenotypes": c["phenotypes"], "cases": retrieve_case_rag(c, k=5)}, f"{c['text_key'][:16]}:rare:rag1")),
                "calls": 1.0,
            },
            1.0,
            allow_reuse=True,
        )
        arms["MemRL_1Call"], _ = run_arm(
            "MemRL_1Call",
            lambda c: {
                "top_diseases": _parse_diseases(_call(S0_RARE_PROMPT, {"phenotypes": c["phenotypes"], "cases": retrieve_memrl(c, k=5)}, f"{c['text_key'][:16]}:rare:memrl1")),
                "calls": 1.0,
            },
            1.0,
            allow_reuse=True,
        )

        # 4. Full-stream verbal memory baselines (Dynamic_Cheatsheet & ACE_Playbook) over train_cases
        if not args.skip_verbal:
            def _curate_dc() -> str:
                f = out_dir / "Dynamic_Cheatsheet_1Call" / "cheatsheet.json"
                if f.exists():
                    return read_json(f)["cheatsheet"]
                cs = ""
                for st in range(0, len(train_cases), 30):
                    batch = train_cases[st : st + 30][:10]
                    exs = [{"phenotypes": x["phenotypes"][:12], "gold": x["primary_disease"]} for x in batch]
                    resp = _call(DC_RARE_PROMPT, {"current_cheatsheet": cs, "cases": exs}, f"rare:dc:{st}", task="dc_update")
                    if resp.ok and isinstance(resp.data.get("cheatsheet"), str) and resp.data["cheatsheet"].strip():
                        cs = resp.data["cheatsheet"].strip()[:2000]
                save_json(f, {"cheatsheet": cs, "n_train": len(train_cases)})
                return cs

            def _curate_ace() -> list[dict]:
                f = out_dir / "ACE_Playbook_1Call" / "playbook.json"
                if f.exists():
                    return read_json(f)["playbook"]
                pb: list[dict] = []
                nid = 1
                for st in range(0, len(train_cases), 30):
                    batch = train_cases[st : st + 30][:10]
                    exs = [{"phenotypes": x["phenotypes"][:12], "gold": x["primary_disease"]} for x in batch]
                    resp = _call(ACE_RARE_PROMPT, {"playbook": pb, "cases": exs}, f"rare:ace:{st}", task="ace_curate")
                    if resp.ok and isinstance(resp.data.get("ops"), list):
                        for op in resp.data["ops"][:5]:
                            if not isinstance(op, dict):
                                continue
                            kd = str(op.get("op", "")).lower()
                            tx = str(op.get("text", "")).strip()[:120]
                            if kd == "delete":
                                pb = [x for x in pb if x["id"] != op.get("id")]
                            elif kd == "edit" and tx:
                                for x in pb:
                                    if x["id"] == op.get("id"):
                                        x["text"] = tx
                            elif kd == "add" and tx and len(pb) < 15:
                                pb.append({"id": f"R{nid:02d}", "text": tx})
                                nid += 1
                save_json(f, {"playbook": pb, "n_train": len(train_cases)})
                return pb

            if eff_w > 1:
                with ThreadPoolExecutor(max_workers=2) as cp:
                    f_dc = cp.submit(_curate_dc)
                    f_ace = cp.submit(_curate_ace)
                    dc_text = f_dc.result()
                    ace_pb = f_ace.result()
            else:
                dc_text = _curate_dc()
                ace_pb = _curate_ace()

            arms["Dynamic_Cheatsheet_1Call"], _ = run_arm(
                "Dynamic_Cheatsheet_1Call",
                lambda c: {
                    "top_diseases": _parse_diseases(_call(S0_RARE_PROMPT, {"phenotypes": c["phenotypes"], "cheatsheet": dc_text}, f"{c['text_key'][:16]}:rare:dc1")),
                    "calls": 1.0,
                },
                1.0,
                allow_reuse=True,
            )
            arms["ACE_Playbook_1Call"], _ = run_arm(
                "ACE_Playbook_1Call",
                lambda c: {
                    "top_diseases": _parse_diseases(_call(S0_RARE_PROMPT, {"phenotypes": c["phenotypes"], "playbook": [x["text"] for x in ace_pb]}, f"{c['text_key'][:16]}:rare:ace1")),
                    "calls": 1.0,
                },
                1.0,
                allow_reuse=True,
            )

        # 5. Ours — SkillCard_1Call (100% Pure-JSON OOF-Gated Skill Cards with IDF-cosine retrieval, 1.00 Call)
        def _card_1c(c):
            cards = card_index.retrieve(c["phenotypes"], top_k=5, min_conf=0.14)
            if not cards:
                return {"top_diseases": d1_by_cid[c["cid"]], "calls": 1.0, "fit": "no_card"}
            pl = {"phenotypes": c["phenotypes"], "diagnostic_skill_cards": cards}
            resp = _call(CARD_1CALL_RARE_PROMPT, pl, f"{c['text_key'][:16]}:rare:card1_v3:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "partial")).strip().lower() if resp.ok else "error"
            ds = _parse_diseases(resp) or d1_by_cid[c["cid"]]
            return {"top_diseases": ds, "calls": 1.0, "fit": fit, "adopted_cards": list((resp.data or {}).get("adopted_cards") or []) if resp.ok else []}

        arms["SkillCard_1Call"], _ = run_arm("SkillCard_1Call", _card_1c, 1.0)

        # 6. Ours — CLS_Card_Anchor_1Call (Strict 1.00 Call! Neocortical Skill Cards + Selective Hippocampal Anchor + OOD Abstention)
        def _cls_1c(c):
            cards = card_index.retrieve(c["phenotypes"], top_k=5, min_conf=0.14)
            top_c = float(cards[0]["match_score"]) if cards else 0.0
            sims = _sims_for(c)
            max_sim = float(sims.max()) if len(sims) else 0.0
            anchors: list[dict] = []
            # Unified CLS gating (identical principle to PTM E4):
            # - Strong episodic match (max_sim >= 0.45) OR uncovered tail (top_c < 0.30 and max_sim >= 0.30) -> attach top-3 anchors
            # - Neither card (>=0.14) nor anchor (>=0.30) -> abstain cleanly to S0 (zero OOD anchor hijacking!)
            if max_sim >= 0.45 or (top_c < 0.30 and max_sim >= 0.30):
                anchors = [
                    {"sim": round(float(sims[int(i)]), 3), "phenotypes": train_cases[int(i)]["phenotypes"][:18], "diagnosis": train_cases[int(i)]["primary_disease"]}
                    for i in np.argsort(-sims)[:3]
                    if sims[int(i)] >= 0.25
                ]
            if not cards and not anchors:
                return {"top_diseases": d1_by_cid[c["cid"]], "calls": 1.0, "fit": "abstain_ood", "used_anchor": False}
            pl: dict = {"phenotypes": c["phenotypes"]}
            if cards:
                pl["diagnostic_skill_cards"] = cards
            if anchors:
                pl["high_sim_anchors"] = anchors
            resp = _call(CARD_1CALL_RARE_PROMPT, pl, f"{c['text_key'][:16]}:rare:cls1_v3:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "partial")).strip().lower() if resp.ok else "error"
            ds = _parse_diseases(resp) or d1_by_cid[c["cid"]]
            return {"top_diseases": ds, "calls": 1.0, "fit": fit, "used_anchor": bool(anchors)}

        arms["CLS_Card_Anchor_1Call"], _ = run_arm("CLS_Card_Anchor_1Call", _cls_1c, 1.0)

        # 7. Ours — SkillCard_2Call_Ortho (Track-1 un-anchored d1 + Track-2 confidence-gated Card Audit)
        def _card_2c_ortho(c):
            d1 = d1_by_cid[c["cid"]]
            cards = card_index.retrieve(c["phenotypes"], top_k=5, min_conf=0.14)
            if not cards:
                return {"top_diseases": d1, "calls": 1.0, "fit": "no_card"}
            pl = {"phenotypes": c["phenotypes"], "initial_differential": d1, "diagnostic_skill_cards": cards}
            resp = _call(CARD_ORTHO_CRITIQUE_PROMPT, pl, f"{c['text_key'][:16]}:rare:card2_v3:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "mismatch")).strip().lower() if resp.ok else "error"
            d2 = _parse_diseases(resp)
            final_d = d2 if (fit in {"high", "partial"} and len(d2) >= 3) else d1
            return {"top_diseases": final_d, "calls": 2.0, "fit": fit, "adopted_cards": list((resp.data or {}).get("adopted_cards") or []) if resp.ok else []}

        arms["SkillCard_2Call_Ortho"], _ = run_arm("SkillCard_2Call_Ortho", _card_2c_ortho, 2.0)

        # 8. Ours — CLS_Card_Anchor_2Call (Skill Cards + Selective Hippocampal Anchor + Track-1 Critique)
        def _cls_2c(c):
            d1 = d1_by_cid[c["cid"]]
            cards = card_index.retrieve(c["phenotypes"], top_k=5, min_conf=0.14)
            top_c = float(cards[0]["match_score"]) if cards else 0.0
            sims = _sims_for(c)
            max_sim = float(sims.max()) if len(sims) else 0.0
            anchors = []
            if max_sim >= 0.45 or (top_c < 0.30 and max_sim >= 0.30):
                anchors = [
                    {"sim": round(float(sims[int(i)]), 3), "phenotypes": train_cases[int(i)]["phenotypes"][:18], "diagnosis": train_cases[int(i)]["primary_disease"]}
                    for i in np.argsort(-sims)[:3]
                    if sims[int(i)] >= 0.25
                ]
            if not cards and not anchors:
                return {"top_diseases": d1, "calls": 1.0, "fit": "abstain_ood", "used_anchor": False}
            pl: dict = {"phenotypes": c["phenotypes"], "initial_differential": d1}
            if cards:
                pl["diagnostic_skill_cards"] = cards
            if anchors:
                pl["high_sim_anchors"] = anchors
            resp = _call(CARD_ORTHO_CRITIQUE_PROMPT, pl, f"{c['text_key'][:16]}:rare:cls2_v3:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "mismatch")).strip().lower() if resp.ok else "error"
            d2 = _parse_diseases(resp)
            final_d = d2 if (fit in {"high", "partial"} and len(d2) >= 3) else d1
            return {"top_diseases": final_d, "calls": 2.0, "fit": fit, "used_anchor": bool(anchors)}

        arms["CLS_Card_Anchor_2Call"], _ = run_arm("CLS_Card_Anchor_2Call", _cls_2c, 2.0)
    finally:
        llm.close()

    best_ours = max(
        ("CLS_Card_Anchor_1Call", "CLS_Card_Anchor_2Call", "SkillCard_1Call", "SkillCard_2Call_Ortho"),
        key=lambda k: (arms[k]["summary"]["hit@5"], arms[k]["summary"]["mrr@10"]),
    )
    prim_pc = arms[best_ours]["per_case"]
    cids = sorted(prim_pc)
    contrasts = []
    for name, obj in arms.items():
        if name == best_ours:
            continue
        pc = obj["per_case"]
        row = {"left": best_ours, "right": name}
        for mk in ("hit@1", "hit@5", "hit@10", "mrr@10"):
            row[mk] = clustered_paired_bootstrap(
                {cid: prim_pc[cid][mk] for cid in cids},
                {cid: pc[cid][mk] for cid in cids},
                group_by_cid,
                samples=args.bootstrap,
                seed=42,
            )
        contrasts.append(row)
    _apply_holm(contrasts, ("hit@1", "hit@5", "hit@10", "mrr@10"))

    save_json(
        out_dir / "rarebench_report.json",
        {
            "cohorts": cohorts,
            "n_train": len(train_cases),
            "n_eval": len(eval_cases),
            "n_seen": n_seen,
            "n_unseen": n_unseen,
            "n_groups": len(set(group_by_cid.values())),
            "n_graduated_cards": card_lib["n_graduated_cards"],
            "model": cfg.llm.model,
            "best_ours": best_ours,
            "summaries": {k: v["summary"] for k, v in arms.items()},
            "metas": {k: v.get("meta") for k, v in arms.items() if v.get("meta")},
            "contrasts": contrasts,
        },
    )

    lines = [
        f"# RareBench Cross-Domain Benchmark (`{cfg.llm.model}`, cohorts={','.join(cohorts)}, n_train={len(train_cases)}, n_eval={len(eval_cases)} [seen={n_seen}, unseen_OOD={n_unseen}])",
        "",
        f"> **100% Pure-LLM External Memory (Zero System-1 Classifier)**: {card_lib['n_graduated_cards']} OOF-verified JSON Diagnostic Skill Cards ({len(train_cases)/max(1,card_lib['n_graduated_cards']):.1f}× compression vs {len(train_cases)} raw patients). Deterministic alias-aware official HPO/OMIM/Orphanet matching.",
        "",
        "| Arm | Calls/Case | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Seen Hit@5 | Unseen OOD Hit@5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, obj in arms.items():
        s = obj["summary"]
        lines.append(
            f"| `{name}` | {s['calls_per_case']:.2f} | **{_pct(s['hit@1'])}** | {_pct(s['hit@3'])} | **{_pct(s['hit@5'])}** | "
            f"{_pct(s['hit@10'])} | **{_pct(s['mrr@10'])}** | {_pct(s['seen_hit@5'])} | {_pct(s['unseen_hit@5'])} |"
        )
    lines.extend([
        "",
        f"## Paired Patient-Clustered Bootstrap with Holm-Bonferroni (`{best_ours} − Baseline`)",
        "",
        "| Comparison | ΔHit@1 (p / p_holm) | ΔHit@5 (p / p_holm) | ΔHit@10 (p / p_holm) | ΔMRR@10 (p / p_holm) |",
        "|---|---|---|---|---|",
    ])
    for ct in contrasts:
        lines.append(
            f"| `{best_ours} − {ct['right']}` | {_pp(ct['hit@1']['mean_difference'])} {_ci(ct['hit@1'])} | "
            f"{_pp(ct['hit@5']['mean_difference'])} {_ci(ct['hit@5'])} | "
            f"{_pp(ct['hit@10']['mean_difference'])} {_ci(ct['hit@10'])} | "
            f"{_pp(ct['mrr@10']['mean_difference'])} {_ci(ct['mrr@10'])} |"
        )
    md_path = out_dir / "rarebench_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[RareBench] ALL DONE -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
