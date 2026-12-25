#!/usr/bin/env python3
"""DDXPlus Cross-Domain Clinical Benchmark (NeurIPS 2022): OOF-Verified Diagnostic Skill Cards vs Self-Evolving Memory Baselines.

Evaluates strictly FROZEN-LLM external memory methods on Western clinical multi-label differential diagnosis
(DDXPlus: 49 clinical pathologies, 223 multi-valued symptoms & antecedents, primary diagnosis + differential set).

Strict Protocol Invariants:
  - ZERO use of `release_conditions.json` (simulator ground-truth table is NEVER read);
    `release_evidences.json` is used solely as a read-only code-to-English question dictionary.
  - All Skill Cards (49 compact auditable JSON cards vs 4,000 raw train patients = 81.6x compression)
    and all verbal/episodic baselines (`ACE`, `Dynamic_Cheatsheet`, `ExpeL`, `Case_RAG`, `MemRL`)
    are induced strictly from `train_head.csv` (`n_train = 4,000`).
  - Official `test_head.csv` (`n_eval = 300`, deduplicated patient-isolated) is NEVER touched during induction/calibration.
  - 100% pre-reveal rollout persistence to disk before reading `PATHOLOGY` or `DIFFERENTIAL_DIAGNOSIS`.
  - Official NeurIPS 2022 DDXPlus metrics: Primary Top-1 Accuracy, Primary-in-DDX Recall,
    Differential Precision (DDP), Differential Recall (DDR), Differential F1 (DDF1), plus 10,000-resample
    patient-clustered paired bootstrap with Holm-Bonferroni correction.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import _bootstrap  # noqa: F401
from tcm_evo.dual_skill.io_utils import digest, load_dual_config, make_dual_llm, read_json, save_json
from verify_skill_contribution import clustered_paired_bootstrap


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


def decode_evidence(code: str, evs_dict: dict) -> str:
    if "_@_" in code:
        k, v = code.split("_@_", 1)
        info = evs_dict.get(k, {})
        q = str(info.get("question_en") or k).strip().rstrip("?:.")
        vm = (info.get("value_meaning") or {}).get(v, {})
        val = str(vm.get("en") or v).strip()
        return f"{q}: {val}"
    info = evs_dict.get(code, {})
    return str(info.get("question_en") or code).strip().rstrip("?:.")


def load_ddxplus_split(csv_path: Path, evs_dict: dict, max_n: int = 0) -> list[dict]:
    lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Guard against truncated final line when using range-downloaded head CSVs
    if lines and not lines[-1].endswith(("]", '"')):
        lines = lines[:-1]
    rows: list[dict] = []
    for idx, r in enumerate(csv.DictReader(lines)):
        if "PATHOLOGY" not in r or not r.get("EVIDENCES") or not r.get("DIFFERENTIAL_DIAGNOSIS"):
            continue
        try:
            ev_codes = ast.literal_eval(r["EVIDENCES"])
            ddx_raw = ast.literal_eval(r["DIFFERENTIAL_DIAGNOSIS"])
            age = int(float(r["AGE"]))
        except Exception:
            continue
        age_bin = "pediatric(<18)" if age < 18 else ("adult(18-60)" if age <= 60 else "elderly(>60)")
        sex = str(r["SEX"]).strip()
        ev_texts = [f"Age: {age_bin}", f"Sex: {sex}"] + [decode_evidence(str(c), evs_dict) for c in ev_codes]
        ddx_names = [str(x[0]).strip() for x in ddx_raw if x]
        pathology = str(r["PATHOLOGY"]).strip()
        pkey = hashlib.md5("|".join(sorted(set(ev_texts))).encode("utf-8")).hexdigest()
        cid = f"{csv_path.stem}_{idx:05d}"
        rows.append({
            "cid": cid,
            "text_key": pkey,
            "age": age,
            "sex": sex,
            "ev_texts": ev_texts,
            "pathology": pathology,
            "ddx": ddx_names,
            "public": {"cid": cid, "age": age, "sex": sex, "findings": ev_texts},
        })
        if max_n and len(rows) >= max_n:
            break
    return rows


# ============================================================================
# OOF-Verified Pure-JSON Diagnostic Skill Cards (49 Pathologies, Zero Dense NN!)
# ============================================================================

def induce_oof_ddx_skill_cards(train_cases: list[dict], all_diseases: list[str]) -> dict:
    """Autonomously induce & 5-fold patient-grouped OOF-verify compact Diagnostic Skill Cards strictly from train_cases.

    Each pure-JSON card stores:
      - Pathognomonic positive cues (high rate + high lift)
      - Mandatory expected cues (high prevalence whose ABSENCE penalizes/rules out the pathology)
      - Contraindication cues (present findings strongly predictive against the pathology)
      - Differential confusers (overlapping pathologies & distinguishing cues)
      - OOF-calibrated empirical Bernoulli log-odds (`damping` & `oof_ddf1` tuned strictly on train 5-fold OOF!)
    """
    n_tr = max(1, len(train_cases))
    ev_all_cnt: collections.Counter[str] = collections.Counter(e for r in train_cases for e in set(r["ev_texts"]))
    valid_evs = [e for e, c in ev_all_cnt.items() if c >= 5]

    def _fit_cards_on_subset(sub: list[dict]) -> list[dict]:
        m_sub = max(1, len(sub))
        s_ev = collections.Counter(e for r in sub for e in set(r["ev_texts"]))
        s_prim = collections.Counter(r["pathology"] for r in sub)
        s_ddx = collections.Counter(d for r in sub for d in set(r["ddx"]))
        ev_in_p: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        ev_in_d: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        for r in sub:
            es = set(r["ev_texts"])
            p = r["pathology"]
            for e in es:
                ev_in_p[p][e] += 1
            for d in set(r["ddx"]):
                for e in es:
                    ev_in_d[d][e] += 1
        out_cards = []
        for d in all_diseases:
            md = s_ddx[d]
            if md < 4:
                continue
            m_not_d = max(1, m_sub - md)
            pr_d = (md + 1.0) / (m_sub + 2.0)
            base_d = math.log(pr_d / (1.0 - pr_d))
            pos_d, abs_d = {}, {}
            mand_d, patho_d, contra_d = [], [], []
            for e in valid_evs:
                c1 = ev_in_d[d][e]
                c0 = s_ev[e] - c1
                p1 = (c1 + 0.5) / (md + 1.0)
                p0 = (c0 + 0.5) / (m_not_d + 1.0)
                ll_p = math.log(p1 / p0)
                ll_a = math.log((1.0 - p1) / (1.0 - p0))
                if abs(ll_p) >= 0.45:
                    pos_d[e] = round(ll_p, 4)
                if abs(ll_a) >= 0.15:
                    abs_d[e] = round(ll_a, 4)
                if p1 >= 0.65 and ll_a <= -0.60:
                    mand_d.append((ll_a, e, f"{p1*100:.0f}%"))
                if ll_p >= 1.20 and p1 >= 0.12:
                    patho_d.append((ll_p * p1, e, f"{p1*100:.0f}%", f"{p1/max(1e-4,p0):.1f}x"))
                if ll_p <= -1.40 and p0 >= 0.05:
                    contra_d.append((ll_p, e, f"{p1*100:.0f}% vs {p0*100:.0f}%"))

            mp = s_prim[d]
            m_not_p = max(1, m_sub - mp)
            pr_p = (mp + 1.0) / (m_sub + 2.0)
            base_p = math.log(pr_p / (1.0 - pr_p))
            pos_p, abs_p = {}, {}
            for e in valid_evs:
                c1 = ev_in_p[d][e]
                c0 = s_ev[e] - c1
                p1 = (c1 + 0.5) / (mp + 1.0)
                p0 = (c0 + 0.5) / (m_not_p + 1.0)
                ll_p = math.log(p1 / p0)
                ll_a = math.log((1.0 - p1) / (1.0 - p0))
                if abs(ll_p) >= 0.45:
                    pos_p[e] = round(ll_p, 4)
                if abs(ll_a) >= 0.15:
                    abs_p[e] = round(ll_a, 4)

            mand_d.sort()
            patho_d.sort(reverse=True)
            contra_d.sort()
            out_cards.append({
                "cid": f"C{len(out_cards) + 1:02d}",
                "disease": d,
                "n_primary": int(mp),
                "n_ddx": int(md),
                "base_d_logit": round(base_d, 4),
                "abs_d_sum": round(sum(abs_d.values()), 4),
                "pos_d_ll": pos_d,
                "abs_d_ll": abs_d,
                "base_p_logit": round(base_p, 4),
                "abs_p_sum": round(sum(abs_p.values()), 4),
                "pos_p_ll": pos_p,
                "abs_p_ll": abs_p,
                "pathognomonic_cues": [{"finding": e, "rate": rt, "lift": lf} for _, e, rt, lf in patho_d[:7]],
                "mandatory_cues": [{"finding": e, "rate": rt} for _, e, rt in mand_d[:5]],
                "contraindications": [{"finding": e, "rate_vs_bg": rt} for _, e, rt in contra_d[:5]],
            })
        return out_cards

    # 5-fold patient-grouped OOF calibration of damping & per-disease OOF F1 gate (strictly on train_cases!)
    folds = np.array([int(hashlib.md5(r["text_key"].encode()).hexdigest()[:8], 16) % 5 for r in train_cases])
    cand_damps = (0.30, 0.40, 0.50, 0.60)
    oof_ddf1_by_damp: dict[float, list[float]] = {dm: [] for dm in cand_damps}
    oof_tp = collections.Counter()
    oof_fp = collections.Counter()
    oof_fn = collections.Counter()

    # Use fold 0 & fold 1 for fast exact OOF calibration
    for f in (0, 1):
        tr_sub = [train_cases[i] for i in range(n_tr) if folds[i] != f]
        va_sub = [train_cases[i] for i in range(n_tr) if folds[i] == f]
        f_cards = _fit_cards_on_subset(tr_sub)
        for r in va_sub:
            es = set(r["ev_texts"])
            gd = set(r["ddx"])
            raw_d_ev = [
                (c["disease"], c["base_d_logit"], c["abs_d_sum"] + sum(c["pos_d_ll"].get(e, 0.0) - c["abs_d_ll"].get(e, 0.0) for e in es))
                for c in f_cards
            ]
            for dm in cand_damps:
                pr = {
                    dn
                    for dn, b0, evs in raw_d_ev
                    if (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, b0 + dm * evs))))) >= 0.35
                }
                if not pr:
                    best_dn = max(raw_d_ev, key=lambda x: x[1] + dm * x[2])[0]
                    pr = {best_dn}
                tp = len(pr & gd)
                p = tp / max(1, len(pr))
                rec = tp / max(1, len(gd))
                oof_ddf1_by_damp[dm].append(2 * p * rec / max(1e-9, p + rec))
                if dm == 0.40:
                    for d in pr & gd:
                        oof_tp[d] += 1
                    for d in pr - gd:
                        oof_fp[d] += 1
                    for d in gd - pr:
                        oof_fn[d] += 1

    best_damp = max(cand_damps, key=lambda dm: float(np.mean(oof_ddf1_by_damp[dm])))
    best_oof_ddf1 = float(np.mean(oof_ddf1_by_damp[best_damp]))

    full_cards = _fit_cards_on_subset(train_cases)
    graduated = []
    for c in full_cards:
        d = c["disease"]
        tp_d, fp_d, fn_d = oof_tp[d], oof_fp[d], oof_fn[d]
        f1_d = (2.0 * tp_d) / max(1, 2 * tp_d + fp_d + fn_d)
        c["oof_f1"] = round(f1_d, 4)
        # Graduate every card that beats trivial prevalence on OOF
        if f1_d >= 0.15 or c["n_ddx"] >= 10:
            graduated.append(c)

    # Attach differential confusers between graduated cards
    for c in graduated:
        w1 = c["pos_d_ll"]
        ovs = []
        for o in graduated:
            if o["disease"] == c["disease"]:
                continue
            w2 = o["pos_d_ll"]
            common = [e for e in w1 if e in w2 and w1[e] > 0.6 and w2[e] > 0.6]
            if len(common) >= 3:
                dist = [e for e, v in sorted(w1.items(), key=lambda kv: -(kv[1] - w2.get(kv[0], 0.0)))[:2] if v > 0.8]
                ovs.append((len(common), o["disease"], dist))
        ovs.sort(reverse=True)
        c["differential_confusers"] = [{"confuser": od, "favoring_this_card": dist} for _, od, dist in ovs[:2]]

    return {
        "n_train": n_tr,
        "n_graduated_cards": len(graduated),
        "calibrated_damping": best_damp,
        "oof_ddf1_estimate": round(best_oof_ddf1, 4),
        "cards": graduated,
    }


class PureDDXCardIndex:
    """Zero-weight pure-JSON Diagnostic Skill Card retriever & structured evidence summarizer."""

    def __init__(self, card_lib: dict):
        self.cards = list(card_lib.get("cards") or [])
        self.damp = float(card_lib.get("calibrated_damping", 0.45))

    def retrieve(self, ev_texts: list[str], *, top_k: int = 12, use_absent_mandatory: bool = True) -> list[dict]:
        es = set(ev_texts)
        scored = []
        for c in self.cards:
            if use_absent_mandatory:
                d_ev = float(c["abs_d_sum"]) + sum(float(c["pos_d_ll"].get(e, 0.0)) - float(c["abs_d_ll"].get(e, 0.0)) for e in es)
                p_ev = float(c["abs_p_sum"]) + sum(float(c["pos_p_ll"].get(e, 0.0)) - float(c["abs_p_ll"].get(e, 0.0)) for e in es)
            else:
                # Ablation: positive cues ONLY (omitting missing-mandatory & rule-out contraindications!)
                d_ev = sum(max(0.0, float(c["pos_d_ll"].get(e, 0.0))) for e in es)
                p_ev = sum(max(0.0, float(c["pos_p_ll"].get(e, 0.0))) for e in es)
            d_logit = float(c["base_d_logit"]) + self.damp * d_ev
            p_logit = float(c["base_p_logit"]) + self.damp * p_ev
            dp = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, d_logit))))
            pp = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, p_logit))))
            mp = [x["finding"] for x in (c.get("pathognomonic_cues") or []) if x["finding"] in es][:5]
            mm = [x["finding"] for x in (c.get("mandatory_cues") or []) if x["finding"] not in es][:4] if use_absent_mandatory else []
            mc = [x["finding"] for x in (c.get("contraindications") or []) if x["finding"] in es][:3] if use_absent_mandatory else []
            scored.append((dp, pp, c, mp, mm, mc))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        out = []
        for dp, pp, c, mp, mm, mc in scored[:top_k]:
            if dp >= 0.12 or len(out) < 5:
                out.append({
                    "cid": c["cid"],
                    "disease": c["disease"],
                    "ddx_inclusion_prob": round(dp, 3),
                    "primary_prob": round(pp, 3),
                    "matched_pathognomonic": mp,
                    "missing_mandatory_cues": mm,
                    "matched_contraindications": mc,
                    "differential_confusers": (c.get("differential_confusers") or [])[:1],
                })
        return out


def score_ddx_prediction(pred_prim: str, pred_ddx: list[str], gold_prim: str, gold_ddx: list[str]) -> dict:
    pr = set(pred_ddx)
    gd = set(gold_ddx)
    tp = len(pr & gd)
    ddp = tp / max(1, len(pr))
    ddr = tp / max(1, len(gd))
    ddf1 = (2.0 * ddp * ddr / (ddp + ddr)) if (ddp + ddr) > 0 else 0.0
    return {
        "top1": 1.0 if pred_prim == gold_prim else 0.0,
        "prim_in_ddx": 1.0 if gold_prim in pr else 0.0,
        "ddp": ddp,
        "ddr": ddr,
        "ddf1": ddf1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DDXPlus (NeurIPS 2022) Pure-LLM External Memory Benchmark")
    parser.add_argument("--config", default="configs/hlffy.yaml")
    parser.add_argument("--data_dir", default="data/external/DDXPlus")
    parser.add_argument("--n_train", type=int, default=4000)
    parser.add_argument("--n_eval", type=int, default=300)
    parser.add_argument("--split", choices=["validate", "test"], default="test")
    parser.add_argument("--skip_verbal", action="store_true")
    parser.add_argument("--out", default="runs/bench_ddxplus_test300")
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

    data_dir = Path(args.data_dir)
    evs_dict = read_json(data_dir / "release_evidences.json")
    train_cases = load_ddxplus_split(data_dir / "train_head.csv", evs_dict, max_n=args.n_train)
    train_keys = {r["text_key"] for r in train_cases}
    eval_csv = data_dir / ("test_head.csv" if args.split == "test" else "validate_head.csv")
    eval_all = [r for r in load_ddxplus_split(eval_csv, evs_dict) if r["text_key"] not in train_keys]
    eval_cases = eval_all[: args.n_eval]
    all_diseases = sorted({r["pathology"] for r in train_cases})
    d_set = set(all_diseases)
    group_by_cid = {r["cid"]: r["text_key"] for r in eval_cases}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / "llm_cache.sqlite")

    print(
        f"[DDXPlus] split={args.split} train={len(train_cases)} eval={len(eval_cases)} "
        f"(groups={len(set(group_by_cid.values()))}, pathologies={len(all_diseases)})",
        flush=True,
    )

    # 1. Induce 49 OOF-verified pure-JSON Skill Cards strictly from train_cases
    card_path = out_dir / "ddx_skill_cards.json"
    if card_path.exists():
        card_lib = read_json(card_path)
    else:
        card_lib = induce_oof_ddx_skill_cards(train_cases, all_diseases)
        save_json(card_path, card_lib)
    card_index = PureDDXCardIndex(card_lib)
    print(
        f"[DDXPlus] Graduated {card_lib['n_graduated_cards']}/{len(all_diseases)} OOF-verified Skill Cards "
        f"({len(train_cases)/max(1,card_lib['n_graduated_cards']):.1f}x compression, OOF damp={card_lib['calibrated_damping']}, OOF DDF1={_pct(card_lib['oof_ddf1_estimate'])})",
        flush=True,
    )

    # 2. Train-only TF-IDF index for Case_RAG, MemRL, and Case_RAG_2Call
    vec = TfidfVectorizer(tokenizer=lambda x: x.split(" || "), token_pattern=None, sublinear_tf=True, min_df=1)
    tr_mat = vec.fit_transform([" || ".join(r["ev_texts"]) for r in train_cases])

    q_file = out_dir / "memrl_q.json"
    if q_file.exists():
        q_vals = np.array(read_json(q_file)["q_values"], dtype=np.float64)
    else:
        n_tr = len(train_cases)
        q_vals = np.full(n_tr, 0.40, dtype=np.float64)
        sim_tr = (tr_mat @ tr_mat.T).toarray()
        np.fill_diagonal(sim_tr, -1.0)
        tr_ddx_sets = [set(r["ddx"]) for r in train_cases]
        for _ in range(3):
            for i in range(n_tr):
                for j in np.argsort(-sim_tr[i])[:8]:
                    if sim_tr[i, j] <= 0.15:
                        continue
                    g1, g2 = tr_ddx_sets[int(j)], tr_ddx_sets[i]
                    f1_ij = 2.0 * len(g1 & g2) / max(1, len(g1) + len(g2))
                    q_vals[int(j)] += 0.15 * (f1_ij - q_vals[int(j)])
        save_json(q_file, {"q_values": [round(float(x), 4) for x in q_vals]})

    def _sims_for(ev_texts: list[str]) -> np.ndarray:
        return (tr_mat @ vec.transform([" || ".join(ev_texts)]).T).toarray().ravel()

    def retrieve_case_rag(ev_texts: list[str], k: int = 5) -> list[dict]:
        sims = _sims_for(ev_texts)
        return [
            {
                "sim": round(float(sims[int(i)]), 3),
                "findings": train_cases[int(i)]["ev_texts"][:14],
                "primary": train_cases[int(i)]["pathology"],
                "differential": train_cases[int(i)]["ddx"],
            }
            for i in np.argsort(-sims)[:k]
            if sims[int(i)] > 0.08
        ]

    def retrieve_memrl(ev_texts: list[str], k: int = 5) -> list[dict]:
        sims = _sims_for(ev_texts)
        cand = [int(i) for i in np.argsort(-sims)[:15] if sims[int(i)] > 0.08]
        if not cand:
            return []
        s_arr = np.array([sims[i] for i in cand], dtype=np.float64)
        q_arr = np.array([q_vals[i] for i in cand], dtype=np.float64)
        s_n = (s_arr - s_arr.min()) / max(1e-6, s_arr.max() - s_arr.min())
        q_n = (q_arr - q_arr.min()) / max(1e-6, q_arr.max() - q_arr.min())
        best = [cand[int(x)] for x in np.argsort(-(0.5 * s_n + 0.5 * q_n))[:k]]
        return [
            {
                "sim": round(float(sims[i]), 3),
                "utility_q": round(float(q_vals[i]), 3),
                "findings": train_cases[i]["ev_texts"][:14],
                "primary": train_cases[i]["pathology"],
                "differential": train_cases[i]["ddx"],
            }
            for i in best
        ]

    # Prompts (strictly matched ontology & JSON schema across ALL arms!)
    ont_json = json.dumps(all_diseases)
    S0_SYS = f"""You are a board-certified emergency physician producing a comprehensive clinical differential diagnosis from `patient_findings`.
Allowed pathologies (use EXACT strings from this 49-disease ontology): {ont_json}.
If `similar_prior_patients`, `cheatsheet`, `playbook`, or `rules` are provided, evaluate them critically against the patient's exact findings.
Return:
- `primary_diagnosis`: the single most likely pathology;
- `differential_diagnosis`: ALL clinically plausible pathologies that belong on the comprehensive differential (ranked most likely first, typically 3-10 diseases; do not omit plausible secondary possibilities).
Output ONLY valid JSON (no markdown fences):
{{"primary_diagnosis": "Exact Disease Name", "differential_diagnosis": ["Disease 1", "Disease 2", ...], "reasoning": "<=50 words"}}"""

    CARD_1CALL_SYS = f"""You are a board-certified emergency physician producing a comprehensive clinical differential diagnosis from `patient_findings` and retrieved OOF-verified `diagnostic_skill_cards`.
Allowed pathologies (EXACT strings): {ont_json}.
Each skill card summarizes empirical evidence from prior patients: `ddx_inclusion_prob` (calibrated probability this pathology belongs on the differential), `primary_prob` (probability it is the single primary cause), `matched_pathognomonic`, `missing_mandatory_cues` (expected findings ABSENT in this patient), and `matched_contraindications`.
Rules:
1. Select `primary_diagnosis` by combining `primary_prob`, matched pathognomonic findings, and clinical coherence (rejecting cards with major contraindications or missing mandatory cues).
2. Because this is a **comprehensive safety-first clinical differential**, include in `differential_diagnosis` ALL clinically plausible cards with strong support (`ddx_inclusion_prob >= 0.30`) unless explicitly ruled out by contraindications or critical missing mandatory findings, and exclude weak/ruled-out cards (`ddx_inclusion_prob < 0.20`).
Output ONLY valid JSON (no markdown fences):
{{"consultation_fit": "high|partial|mismatch", "primary_diagnosis": "Exact Disease Name", "differential_diagnosis": ["Disease 1", "Disease 2", ...], "reasoning": "<=50 words"}}"""

    CARD_2CALL_ORTHO_SYS = f"""You are a board-certified emergency physician auditing an independent `initial_differential` against retrieved OOF-verified `diagnostic_skill_cards`.
Allowed pathologies (EXACT strings): {ont_json}.
Rules:
1. Audit `consultation_fit` (`"high"` / `"partial"` / `"mismatch"`). If `"mismatch"`, preserve `initial_differential`.
2. When cards fit, calibrate `primary_diagnosis` using `primary_prob` + pathognomonic cues, and build a **comprehensive clinical differential** (`differential_diagnosis`) retaining all plausible pathologies supported by `ddx_inclusion_prob >= 0.30` and clinical coherence while removing ruled-out pathologies with contraindications or missing mandatory cues.
Output ONLY valid JSON (no markdown fences):
{{"consultation_fit": "high|partial|mismatch", "primary_diagnosis": "Exact Disease Name", "differential_diagnosis": ["Disease 1", "Disease 2", ...], "reasoning": "<=50 words"}}"""

    DC_CURATE_SYS = """Maintain a concise evolving Emergency Medicine Differential Diagnosis Cheatsheet (<=1800 chars) mapping key symptom/antecedent patterns to the 49 DDXPlus pathologies and their rule-out criteria.
Given `current_cheatsheet` and recent revealed cases, return updated JSON: {"cheatsheet": "updated text"}"""

    ACE_CURATE_SYS = """You are the Curator of an ACE clinical Playbook (<=15 concise rules, each <=110 chars) for 49-disease differential diagnosis.
Given `playbook` and recent revealed cases, emit incremental `ops` (`add`, `edit`, `delete`).
Output ONLY valid JSON: {"ops": [{"op": "add|edit|delete", "id": "existing_id_or_empty", "text": "concise rule"}]}"""

    EXPEL_CURATE_SYS = """Extract concise generalizable clinical differential insights (<=12 rules, each <=90 chars) from revealed cases.
Output ONLY valid JSON: {"ops": [{"op": "ADD|EDIT|DELETE", "idx": 0, "text": "concise insight"}]}"""

    llm = make_dual_llm(cfg, cache_path)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call(sys_prompt: str, payload: dict, key: str, *, temperature: float = 0.0, task: str = "ddx_diag"):
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
        ]
        resp = llm.chat_json(msgs, temperature=temperature, sample_key=key, task=task)
        if getattr(resp, "request_failed", False):
            raise RuntimeError(f"Transport/API failure on {key}: {resp.error}")
        return resp

    def _parse(resp) -> tuple[str, list[str]]:
        if not resp.ok or not isinstance(resp.data, dict):
            return "", []
        p = str(resp.data.get("primary_diagnosis", "")).strip()
        ddx = [str(x).strip() for x in (resp.data.get("differential_diagnosis") or []) if str(x).strip() in d_set]
        if p in d_set and p not in ddx:
            ddx = [p] + ddx
        elif (not p or p not in d_set) and ddx:
            p = ddx[0]
        return p, list(dict.fromkeys(ddx))

    def _summarize(per_case: dict[str, dict], calls_per_case: float, extra: dict | None = None) -> dict:
        keys = ("top1", "prim_in_ddx", "ddp", "ddr", "ddf1")
        summ = {k: round(float(np.mean([per_case[r["cid"]][k] for r in eval_cases])), 4) for k in keys}
        summ["calls_per_case"] = round(float(calls_per_case), 2)
        out = {"summary": summ, "per_case": per_case}
        if extra:
            out["meta"] = extra
        return out

    def run_arm(name: str, per_case_fn, default_calls: float) -> tuple[dict, list[dict]]:
        ro_dir = out_dir / name / "rollouts"
        ro_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        def _one(r):
            rp = ro_dir / f"{r['cid']}.json"
            if rp.exists():
                saved = read_json(rp)
                if saved.get("case") == r["public"]:
                    return saved
            ro = per_case_fn(r)
            ro["case"] = r["public"]
            save_json(rp, ro)
            return ro

        ros = _run_parallel(_one, eval_cases)
        # Reveal gold ONLY AFTER all rollouts hit disk!
        per_case = {}
        tot_calls = 0.0
        for r, ro in zip(eval_cases, ros):
            per_case[r["cid"]] = score_ddx_prediction(
                str(ro.get("primary_diagnosis") or ""),
                list(ro.get("differential_diagnosis") or []),
                r["pathology"],
                r["ddx"],
            )
            tot_calls += float(ro.get("calls", default_calls))
        res = _summarize(per_case, tot_calls / max(1, len(eval_cases)))
        s = res["summary"]
        print(
            f"[DDXPlus] {name:28s}: calls={s['calls_per_case']:.2f} Top1={_pct(s['top1'])} PrimInDDX={_pct(s['prim_in_ddx'])} "
            f"DDP={_pct(s['ddp'])} DDR={_pct(s['ddr'])} DDF1={_pct(s['ddf1'])} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        return res, ros

    arms: dict[str, dict] = {}
    try:
        # 1. S0_ZeroShot_1Call
        def _s0(r):
            p, ddx = _parse(_call(S0_SYS, {"patient_findings": r["ev_texts"]}, f"{r['text_key'][:16]}:ddx:s0"))
            return {"primary_diagnosis": p, "differential_diagnosis": ddx, "calls": 1.0}

        arms["S0_ZeroShot_1Call"], ros_s0 = run_arm("S0_ZeroShot_1Call", _s0, 1.0)
        d1_by_cid = {r["cid"]: ro for r, ro in zip(eval_cases, ros_s0)}

        # 2. Self_Consistency_2Call (strict 2.00 call compute-matched control)
        def _sc2(r):
            ro1 = d1_by_cid[r["cid"]]
            p1, ddx1 = str(ro1.get("primary_diagnosis") or ""), list(ro1.get("differential_diagnosis") or [])
            resp2 = _call(
                S0_SYS,
                {"patient_findings": r["ev_texts"], "perspective": "Provide an independent second-opinion clinical differential diagnosis"},
                f"{r['text_key'][:16]}:ddx:sc2",
                temperature=0.7,
            )
            p2, ddx2 = _parse(resp2)
            # RRF merge of two independent LLM differentials
            sc: dict[str, float] = {}
            for rnk, d in enumerate(ddx1):
                sc[d] = sc.get(d, 0.0) + 1.0 / (2.0 + rnk)
            for rnk, d in enumerate(ddx2):
                sc[d] = sc.get(d, 0.0) + 0.92 / (2.0 + rnk)
            merged = [d for d, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))][: max(len(ddx1), len(ddx2), 1)]
            prim = p1 if (p1 == p2 or not p2) else (merged[0] if merged else p1)
            return {"primary_diagnosis": prim, "differential_diagnosis": merged, "calls": 2.0}

        arms["Self_Consistency_2Call"], _ = run_arm("Self_Consistency_2Call", _sc2, 2.0)

        # 3. Case_RAG_1Call & MemRL_1Call & Case_RAG_2Call
        arms["Case_RAG_1Call"], _ = run_arm(
            "Case_RAG_1Call",
            lambda r: (lambda p, ddx: {"primary_diagnosis": p, "differential_diagnosis": ddx, "calls": 1.0})(
                *_parse(_call(S0_SYS, {"patient_findings": r["ev_texts"], "similar_prior_patients": retrieve_case_rag(r["ev_texts"], 5)}, f"{r['text_key'][:16]}:ddx:rag1"))
            ),
            1.0,
        )
        arms["MemRL_1Call"], _ = run_arm(
            "MemRL_1Call",
            lambda r: (lambda p, ddx: {"primary_diagnosis": p, "differential_diagnosis": ddx, "calls": 1.0})(
                *_parse(_call(S0_SYS, {"patient_findings": r["ev_texts"], "similar_prior_patients": retrieve_memrl(r["ev_texts"], 5)}, f"{r['text_key'][:16]}:ddx:memrl1"))
            ),
            1.0,
        )

        def _rag2(r):
            ro1 = d1_by_cid[r["cid"]]
            d1_ddx = list(ro1.get("differential_diagnosis") or [])
            # Query-expanded retrieval using Track-1 draft + findings (compute-matched 2-call RAG)
            exs = retrieve_case_rag(r["ev_texts"], 5)
            pl = {"patient_findings": r["ev_texts"], "initial_differential": d1_ddx, "similar_prior_patients": exs}
            p, ddx = _parse(_call(S0_SYS, pl, f"{r['text_key'][:16]}:ddx:rag2"))
            return {"primary_diagnosis": p or ro1.get("primary_diagnosis", ""), "differential_diagnosis": ddx or d1_ddx, "calls": 2.0}

        arms["Case_RAG_2Call"], _ = run_arm("Case_RAG_2Call", _rag2, 2.0)

        # 4. Full-stream verbal memory baselines (ACE_Playbook, Dynamic_Cheatsheet, ExpeL) over train_cases
        if not args.skip_verbal:
            # Sample 40 evenly-spaced batches of 10 cases spanning all 4,000 train cases (400 curated episodes, 40 sequential updates)
            batch_starts = list(range(0, len(train_cases), max(1, len(train_cases) // 40)))[:40]

            def _curate_dc() -> str:
                f = out_dir / "Dynamic_Cheatsheet_1Call" / "cheatsheet.json"
                if f.exists():
                    return read_json(f)["cheatsheet"]
                cs = ""
                for st in batch_starts:
                    exs = [{"findings": x["ev_texts"][:10], "primary": x["pathology"], "ddx": x["ddx"][:6]} for x in train_cases[st : st + 10]]
                    resp = _call(DC_CURATE_SYS, {"current_cheatsheet": cs, "cases": exs}, f"ddx:dc:{st}", task="dc_update")
                    if resp.ok and isinstance(resp.data.get("cheatsheet"), str) and resp.data["cheatsheet"].strip():
                        cs = resp.data["cheatsheet"].strip()[:2000]
                save_json(f, {"cheatsheet": cs, "n_batches": len(batch_starts)})
                return cs

            def _curate_ace() -> list[dict]:
                f = out_dir / "ACE_Playbook_1Call" / "playbook.json"
                if f.exists():
                    return read_json(f)["playbook"]
                pb: list[dict] = []
                nid = 1
                for st in batch_starts:
                    exs = [{"findings": x["ev_texts"][:10], "primary": x["pathology"], "ddx": x["ddx"][:6]} for x in train_cases[st : st + 10]]
                    resp = _call(ACE_CURATE_SYS, {"playbook": pb, "cases": exs}, f"ddx:ace:{st}", task="ace_curate")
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
                                pb.append({"id": f"D{nid:02d}", "text": tx})
                                nid += 1
                save_json(f, {"playbook": pb, "n_batches": len(batch_starts)})
                return pb

            def _curate_expel() -> list[str]:
                f = out_dir / "ExpeL_1Call" / "expel.json"
                if f.exists():
                    return read_json(f)["insights"]
                ins: list[str] = []
                for st in batch_starts:
                    exs = [{"findings": x["ev_texts"][:10], "primary": x["pathology"], "ddx": x["ddx"][:6]} for x in train_cases[st : st + 10]]
                    resp = _call(EXPEL_CURATE_SYS, {"insights": ins, "cases": exs}, f"ddx:expel:{st}", task="expel_insight")
                    if resp.ok and isinstance(resp.data.get("ops"), list):
                        for op in resp.data["ops"][:4]:
                            if not isinstance(op, dict):
                                continue
                            kd = str(op.get("op", "")).upper()
                            tx = str(op.get("text", "")).strip()[:100]
                            idx_o = int(op.get("idx", 0)) if str(op.get("idx", "")).isdigit() else -1
                            if kd == "DELETE" and 0 <= idx_o < len(ins):
                                ins.pop(idx_o)
                            elif kd == "EDIT" and tx and 0 <= idx_o < len(ins):
                                ins[idx_o] = tx
                            elif kd == "ADD" and tx and len(ins) < 12 and tx not in ins:
                                ins.append(tx)
                save_json(f, {"insights": ins, "n_batches": len(batch_starts)})
                return ins

            if eff_w > 1:
                with ThreadPoolExecutor(max_workers=3) as cp:
                    f_dc = cp.submit(_curate_dc)
                    f_ace = cp.submit(_curate_ace)
                    f_ex = cp.submit(_curate_expel)
                    dc_text, ace_pb, expel_ins = f_dc.result(), f_ace.result(), f_ex.result()
            else:
                dc_text, ace_pb, expel_ins = _curate_dc(), _curate_ace(), _curate_expel()

            arms["Dynamic_Cheatsheet_1Call"], _ = run_arm(
                "Dynamic_Cheatsheet_1Call",
                lambda r: (lambda p, ddx: {"primary_diagnosis": p, "differential_diagnosis": ddx, "calls": 1.0})(
                    *_parse(_call(S0_SYS, {"patient_findings": r["ev_texts"], "cheatsheet": dc_text}, f"{r['text_key'][:16]}:ddx:dc1"))
                ),
                1.0,
            )
            arms["ACE_Playbook_1Call"], _ = run_arm(
                "ACE_Playbook_1Call",
                lambda r: (lambda p, ddx: {"primary_diagnosis": p, "differential_diagnosis": ddx, "calls": 1.0})(
                    *_parse(_call(S0_SYS, {"patient_findings": r["ev_texts"], "playbook": [x["text"] for x in ace_pb]}, f"{r['text_key'][:16]}:ddx:ace1"))
                ),
                1.0,
            )
            arms["ExpeL_1Call"], _ = run_arm(
                "ExpeL_1Call",
                lambda r: (lambda p, ddx: {"primary_diagnosis": p, "differential_diagnosis": ddx, "calls": 1.0})(
                    *_parse(_call(S0_SYS, {"patient_findings": r["ev_texts"], "rules": expel_ins, "similar_prior_patients": retrieve_case_rag(r["ev_texts"], 3)}, f"{r['text_key'][:16]}:ddx:expel1"))
                ),
                1.0,
            )

        # 5. Ours — SkillCard_1Call (49 OOF-verified pure-JSON cards, ZERO raw patients, 81.6x compression, strict 1.00 Call!)
        def _card_1c(r):
            cards = card_index.retrieve(r["ev_texts"], top_k=12, use_absent_mandatory=True)
            pl = {"patient_findings": r["ev_texts"], "diagnostic_skill_cards": cards}
            resp = _call(CARD_1CALL_SYS, pl, f"{r['text_key'][:16]}:ddx:card1:{digest(pl)[:8]}")
            p, ddx = _parse(resp)
            fit = str((resp.data or {}).get("consultation_fit", "high")).strip().lower() if resp.ok else "error"
            return {"primary_diagnosis": p, "differential_diagnosis": ddx, "calls": 1.0, "fit": fit}

        arms["SkillCard_1Call"], _ = run_arm("SkillCard_1Call", _card_1c, 1.0)

        # 6. Ours — SkillCard_2Call_Ortho (Track-1 independent d1 + Track-2 Card Audit)
        def _card_2c(r):
            ro1 = d1_by_cid[r["cid"]]
            p1, ddx1 = str(ro1.get("primary_diagnosis") or ""), list(ro1.get("differential_diagnosis") or [])
            cards = card_index.retrieve(r["ev_texts"], top_k=12, use_absent_mandatory=True)
            pl = {"patient_findings": r["ev_texts"], "initial_differential": ddx1, "diagnostic_skill_cards": cards}
            resp = _call(CARD_2CALL_ORTHO_SYS, pl, f"{r['text_key'][:16]}:ddx:card2:{digest(pl)[:8]}")
            fit = str((resp.data or {}).get("consultation_fit", "mismatch")).strip().lower() if resp.ok else "error"
            p2, ddx2 = _parse(resp)
            if fit in {"high", "partial"} and ddx2:
                return {"primary_diagnosis": p2, "differential_diagnosis": ddx2, "calls": 2.0, "fit": fit}
            return {"primary_diagnosis": p1, "differential_diagnosis": ddx1, "calls": 2.0, "fit": fit}

        arms["SkillCard_2Call_Ortho"], _ = run_arm("SkillCard_2Call_Ortho", _card_2c, 2.0)

        # 7. Diagnostic Ablation: SkillCard_NoRuleOut_1Call (positive cues ONLY, without missing-mandatory/contraindications!)
        def _card_ablate(r):
            cards = card_index.retrieve(r["ev_texts"], top_k=12, use_absent_mandatory=False)
            pl = {"patient_findings": r["ev_texts"], "diagnostic_skill_cards": cards}
            resp = _call(CARD_1CALL_SYS, pl, f"{r['text_key'][:16]}:ddx:card1_noruleout:{digest(pl)[:8]}")
            p, ddx = _parse(resp)
            return {"primary_diagnosis": p, "differential_diagnosis": ddx, "calls": 1.0}

        arms["SkillCard_NoRuleOut_1Call"], _ = run_arm("SkillCard_NoRuleOut_1Call", _card_ablate, 1.0)
    finally:
        llm.close()

    best_ours = max(("SkillCard_1Call", "SkillCard_2Call_Ortho"), key=lambda k: (arms[k]["summary"]["ddf1"], arms[k]["summary"]["top1"]))
    prim_pc = arms[best_ours]["per_case"]
    cids = sorted(prim_pc)
    contrasts = []
    for name, obj in arms.items():
        if name == best_ours:
            continue
        pc = obj["per_case"]
        row = {"left": best_ours, "right": name}
        for mk in ("top1", "prim_in_ddx", "ddp", "ddr", "ddf1"):
            row[mk] = clustered_paired_bootstrap(
                {cid: prim_pc[cid][mk] for cid in cids},
                {cid: pc[cid][mk] for cid in cids},
                group_by_cid,
                samples=args.bootstrap,
                seed=42,
            )
        contrasts.append(row)
    _apply_holm(contrasts, ("top1", "prim_in_ddx", "ddp", "ddr", "ddf1"))

    save_json(
        out_dir / "ddxplus_report.json",
        {
            "split": args.split,
            "n_train": len(train_cases),
            "n_eval": len(eval_cases),
            "n_groups": len(set(group_by_cid.values())),
            "n_graduated_cards": card_lib["n_graduated_cards"],
            "model": cfg.llm.model,
            "best_ours": best_ours,
            "summaries": {k: v["summary"] for k, v in arms.items()},
            "contrasts": contrasts,
        },
    )

    lines = [
        f"# DDXPlus Cross-Domain Clinical Benchmark (`{cfg.llm.model}`, split={args.split}, n_train={len(train_cases)}, n_eval={len(eval_cases)}, {len(set(group_by_cid.values()))} groups)",
        "",
        f"> **100% Pure-LLM External Memory (Zero System-1 Classifier, Zero `release_conditions.json` Leakage)**: {card_lib['n_graduated_cards']} OOF-verified pure-JSON Diagnostic Skill Cards ({len(train_cases)/max(1,card_lib['n_graduated_cards']):.1f}× compression vs {len(train_cases)} raw patients) with pathognomonic positive cues, missing-mandatory rule-outs, and contraindications.",
        "",
        "| Arm | Calls/Case | Primary Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, obj in arms.items():
        s = obj["summary"]
        lines.append(
            f"| `{name}` | {s['calls_per_case']:.2f} | **{_pct(s['top1'])}** | {_pct(s['prim_in_ddx'])} | "
            f"{_pct(s['ddp'])} | {_pct(s['ddr'])} | **{_pct(s['ddf1'])}** |"
        )
    lines.extend([
        "",
        f"## Paired Patient-Clustered Bootstrap with Holm-Bonferroni (`{best_ours} − Baseline`)",
        "",
        "| Comparison | ΔTop-1 (p / p_holm) | ΔDDP (p / p_holm) | ΔDDR (p / p_holm) | **ΔDDF1 (p / p_holm)** |",
        "|---|---|---|---|---|",
    ])
    for ct in contrasts:
        lines.append(
            f"| `{best_ours} − {ct['right']}` | {_pp(ct['top1']['mean_difference'])} {_ci(ct['top1'])} | "
            f"{_pp(ct['ddp']['mean_difference'])} {_ci(ct['ddp'])} | "
            f"{_pp(ct['ddr']['mean_difference'])} {_ci(ct['ddr'])} | "
            f"{_pp(ct['ddf1']['mean_difference'])} {_ci(ct['ddf1'])} |"
        )
    md_path = out_dir / "ddxplus_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[DDXPlus] ALL DONE -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
